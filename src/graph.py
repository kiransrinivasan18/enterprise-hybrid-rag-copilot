"""Stateful LangGraph RAG workflow with zero-LLM-cost confidence gating and citation validation."""

from __future__ import annotations

import re
import time
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from src.logging_config import get_logger
from src.schemas import Citation, LLMStructuredAnswer, RAGQueryResponse, RetrievedChunk

logger = get_logger(__name__)

OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b(weather|stock price|recipe|football|cricket|movie|horoscope|write a poem|tell me a joke|"
    r"who won the|capital of france|bitcoin|lyrics)\b",
    re.IGNORECASE,
)


class RAGState(TypedDict, total=False):
    request_id: str
    question: str
    org_filter: str | None
    mode: str
    top_k: int
    query_type: str
    retrieved_chunks: list[RetrievedChunk]
    top_dense_score: float | None
    top_rerank_score: float | None
    route: str
    llm_output: LLMStructuredAnswer | None
    answer: str
    citations: list[Citation]
    citation_valid_rate: float
    confidence: str
    refused: bool
    model_used: str | None
    llm_tokens_used: int
    llm_calls_made: int
    started_at: float


def classify_query_type(question: str) -> str:
    q = question.lower().strip()
    if re.search(r"\b(compare|difference|versus|vs\.?|better than|both)\b", q):
        return "comparative"
    if re.search(r"\b(how do i|how to|steps|procedure|process|configure|deploy|install)\b", q):
        return "procedural"
    if re.search(r"^(is|are|can|does|do|will|must|should)\b", q):
        return "boolean"
    if re.search(r"\b(when|timeline|date|deadline|duration|year|months?|days?|before|after)\b", q):
        return "temporal"
    if re.search(r"\b(why|analyze|impact|trade-?off|recommend|implication|risk)\b", q):
        return "analytical"
    if re.search(r"\b(what is|define|describe|list|specify|tell me about)\b", q):
        return "factual"
    return "general"


def is_obviously_out_of_scope(question: str) -> bool:
    return bool(OUT_OF_SCOPE_PATTERNS.search(question))


def validate_and_hydrate_citations(
    llm_output: LLMStructuredAnswer,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], float]:
    """Verify every LLM-cited chunk_id actually exists in retrieved chunks."""
    lookup = {item.chunk.chunk_id: item.chunk for item in retrieved_chunks}
    if not llm_output.citations:
        return [], 1.0

    valid: list[Citation] = []
    for cit in llm_output.citations:
        chunk = lookup.get(cit.chunk_id)
        if chunk is not None:
            valid.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    org=chunk.org,
                    section=chunk.section,
                    page=chunk.page,
                    quote=cit.quote.strip()[:300],
                )
            )
    valid_rate = len(valid) / len(llm_output.citations)
    return valid, round(valid_rate, 4)


def build_rag_graph(
    retriever,
    llm_client,
    min_dense_score: float = 0.38,
    min_rerank_score: float = -2.5,
    dense_top_k: int = 15,
    bm25_top_k: int = 15,
    rrf_candidates: int = 12,
):
    """Compile a stateful LangGraph RAG pipeline with deterministic guardrails."""

    def route_query(state: RAGState) -> RAGState:
        q = state["question"]
        qtype = classify_query_type(q)
        out_of_scope = is_obviously_out_of_scope(q)
        return {
            **state,
            "query_type": qtype,
            "route": "refused_out_of_scope" if out_of_scope else "proceed",
        }

    def after_route(state: RAGState) -> Literal["retrieve", "safe_refuse"]:
        return "safe_refuse" if state.get("route") == "refused_out_of_scope" else "retrieve"

    def retrieve_node(state: RAGState) -> RAGState:
        chunks = retriever.retrieve(
            query=state["question"],
            mode=state.get("mode", "hybrid_rerank"),
            top_k=state.get("top_k", 5),
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rrf_candidates=rrf_candidates,
            org_filter=state.get("org_filter"),
        )
        dense_scores = [c.dense_score for c in chunks if c.dense_score is not None]
        rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
        return {
            **state,
            "retrieved_chunks": chunks,
            "top_dense_score": max(dense_scores) if dense_scores else None,
            "top_rerank_score": max(rerank_scores) if rerank_scores else None,
        }

    def grade_confidence(state: RAGState) -> RAGState:
        chunks = state.get("retrieved_chunks") or []
        if not chunks:
            return {**state, "route": "refused_low_confidence"}

        top_rerank = state.get("top_rerank_score")
        top_dense = state.get("top_dense_score")

        # Save Groq free-tier RPM/RPD by gating obvious misses deterministically before calling LLM
        if top_rerank is not None and top_rerank < min_rerank_score:
            return {**state, "route": "refused_low_confidence"}
        if top_rerank is None and top_dense is not None and top_dense < min_dense_score:
            return {**state, "route": "refused_low_confidence"}
        return {**state, "route": "generate"}

    def after_grade(state: RAGState) -> Literal["generate_answer", "safe_refuse"]:
        return "generate_answer" if state.get("route") == "generate" else "safe_refuse"

    def generate_answer(state: RAGState) -> RAGState:
        result = llm_client.generate_answer(state["question"], state["retrieved_chunks"])
        return {
            **state,
            "llm_output": result.parsed,
            "model_used": result.model_used,
            "llm_tokens_used": result.tokens_used,
            "llm_calls_made": 1,
        }

    def validate_citations_node(state: RAGState) -> RAGState:
        llm_out = state["llm_output"]
        assert llm_out is not None
        valid_cits, valid_rate = validate_and_hydrate_citations(llm_out, state["retrieved_chunks"])
        if not llm_out.is_answerable or (not valid_cits and llm_out.confidence == "low"):
            return {
                **state,
                "route": "refused_llm",
                "answer": llm_out.answer,
                "citations": valid_cits,
                "citation_valid_rate": valid_rate,
                "confidence": "low",
                "refused": True,
            }
        return {
            **state,
            "route": "rag_answer",
            "answer": llm_out.answer,
            "citations": valid_cits,
            "citation_valid_rate": valid_rate,
            "confidence": llm_out.confidence,
            "refused": False,
        }

    def safe_refuse(state: RAGState) -> RAGState:
        route = state.get("route", "refused_low_confidence")
        if route == "refused_out_of_scope":
            msg = (
                "I can only answer questions grounded in the indexed enterprise policy, pricing, "
                "cloud service, and automotive specification documents."
            )
        else:
            msg = (
                "I could not find sufficiently relevant evidence in the indexed documents to answer "
                "this question reliably. Try rephrasing with document-specific terms or clearing any org filter."
            )
        return {
            **state,
            "route": route,
            "answer": msg,
            "citations": [],
            "citation_valid_rate": 1.0,
            "confidence": "low",
            "refused": True,
            "model_used": None,
            "llm_tokens_used": 0,
            "llm_calls_made": 0,
        }

    graph = StateGraph(RAGState)
    graph.add_node("route_query", route_query)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_confidence", grade_confidence)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("validate_citations", validate_citations_node)
    graph.add_node("safe_refuse", safe_refuse)

    graph.set_entry_point("route_query")
    graph.add_conditional_edges(
        "route_query",
        after_route,
        {"retrieve": "retrieve", "safe_refuse": "safe_refuse"},
    )
    graph.add_edge("retrieve", "grade_confidence")
    graph.add_conditional_edges(
        "grade_confidence",
        after_grade,
        {"generate_answer": "generate_answer", "safe_refuse": "safe_refuse"},
    )
    graph.add_edge("generate_answer", "validate_citations")
    graph.add_edge("validate_citations", END)
    graph.add_edge("safe_refuse", END)

    return graph.compile()


def run_rag_query(
    compiled_graph,
    request_id: str,
    question: str,
    org_filter: str | None = None,
    mode: str = "hybrid_rerank",
    top_k: int = 5,
) -> RAGQueryResponse:
    t0 = time.perf_counter()
    final_state: RAGState = compiled_graph.invoke(
        {
            "request_id": request_id,
            "question": question,
            "org_filter": org_filter,
            "mode": mode,
            "top_k": top_k,
            "started_at": t0,
            "retrieved_chunks": [],
            "llm_tokens_used": 0,
            "llm_calls_made": 0,
        }
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return RAGQueryResponse(
        request_id=request_id,
        question=question,
        route=final_state["route"],
        query_type=final_state.get("query_type", "general"),
        answer=final_state["answer"],
        refused=bool(final_state["refused"]),
        confidence=final_state["confidence"],
        citations=final_state.get("citations", []),
        retrieved_chunks=final_state.get("retrieved_chunks", []),
        model_used=final_state.get("model_used"),
        retrieval_mode=mode,
        top_dense_score=final_state.get("top_dense_score"),
        top_rerank_score=final_state.get("top_rerank_score"),
        citation_valid_rate=final_state.get("citation_valid_rate", 1.0),
        latency_ms=latency_ms,
        llm_tokens_used=final_state.get("llm_tokens_used", 0),
        llm_calls_made=final_state.get("llm_calls_made", 0),
    )
