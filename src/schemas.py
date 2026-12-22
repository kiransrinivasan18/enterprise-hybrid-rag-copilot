"""Strict Pydantic v2 schemas for ingestion, retrieval, LLM output, and API contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    org: str
    source_file: str
    file_format: str
    section: str = "General"
    page: int | None = None
    text: str
    char_count: int = 0


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int


class Citation(BaseModel):
    chunk_id: str
    source_file: str
    org: str
    section: str
    page: int | None = None
    quote: str = Field(description="Short verbatim snippet supporting the answer.")


class LLMCitationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(description="Exact chunk_id from the provided context blocks.")
    quote: str = Field(description="Short exact quote from that chunk supporting the claim.")


class LLMStructuredAnswer(BaseModel):
    """Constrained output schema enforced by Groq Structured Outputs (strict: true)."""

    model_config = ConfigDict(extra="forbid")

    is_answerable: bool = Field(
        description="True only if the provided context directly supports answering the question."
    )
    answer: str = Field(
        description="Concise grounded answer referencing cited facts, or a polite refusal message."
    )
    citations: list[LLMCitationItem] = Field(
        description="List of citations supporting the answer; empty list when refusing."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Model confidence in grounding against retrieved context."
    )


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500)
    org_filter: str | None = Field(
        default=None,
        description="Optional organization filter, e.g. 'aventro_motors' or 'cloudway_24'.",
    )
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=10)


class RAGQueryResponse(BaseModel):
    request_id: str
    question: str
    route: Literal["rag_answer", "refused_low_confidence", "refused_out_of_scope", "refused_llm"]
    query_type: Literal["factual", "comparative", "procedural", "analytical", "boolean", "temporal", "general"]
    answer: str
    refused: bool
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    model_used: str | None = None
    retrieval_mode: str
    top_dense_score: float | None = None
    top_rerank_score: float | None = None
    citation_valid_rate: float = 1.0
    latency_ms: float
    llm_tokens_used: int = 0
    llm_calls_made: int = 0


class RetrieveResponse(BaseModel):
    request_id: str
    question: str
    mode: str
    chunks: list[RetrievedChunk]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    index_loaded: bool
    total_chunks: int
    organizations: list[str]
    primary_model: str
    fallback_model: str
    groq_key_configured: bool
