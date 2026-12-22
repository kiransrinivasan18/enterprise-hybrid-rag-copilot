"""Unit tests for LangGraph routing/guardrails, strict schema normalization, citation validation, and FastAPI."""

from fastapi.testclient import TestClient

from api.main import AppContainer, create_app
from configs.settings import Settings
from src.graph import build_rag_graph, classify_query_type, run_rag_query, validate_and_hydrate_citations
from src.llm import LLMGenerationResult, make_strict_schema
from src.schemas import DocumentChunk, LLMCitationItem, LLMStructuredAnswer, RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.chunks = [c.chunk for c in chunks]
        self.organizations = sorted({c.chunk.org for c in chunks})

    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int = 5, **kwargs):
        return self._chunks[:top_k]


class FakeLLM:
    def __init__(self, output: LLMStructuredAnswer) -> None:
        self.output = output
        self.calls = 0

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> LLMGenerationResult:
        self.calls += 1
        return LLMGenerationResult(
            parsed=self.output,
            model_used="openai/gpt-oss-120b",
            tokens_used=240,
            latency_ms=120.0,
        )


def _make_hit(rerank_score: float = 1.5, dense_score: float = 0.72) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id="aventro_1234_c0000",
            doc_id="d1",
            org="aventro_motors",
            source_file="safety.pdf",
            file_format="pdf",
            section="Airbags",
            page=4,
            text="All Aventro Motors sedans include six airbags as standard safety equipment.",
            char_count=75,
        ),
        dense_score=dense_score,
        bm25_score=3.2,
        rrf_score=0.032,
        rerank_score=rerank_score,
        rank=1,
    )


def test_make_strict_schema_enforces_groq_rules():
    schema = make_strict_schema(LLMStructuredAnswer.model_json_schema())
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())
    for def_obj in schema.get("$defs", {}).values():
        if def_obj.get("type") == "object":
            assert def_obj["additionalProperties"] is False
            assert set(def_obj["required"]) == set(def_obj["properties"].keys())


def test_classify_query_type():
    assert classify_query_type("Compare Aventro SUV and Sedan safety") == "comparative"
    assert classify_query_type("How to reset the service indicator?") == "procedural"
    assert classify_query_type("Does CloudWay offer 24/7 support?") == "boolean"


def test_validate_citations_drops_hallucinated_ids():
    hit = _make_hit()
    out = LLMStructuredAnswer(
        is_answerable=True,
        answer="Six airbags are standard.",
        citations=[
            LLMCitationItem(chunk_id="aventro_1234_c0000", quote="include six airbags"),
            LLMCitationItem(chunk_id="hallucinated_chunk", quote="fake quote"),
        ],
        confidence="high",
    )
    valid, rate = validate_and_hydrate_citations(out, [hit])
    assert len(valid) == 1
    assert valid[0].page == 4
    assert rate == 0.5


def test_langgraph_refuses_out_of_scope_with_zero_llm_calls():
    llm = FakeLLM(
        LLMStructuredAnswer(is_answerable=True, answer="unused", citations=[], confidence="high")
    )
    graph = build_rag_graph(FakeRetriever([_make_hit()]), llm)
    resp = run_rag_query(graph, "req-1", "What is the weather forecast in Chennai?")
    assert resp.refused is True
    assert resp.route == "refused_out_of_scope"
    assert resp.llm_calls_made == 0
    assert llm.calls == 0


def test_langgraph_refuses_low_confidence_with_zero_llm_calls():
    llm = FakeLLM(
        LLMStructuredAnswer(is_answerable=True, answer="unused", citations=[], confidence="high")
    )
    graph = build_rag_graph(FakeRetriever([_make_hit(rerank_score=-6.0, dense_score=0.2)]), llm, min_rerank_score=-2.5)
    resp = run_rag_query(graph, "req-2", "Explain quantum gravity derivations")
    assert resp.refused is True
    assert resp.route == "refused_low_confidence"
    assert llm.calls == 0


def test_fastapi_endpoints_end_to_end():
    hit = _make_hit()
    llm = FakeLLM(
        LLMStructuredAnswer(
            is_answerable=True,
            answer="Aventro Motors sedans include six airbags as standard.",
            citations=[LLMCitationItem(chunk_id="aventro_1234_c0000", quote="six airbags as standard")],
            confidence="high",
        )
    )
    retriever = FakeRetriever([hit])
    graph = build_rag_graph(retriever, llm)
    container = AppContainer(settings=Settings(groq_api_key="test-key"), retriever=retriever, graph=graph)
    app = create_app(container=container)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["total_chunks"] == 1

        r = client.post("/retrieve", json={"question": "airbags safety", "mode": "hybrid_rerank", "top_k": 3})
        assert r.status_code == 200
        assert len(r.json()["chunks"]) == 1

        q = client.post("/query", json={"question": "How many airbags are in Aventro sedans?", "mode": "hybrid_rerank", "top_k": 3})
        assert q.status_code == 200
        body = q.json()
        assert body["refused"] is False
        assert body["route"] == "rag_answer"
        assert body["citations"][0]["source_file"] == "safety.pdf"
        assert body["llm_calls_made"] == 1