"""FastAPI REST API exposing /health, /stats, /retrieve, and /query."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from configs.settings import Settings, get_settings
from src.graph import build_rag_graph, run_rag_query
from src.llm import GroqStructuredClient
from src.logging_config import configure_logging, get_logger, request_id_ctx
from src.retrieval import CrossEncoderReranker, HybridRetriever, SentenceTransformerEmbedder
from src.schemas import (
    HealthResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RetrieveResponse,
)

logger = get_logger(__name__)


@dataclass
class AppContainer:
    settings: Settings
    retriever: Any | None = None
    graph: Any | None = None
    index_stats: dict[str, Any] = field(default_factory=dict)


def build_default_container(settings: Settings) -> AppContainer:
    container = AppContainer(settings=settings)
    index_dir = settings.index_dir
    stats_path = index_dir / "index_stats.json"
    if stats_path.exists():
        try:
            container.index_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            container.index_stats = {}

    if (index_dir / "faiss.index").exists() and (index_dir / "chunks.jsonl").exists():
        try:
            embedder = SentenceTransformerEmbedder(settings.embedding_model)
            reranker = CrossEncoderReranker(settings.reranker_model) if settings.use_reranker else None
            retriever = HybridRetriever.load(
                index_dir=index_dir,
                embedder=embedder,
                reranker=reranker,
                rrf_k=settings.rrf_k,
            )
            llm_client = GroqStructuredClient(
                api_key=settings.groq_api_key,
                primary_model=settings.groq_primary_model,
                fallback_model=settings.groq_fallback_model,
                temperature=settings.groq_temperature,
                max_tokens=settings.groq_max_tokens,
                timeout_seconds=settings.groq_timeout_seconds,
            )
            container.retriever = retriever
            container.graph = build_rag_graph(
                retriever=retriever,
                llm_client=llm_client,
                min_dense_score=settings.min_dense_score,
                min_rerank_score=settings.min_rerank_score,
                dense_top_k=settings.dense_top_k,
                bm25_top_k=settings.bm25_top_k,
                rrf_candidates=settings.rrf_candidates,
            )
            logger.info(
                "Loaded RAG pipeline",
                extra={"extra_fields": {"chunks": len(retriever.chunks), "orgs": retriever.organizations}},
            )
        except Exception as exc:
            logger.error("Failed to load index at startup", extra={"extra_fields": {"error": str(exc)}})
    else:
        logger.warning(
            "Index not found at startup; /retrieve and /query will return 503 until built.",
            extra={"extra_fields": {"index_dir": str(index_dir)}},
        )
    return container


def create_app(container: AppContainer | None = None) -> FastAPI:
    settings = container.settings if container is not None else get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container is None:
            app.state.container = build_default_container(settings)
        else:
            app.state.container = container
        yield

    app = FastAPI(
        title="Enterprise Policy & Contract Hybrid-RAG Copilot",
        version="1.0.0",
        description="Hybrid FAISS + BM25 + RRF + Cross-Encoder RAG orchestrated with LangGraph and strict Groq Pydantic outputs.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            logger.info(
                "HTTP request",
                extra={
                    "extra_fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        c: AppContainer = request.app.state.container
        loaded = c.retriever is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            index_loaded=loaded,
            total_chunks=len(c.retriever.chunks) if loaded else 0,
            organizations=c.retriever.organizations if loaded else [],
            primary_model=c.settings.groq_primary_model,
            fallback_model=c.settings.groq_fallback_model,
            groq_key_configured=bool(c.settings.groq_api_key),
        )

    @app.get("/stats")
    def stats(request: Request) -> dict[str, Any]:
        c: AppContainer = request.app.state.container
        if c.retriever is None:
            raise HTTPException(status_code=503, detail="Index not loaded. Run scripts/build_index.py.")
        return {
            "total_chunks": len(c.retriever.chunks),
            "organizations": c.retriever.organizations,
            "index_stats": c.index_stats,
            "embedding_model": c.settings.embedding_model,
            "reranker_model": c.settings.reranker_model if c.settings.use_reranker else None,
        }

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve_only(payload: RAGQueryRequest, request: Request) -> RetrieveResponse:
        c: AppContainer = request.app.state.container
        if c.retriever is None:
            raise HTTPException(status_code=503, detail="Index not loaded. Run scripts/build_index.py.")
        t0 = time.perf_counter()
        chunks = c.retriever.retrieve(
            query=payload.question,
            mode=payload.mode,
            top_k=payload.top_k,
            dense_top_k=c.settings.dense_top_k,
            bm25_top_k=c.settings.bm25_top_k,
            rrf_candidates=c.settings.rrf_candidates,
            org_filter=payload.org_filter,
        )
        return RetrieveResponse(
            request_id=request_id_ctx.get(),
            question=payload.question,
            mode=payload.mode,
            chunks=chunks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @app.post("/query", response_model=RAGQueryResponse)
    def query_rag(payload: RAGQueryRequest, request: Request) -> RAGQueryResponse:
        c: AppContainer = request.app.state.container
        if c.graph is None:
            raise HTTPException(status_code=503, detail="RAG pipeline not loaded. Run scripts/build_index.py.")
        try:
            return run_rag_query(
                compiled_graph=c.graph,
                request_id=request_id_ctx.get(),
                question=payload.question,
                org_filter=payload.org_filter,
                mode=payload.mode,
                top_k=payload.top_k,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
