"""Hybrid retrieval: FAISS dense vectors + BM25Okapi + Reciprocal Rank Fusion + Cross-Encoder reranking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.logging_config import get_logger
from src.schemas import DocumentChunk, RetrievedChunk

logger = get_logger(__name__)

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Combine multiple ranked lists (doc_idx, score) via Reciprocal Rank Fusion."""
    fused: dict[int, float] = {}
    for rlist in ranked_lists:
        for rank_idx, (doc_idx, _) in enumerate(rlist, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank_idx)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


class EmbedderProtocol(Protocol):
    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray: ...


class RerankerProtocol(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Lazy-loaded CPU-friendly SentenceTransformers wrapper."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model", extra={"extra_fields": {"model": self.model_name}})
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=normalize,
        )
        return np.asarray(vecs, dtype=np.float32)


class CrossEncoderReranker:
    """Lazy-loaded Cross-Encoder reranker for precision boosting."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker model", extra={"extra_fields": {"model": self.model_name}})
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        pairs = [(query, p) for p in passages]
        scores = model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


class HybridRetriever:
    """Persistent hybrid index supporting BM25, Dense FAISS, RRF, and Cross-Encoder reranking."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        faiss_index: faiss.Index,
        tokenized_corpus: list[list[str]],
        embedder: EmbedderProtocol,
        reranker: RerankerProtocol | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.faiss_index = faiss_index
        self.tokenized_corpus = tokenized_corpus
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.organizations = sorted({c.org for c in chunks})

    @classmethod
    def build(
        cls,
        chunks: list[DocumentChunk],
        embedder: EmbedderProtocol,
        reranker: RerankerProtocol | None = None,
        rrf_k: int = 60,
    ) -> "HybridRetriever":
        if not chunks:
            raise ValueError("Cannot build HybridRetriever with zero chunks.")
        texts = [f"{c.org.replace('_', ' ')} | {c.source_file} | {c.section}\n{c.text}" for c in chunks]
        vectors = embedder.encode(texts, normalize=True).astype(np.float32)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        tokenized = [tokenize(t) for t in texts]
        return cls(
            chunks=chunks,
            faiss_index=index,
            tokenized_corpus=tokenized,
            embedder=embedder,
            reranker=reranker,
            rrf_k=rrf_k,
        )

    def save(self, index_dir: Path) -> None:
        """Persist FAISS index, chunks JSONL, and BM25 tokens JSON (no unsafe pickle)."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(index_dir / "faiss.index"))
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(chunk.model_dump_json() + "\n")
        with (index_dir / "bm25_tokens.json").open("w", encoding="utf-8") as fh:
            json.dump(self.tokenized_corpus, fh)
        logger.info(
            "Saved hybrid index",
            extra={"extra_fields": {"index_dir": str(index_dir), "chunks": len(self.chunks)}},
        )

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedder: EmbedderProtocol,
        reranker: RerankerProtocol | None = None,
        rrf_k: int = 60,
    ) -> "HybridRetriever":
        index_path = index_dir / "faiss.index"
        chunks_path = index_dir / "chunks.jsonl"
        tokens_path = index_dir / "bm25_tokens.json"
        if not (index_path.exists() and chunks_path.exists() and tokens_path.exists()):
            raise FileNotFoundError(
                f"Index files missing in {index_dir}. Run scripts/build_index.py first."
            )
        faiss_index = faiss.read_index(str(index_path))
        chunks: list[DocumentChunk] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(DocumentChunk.model_validate_json(line))
        with tokens_path.open("r", encoding="utf-8") as fh:
            tokenized = json.load(fh)
        return cls(
            chunks=chunks,
            faiss_index=faiss_index,
            tokenized_corpus=tokenized,
            embedder=embedder,
            reranker=reranker,
            rrf_k=rrf_k,
        )

    def _allowed_mask(self, org_filter: str | None) -> set[int] | None:
        if not org_filter:
            return None
        target = org_filter.strip().lower()
        return {i for i, c in enumerate(self.chunks) if c.org.lower() == target}

    def _dense_search(
        self, query: str, top_k: int, allowed: set[int] | None
    ) -> list[tuple[int, float]]:
        q_vec = self.embedder.encode([query], normalize=True).astype(np.float32)
        faiss.normalize_L2(q_vec)
        fetch_k = len(self.chunks) if allowed is not None else min(top_k, len(self.chunks))
        scores, indices = self.faiss_index.search(q_vec, fetch_k)
        results: list[tuple[int, float]] = []
        for idx, sc in zip(indices[0].tolist(), scores[0].tolist()):
            if idx < 0:
                continue
            if allowed is not None and idx not in allowed:
                continue
            results.append((idx, float(sc)))
            if len(results) >= top_k:
                break
        return results

    def _bm25_search(
        self, query: str, top_k: int, allowed: set[int] | None
    ) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        raw_scores = self.bm25.get_scores(q_tokens)
        ranked = sorted(
            (
                (idx, float(sc))
                for idx, sc in enumerate(raw_scores)
                if (allowed is None or idx in allowed) and sc > 0.0
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        dense_top_k: int = 15,
        bm25_top_k: int = 15,
        rrf_candidates: int = 12,
        org_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        allowed = self._allowed_mask(org_filter)
        if allowed is not None and len(allowed) == 0:
            return []

        dense_map: dict[int, float] = {}
        bm25_map: dict[int, float] = {}
        rrf_map: dict[int, float] = {}
        rerank_map: dict[int, float] = {}

        if mode == "bm25":
            bm25_hits = self._bm25_search(query, top_k=top_k, allowed=allowed)
            bm25_map = dict(bm25_hits)
            selected = [idx for idx, _ in bm25_hits]

        elif mode == "dense":
            dense_hits = self._dense_search(query, top_k=top_k, allowed=allowed)
            dense_map = dict(dense_hits)
            selected = [idx for idx, _ in dense_hits]

        elif mode in {"hybrid", "hybrid_rerank"}:
            dense_hits = self._dense_search(query, top_k=dense_top_k, allowed=allowed)
            bm25_hits = self._bm25_search(query, top_k=bm25_top_k, allowed=allowed)
            dense_map = dict(dense_hits)
            bm25_map = dict(bm25_hits)

            fused = reciprocal_rank_fusion([dense_hits, bm25_hits], rrf_k=self.rrf_k)
            rrf_map = dict(fused)
            candidate_ids = [idx for idx, _ in fused[: max(rrf_candidates, top_k)]]

            if mode == "hybrid_rerank" and self.reranker is not None and candidate_ids:
                passages = [self.chunks[idx].text for idx in candidate_ids]
                r_scores = self.reranker.score(query, passages)
                reranked = sorted(
                    zip(candidate_ids, r_scores), key=lambda x: x[1], reverse=True
                )
                rerank_map = dict(reranked)
                selected = [idx for idx, _ in reranked[:top_k]]
            else:
                selected = candidate_ids[:top_k]
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                dense_score=dense_map.get(idx),
                bm25_score=bm25_map.get(idx),
                rrf_score=rrf_map.get(idx),
                rerank_score=rerank_map.get(idx),
                rank=rank_idx,
            )
            for rank_idx, idx in enumerate(selected, start=1)
        ]
