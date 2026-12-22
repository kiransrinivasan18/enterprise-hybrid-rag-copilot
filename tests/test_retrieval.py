"""Unit tests for Reciprocal Rank Fusion, HybridRetriever persistence, and filtering."""

from pathlib import Path

import numpy as np

from src.retrieval import HybridRetriever, reciprocal_rank_fusion
from src.schemas import DocumentChunk


class DeterministicEmbedder:
    """Bag-of-keywords deterministic embedder for offline unit tests."""

    VOCAB = ["warranty", "battery", "aventro", "sla", "uptime", "pricing", "cloudway", "refund", "safety"]

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.VOCAB)), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            for j, tok in enumerate(self.VOCAB):
                if tok in low:
                    mat[i, j] += 1.0
            norm = np.linalg.norm(mat[i])
            if normalize and norm > 0:
                mat[i] /= norm
            elif norm == 0:
                mat[i, 0] = 1e-6
        return mat


class KeywordReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        q_words = set(query.lower().split())
        return [float(sum(1 for w in q_words if w in p.lower())) - 0.5 for p in passages]


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            org="aventro_motors",
            source_file="ev_warranty.pdf",
            file_format="pdf",
            section="Battery Coverage",
            page=2,
            text="Aventro Motors EV battery warranty lasts 8 years or 160,000 km.",
            char_count=65,
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d2",
            org="cloudway_24",
            source_file="sla_policy.pdf",
            file_format="pdf",
            section="Availability",
            page=1,
            text="CloudWay 24 guarantees 99.95% monthly uptime SLA and service credits.",
            char_count=69,
        ),
        DocumentChunk(
            chunk_id="c3",
            doc_id="d3",
            org="cloudway_24",
            source_file="pricing_sheet.docx",
            file_format="docx",
            section="Refunds",
            page=None,
            text="Enterprise pricing billed annually with pro-rated refund policy within 30 days.",
            char_count=79,
        ),
    ]


def test_reciprocal_rank_fusion_orders_shared_doc_first():
    list_a = [(0, 0.9), (1, 0.7), (2, 0.5)]
    list_b = [(1, 10.0), (0, 8.0), (3, 1.0)]
    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60)
    assert fused[0][0] in {0, 1}
    assert fused[0][1] == fused[1][1]  # symmetric rank (1+2) == (2+1)
    assert fused[0][1] > fused[2][1]


def test_hybrid_retriever_modes_and_org_filter(tmp_path: Path):
    embedder = DeterministicEmbedder()
    reranker = KeywordReranker()
    retriever = HybridRetriever.build(_sample_chunks(), embedder=embedder, reranker=reranker)

    hits_bm25 = retriever.retrieve("Aventro battery warranty", mode="bm25", top_k=2)
    assert hits_bm25[0].chunk.chunk_id == "c1"

    hits_dense = retriever.retrieve("uptime SLA CloudWay", mode="dense", top_k=2)
    assert hits_dense[0].chunk.chunk_id == "c2"

    hits_hybrid = retriever.retrieve("CloudWay pricing refund", mode="hybrid_rerank", top_k=2)
    assert hits_hybrid[0].chunk.chunk_id == "c3"
    assert hits_hybrid[0].rerank_score is not None

    filtered = retriever.retrieve("warranty uptime", mode="hybrid", top_k=3, org_filter="aventro_motors")
    assert all(h.chunk.org == "aventro_motors" for h in filtered)

    # Save & reload without pickle
    retriever.save(tmp_path)
    reloaded = HybridRetriever.load(tmp_path, embedder=embedder, reranker=reranker)
    assert len(reloaded.chunks) == 3
    assert reloaded.retrieve("EV battery warranty", mode="dense", top_k=1)[0].chunk.chunk_id == "c1"
