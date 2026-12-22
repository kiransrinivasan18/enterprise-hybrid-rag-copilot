"""Unit tests for retrieval IR metrics and quote groundedness scoring."""

import math

from scripts.evaluate_rag import compute_quote_groundedness, compute_retrieval_metrics


def test_retrieval_metrics_perfect_rank1():
    m = compute_retrieval_metrics([1, 0, 0, 0, 0], k=5, total_relevant_docs=1)
    assert m["hit@5"] == 1.0
    assert m["recall@5"] == 1.0
    assert m["precision@5"] == 0.2
    assert m["mrr"] == 1.0
    assert math.isclose(m["ndcg@5"], 1.0)


def test_retrieval_metrics_rank2_partial():
    m = compute_retrieval_metrics([0, 1, 0, 0, 0], k=5, total_relevant_docs=2)
    assert m["hit@5"] == 1.0
    assert m["recall@5"] == 0.5
    assert math.isclose(m["mrr"], 0.5)
    assert 0.0 < m["ndcg@5"] < 1.0


def test_retrieval_metrics_miss():
    m = compute_retrieval_metrics([0, 0, 0, 0, 0], k=5, total_relevant_docs=1)
    assert all(v == 0.0 for v in m.values())


def test_quote_groundedness():
    lookup = {"c1": "CloudWay 24 offers a 99.95% monthly uptime guarantee for enterprise tiers."}
    score = compute_quote_groundedness(
        [{"chunk_id": "c1", "quote": "99.95% monthly uptime guarantee"}],
        lookup,
    )
    assert score == 1.0

    bad = compute_quote_groundedness(
        [{"chunk_id": "c1", "quote": "guaranteed 100% refund forever without limits"}],
        lookup,
    )
    assert bad == 0.0
