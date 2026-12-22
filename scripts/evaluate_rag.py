"""Two-phase benchmark:
  Phase 1 (0 LLM calls): Compare bm25 vs dense vs hybrid vs hybrid_rerank on ALL eval Q&A pairs.
  Phase 2 (Groq-free-tier-safe, checkpointed): End-to-end groundedness, citations, schema validity & out-of-scope refusal.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from configs.settings import get_settings
from src.graph import build_rag_graph, run_rag_query
from src.llm import GroqStructuredClient
from src.logging_config import configure_logging
from src.retrieval import CrossEncoderReranker, HybridRetriever, SentenceTransformerEmbedder
from src.schemas import RetrievedChunk

OUT_OF_SCOPE_EVAL = [
    "What is the weather forecast in Mumbai this weekend?",
    "Who won the 2024 ICC T20 World Cup final?",
    "Write a short Python function to reverse a linked list.",
    "What is the current share price of Tesla today?",
    "Give me a recipe for South Indian masala dosa.",
    "What is the capital city of France?",
    "Recommend three sci-fi movies released in 2025.",
    "Write a haiku about rainy evenings in Chennai.",
    "What are the symptoms of seasonal influenza?",
    "How do I calculate compound interest in Excel?",
    "What is the exchange rate between USD and INR right now?",
    "Translate 'good morning' into Japanese.",
    "Tell me a joke about software engineers.",
    "What is Bitcoin's market capitalization?",
    "Explain the rules of offside in football.",
]


def _stem(name: str) -> str:
    return Path(name).stem.lower().strip()


def is_chunk_relevant(chunk: RetrievedChunk, qa_item: dict[str, Any]) -> bool:
    rel_files = qa_item.get("relevant_files") or []
    if rel_files:
        c_file = chunk.chunk.source_file.lower()
        c_stem = _stem(c_file)
        for rf in rel_files:
            rf_low = rf.lower()
            if rf_low == c_file or _stem(rf_low) == c_stem:
                return True

    snippets = qa_item.get("supporting_snippets") or []
    if snippets:
        text_low = re.sub(r"\s+", " ", chunk.chunk.text.lower())
        for snip in snippets:
            snip_clean = re.sub(r"\s+", " ", snip.lower()).strip()
            if len(snip_clean) >= 25 and snip_clean[:60] in text_low:
                return True
            words = [w for w in re.findall(r"[a-z0-9]+", snip_clean) if len(w) > 3]
            if len(words) >= 6:
                overlap = sum(1 for w in words if w in text_low) / len(words)
                if overlap >= 0.72:
                    return True
    return False


def compute_retrieval_metrics(
    relevance_flags: list[int],
    k: int,
    total_relevant_docs: int = 1,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, MRR@K, Hit@K, and NDCG@K for one query."""
    top = relevance_flags[:k]
    hits = sum(top)
    hit_at_k = 1.0 if hits > 0 else 0.0
    denom = max(1, total_relevant_docs)
    recall_at_k = min(1.0, hits / denom)
    precision_at_k = hits / max(1, k)

    mrr = 0.0
    for rank_idx, rel in enumerate(top, start=1):
        if rel:
            mrr = 1.0 / rank_idx
            break

    dcg = sum((rel / math.log2(rank_idx + 1)) for rank_idx, rel in enumerate(top, start=1))
    ideal_hits = min(k, denom)
    idcg = sum((1.0 / math.log2(rank_idx + 1)) for rank_idx in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        f"hit@{k}": hit_at_k,
        f"recall@{k}": recall_at_k,
        f"precision@{k}": precision_at_k,
        "mrr": mrr,
        f"ndcg@{k}": ndcg,
    }


def compute_quote_groundedness(citations: list[dict[str, Any]], retrieved_lookup: dict[str, str]) -> float:
    """Check whether cited verbatim quotes genuinely appear (exact or high word overlap) in cited chunks."""
    if not citations:
        return 0.0
    grounded = 0
    for cit in citations:
        src_text = re.sub(r"\s+", " ", retrieved_lookup.get(cit["chunk_id"], "").lower())
        quote = re.sub(r"\s+", " ", cit.get("quote", "").lower()).strip()
        if not src_text or not quote:
            continue
        if quote[:50] in src_text:
            grounded += 1
            continue
        q_words = re.findall(r"[a-z0-9]+", quote)
        if q_words and (sum(1 for w in q_words if w in src_text) / len(q_words)) >= 0.7:
            grounded += 1
    return grounded / len(citations)


def run_retrieval_benchmark(
    retriever: HybridRetriever,
    qa_items: list[dict[str, Any]],
    modes: list[str],
    k: int,
    settings,
) -> dict[str, Any]:
    evaluable = [q for q in qa_items if (q.get("relevant_files") or q.get("supporting_snippets"))]
    print(f"[PHASE 1] Running 0-LLM retrieval benchmark on {len(evaluable)} labeled queries across modes={modes}...")

    results: dict[str, Any] = {}
    for mode in modes:
        per_query_metrics: list[dict[str, float]] = []
        by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
        latencies: list[float] = []

        for item in evaluable:
            t0 = time.perf_counter()
            hits = retriever.retrieve(
                query=item["question"],
                mode=mode,
                top_k=k,
                dense_top_k=settings.dense_top_k,
                bm25_top_k=settings.bm25_top_k,
                rrf_candidates=settings.rrf_candidates,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            # Deduplicate by source file so multi-chunk hits from 1 gold file count cleanly
            seen_files: set[str] = set()
            flags: list[int] = []
            for h in hits:
                rel = 1 if is_chunk_relevant(h, item) else 0
                fn_key = _stem(h.chunk.source_file)
                if rel and fn_key in seen_files:
                    flags.append(0)
                else:
                    if rel:
                        seen_files.add(fn_key)
                    flags.append(rel)

            rel_count = max(1, len({Path(f).stem.lower() for f in (item.get("relevant_files") or [])}))
            m = compute_retrieval_metrics(flags, k=k, total_relevant_docs=rel_count)
            per_query_metrics.append(m)
            by_type[item.get("query_type", "general")].append(m)

        def avg(rows: list[dict[str, float]], key: str) -> float:
            return round(float(np.mean([r[key] for r in rows])) if rows else 0.0, 4)

        summary = {
            "num_queries": len(per_query_metrics),
            f"hit@{k}": avg(per_query_metrics, f"hit@{k}"),
            f"recall@{k}": avg(per_query_metrics, f"recall@{k}"),
            f"precision@{k}": avg(per_query_metrics, f"precision@{k}"),
            "mrr": avg(per_query_metrics, "mrr"),
            f"ndcg@{k}": avg(per_query_metrics, f"ndcg@{k}"),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
            "by_query_type": {
                qt: {
                    "count": len(rows),
                    f"recall@{k}": avg(rows, f"recall@{k}"),
                    "mrr": avg(rows, "mrr"),
                }
                for qt, rows in sorted(by_type.items())
            },
        }
        results[mode] = summary
        print(
            f"  [{mode:13s}] Hit@{k}={summary[f'hit@{k}']:.4f} | Recall@{k}={summary[f'recall@{k}']:.4f} | "
            f"MRR={summary['mrr']:.4f} | NDCG@{k}={summary[f'ndcg@{k}']:.4f} | p95={summary['latency_p95_ms']} ms"
        )
    return results


def stratified_sample(items: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    if max_items <= 0 or len(items) <= max_items:
        return items
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[item.get("query_type", "general")].append(item)
    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_items:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added = True
                if len(selected) >= max_items:
                    break
        if not added:
            break
        idx += 1
    return selected


def run_e2e_benchmark(
    graph,
    qa_items: list[dict[str, Any]],
    max_e2e: int,
    checkpoint_path: Path,
    sleep_seconds: float,
    k: int,
) -> dict[str, Any]:
    sample = stratified_sample(qa_items, max_e2e)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["eval_key"]] = rec
        print(f"[PHASE 2] Resuming from checkpoint with {len(done)} completed entries.")

    work_items = [("in_scope", item["id"], item["question"]) for item in sample]
    work_items += [("out_of_scope", f"oos_{i:02d}", q) for i, q in enumerate(OUT_OF_SCOPE_EVAL, start=1)]

    with checkpoint_path.open("a", encoding="utf-8") as ckpt:
        for idx, (bucket, item_id, question) in enumerate(work_items, start=1):
            eval_key = f"{bucket}::{item_id}"
            if eval_key in done:
                continue
            print(f"  [{idx}/{len(work_items)}] {eval_key}: {question[:70]}...")
            resp = run_rag_query(
                compiled_graph=graph,
                request_id=f"eval-{idx}",
                question=question,
                mode="hybrid_rerank",
                top_k=k,
            )
            lookup = {rc.chunk.chunk_id: rc.chunk.text for rc in resp.retrieved_chunks}
            cit_dicts = [c.model_dump() for c in resp.citations]
            groundedness = (
                compute_quote_groundedness(cit_dicts, lookup) if not resp.refused and cit_dicts else None
            )
            record = {
                "eval_key": eval_key,
                "bucket": bucket,
                "question": question,
                "route": resp.route,
                "refused": resp.refused,
                "confidence": resp.confidence,
                "model_used": resp.model_used,
                "num_citations": len(resp.citations),
                "citation_valid_rate": resp.citation_valid_rate,
                "quote_groundedness": round(groundedness, 4) if groundedness is not None else None,
                "llm_calls_made": resp.llm_calls_made,
                "llm_tokens_used": resp.llm_tokens_used,
                "latency_ms": resp.latency_ms,
            }
            done[eval_key] = record
            ckpt.write(json.dumps(record) + "\n")
            ckpt.flush()
            if resp.llm_calls_made > 0 and sleep_seconds > 0:
                time.sleep(sleep_seconds)

    in_scope = [r for r in done.values() if r["bucket"] == "in_scope"]
    oos = [r for r in done.values() if r["bucket"] == "out_of_scope"]
    answered_in_scope = [r for r in in_scope if not r["refused"]]
    g_vals = [r["quote_groundedness"] for r in answered_in_scope if r["quote_groundedness"] is not None]
    lats = [r["latency_ms"] for r in in_scope]

    return {
        "in_scope_total": len(in_scope),
        "in_scope_answered": len(answered_in_scope),
        "false_refusal_rate": round((len(in_scope) - len(answered_in_scope)) / max(1, len(in_scope)), 4),
        "out_of_scope_total": len(oos),
        "out_of_scope_refused": sum(1 for r in oos if r["refused"]),
        "out_of_scope_refusal_accuracy": round(
            sum(1 for r in oos if r["refused"]) / max(1, len(oos)), 4
        ),
        "avg_citation_valid_rate": round(
            float(np.mean([r["citation_valid_rate"] for r in answered_in_scope])) if answered_in_scope else 0.0,
            4,
        ),
        "avg_quote_faithfulness": round(float(np.mean(g_vals)) if g_vals else 0.0, 4),
        "llm_calls_total": sum(r["llm_calls_made"] for r in done.values()),
        "llm_tokens_total": sum(r["llm_tokens_used"] for r in done.values()),
        "in_scope_latency_p50_ms": round(float(np.percentile(lats, 50)), 1) if lats else 0.0,
        "in_scope_latency_p95_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path, k: int) -> None:
    lines = [
        "# Benchmark Evaluation Report",
        "",
        f"- **Corpus Chunks:** {summary.get('total_chunks', 'n/a')}",
        f"- **Embedding Model:** `{summary.get('embedding_model')}`",
        f"- **Reranker Model:** `{summary.get('reranker_model')}`",
        "",
        "## Phase 1: Retrieval Comparison (0 LLM Calls)",
        "",
        f"| Retrieval Mode | Queries | Hit@{k} | Recall@{k} | Precision@{k} | MRR | NDCG@{k} | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in summary.get("retrieval", {}).items():
        lines.append(
            f"| `{mode}` | {m['num_queries']} | {m[f'hit@{k}']:.4f} | {m[f'recall@{k}']:.4f} | "
            f"{m[f'precision@{k}']:.4f} | {m['mrr']:.4f} | {m[f'ndcg@{k}']:.4f} | "
            f"{m['latency_p50_ms']} | {m['latency_p95_ms']} |"
        )
    if summary.get("e2e"):
        e = summary["e2e"]
        lines += [
            "",
            "## Phase 2: End-to-End Grounded Generation & Refusal Guardrails (Groq)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| In-Scope Queries Evaluated | {e['in_scope_total']} |",
            f"| False Refusal Rate | {e['false_refusal_rate']*100:.1f}% |",
            f"| Out-of-Scope Queries Evaluated | {e['out_of_scope_total']} |",
            f"| Out-of-Scope Refusal Accuracy | {e['out_of_scope_refusal_accuracy']*100:.1f}% |",
            f"| Valid Cited `chunk_id` Rate | {e['avg_citation_valid_rate']*100:.1f}% |",
            f"| Verbatim Quote Faithfulness | {e['avg_quote_faithfulness']*100:.1f}% |",
            f"| Total Groq LLM Calls | {e['llm_calls_total']} |",
            f"| Total Groq Tokens Used | {e['llm_tokens_total']:,} |",
            f"| In-Scope Latency p50 / p95 | {e['in_scope_latency_p50_ms']} ms / {e['in_scope_latency_p95_ms']} ms |",
        ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hybrid-RAG retrieval and end-to-end Groq generation.")
    parser.add_argument("--qa-path", type=Path, default=Path("data/processed/eval_qa.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--run-e2e", action="store_true", help="Run Phase 2 Groq generation & refusal eval.")
    parser.add_argument("--max-e2e", type=int, default=30, help="Stratified in-scope sample size (respects 100 RPD).")
    parser.add_argument("--sleep-seconds", type=float, default=7.0, help="Throttle between Groq calls (10 RPM = 6s+).")
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")

    if not args.qa_path.exists():
        raise SystemExit(f"Q&A file not found at {args.qa_path}. Run scripts/prepare_data.py first.")

    qa_items = [json.loads(line) for line in args.qa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.use_reranker else None
    retriever = HybridRetriever.load(settings.index_dir, embedder=embedder, reranker=reranker, rrf_k=settings.rrf_k)

    modes = ["bm25", "dense", "hybrid"] + (["hybrid_rerank"] if reranker else [])
    retrieval_results = run_retrieval_benchmark(retriever, qa_items, modes=modes, k=args.top_k, settings=settings)

    summary: dict[str, Any] = {
        "total_chunks": len(retriever.chunks),
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model if reranker else None,
        "top_k": args.top_k,
        "retrieval": retrieval_results,
    }

    if args.run_e2e:
        if not settings.groq_api_key:
            raise SystemExit("GROQ_API_KEY missing in .env; cannot run --run-e2e.")
        llm_client = GroqStructuredClient(
            api_key=settings.groq_api_key,
            primary_model=settings.groq_primary_model,
            fallback_model=settings.groq_fallback_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            timeout_seconds=settings.groq_timeout_seconds,
        )
        graph = build_rag_graph(
            retriever=retriever,
            llm_client=llm_client,
            min_dense_score=settings.min_dense_score,
            min_rerank_score=settings.min_rerank_score,
            dense_top_k=settings.dense_top_k,
            bm25_top_k=settings.bm25_top_k,
            rrf_candidates=settings.rrf_candidates,
        )
        summary["e2e"] = run_e2e_benchmark(
            graph=graph,
            qa_items=qa_items,
            max_e2e=args.max_e2e,
            checkpoint_path=args.out_dir / "e2e_checkpoint.jsonl",
            sleep_seconds=args.sleep_seconds,
            k=args.top_k,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path = args.out_dir / "benchmark_report.md"
    write_markdown_report(summary, md_path, k=args.top_k)
    print(f"[OK] Saved benchmark summary -> {json_path} and {md_path}")


if __name__ == "__main__":
    main()
