# Benchmark Evaluation Report

- **Corpus Chunks:** 2690
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Reranker Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Phase 1: Retrieval Comparison (0 LLM Calls)

| Retrieval Mode | Queries | Hit@5 | Recall@5 | Precision@5 | MRR | NDCG@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 385 | 0.8597 | 0.8597 | 0.1730 | 0.7845 | 0.8055 | 4.6 | 6.3 |
| `dense` | 385 | 0.9169 | 0.9169 | 0.1865 | 0.8713 | 0.8907 | 13.9 | 16.3 |
| `hybrid` | 385 | 0.9195 | 0.9195 | 0.1870 | 0.8807 | 0.8972 | 22.5 | 27.3 |
| `hybrid_rerank` | 385 | 0.9117 | 0.9117 | 0.1881 | 0.8533 | 0.8818 | 333.3 | 652.9 |

## Phase 2: End-to-End Grounded Generation & Refusal Guardrails (Groq)

| Metric | Value |
|---|---:|
| In-Scope Queries Evaluated | 30 |
| False Refusal Rate | 10.0% |
| Out-of-Scope Queries Evaluated | 15 |
| Out-of-Scope Refusal Accuracy | 100.0% |
| Valid Cited `chunk_id` Rate | 98.2% |
| Verbatim Quote Faithfulness | 100.0% |
| Total Groq LLM Calls | 30 |
| Total Groq Tokens Used | 47,456 |
| In-Scope Latency p50 / p95 | 1524.0 ms / 5034.0 ms |
