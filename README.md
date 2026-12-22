# Enterprise Policy & Contract Hybrid-RAG Copilot

Production-style Retrieval-Augmented Generation (RAG) copilot built over multi-format enterprise policy, pricing, cloud SLA, and automotive specification documents (`RAG-Multi-Corpus`: **Aventro Motors** + **CloudWay 24**, MIT License).

Combines **dense semantic retrieval (FAISS)** and **lexical search (BM25Okapi)** via **Reciprocal Rank Fusion (RRF)** and **Cross-Encoder reranking**, orchestrated through a stateful **LangGraph** pipeline with **zero-LLM-cost refusal guardrails**, **Pydantic strict structured citations**, **FastAPI** serving, an interactive **Streamlit** UI, **Docker** packaging, and **GitHub Actions CI**.

---

## Architecture

```text
PDF / DOCX / MD / HTML (Aventro Motors + CloudWay 24)
        │
        ▼
[scripts/prepare_data.py] → manifest + ground-truth eval_qa.jsonl
        │
        ▼
[src/ingestion.py] → Structure-aware chunker (section + page metadata)
        │
        ▼
[scripts/build_index.py] → FAISS IndexFlatIP (BAAI/bge-small-en-v1.5)
                         + BM25Okapi (JSON tokens — no unsafe pickle)
        │
        ▼
[src/graph.py — LangGraph StateGraph]
  route_query (query type + out-of-scope check)
      ├── obvious out-of-scope ──► safe_refuse (0 LLM calls)
      └── retrieve (BM25 | Dense | Hybrid RRF | Hybrid + CrossEncoder)
              │
              ▼
         grade_confidence (calibrated retrieval threshold gate)
              ├── below threshold ──► safe_refuse (0 LLM calls)
              └── generate_answer (Groq strict JSON Schema: openai/gpt-oss-120b → fallback 20b)
                      │
                      ▼
                 validate_citations (drops any unretrieved chunk_id)
                      │
                      ▼
         FastAPI (/health, /stats, /retrieve, /query) ◄── Streamlit UI
```

---

## Key Engineering Highlights

- **Hybrid Retrieval + Reranking:** Compares `bm25`, `dense`, `hybrid` (RRF `k=60`), and `hybrid_rerank` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) side by side.
- **Groq Free-Tier Engineering (Dec 2026):** Targets active production models `openai/gpt-oss-120b` with automatic failover to `openai/gpt-oss-20b` (separate 100 RPD quota), `retry-after` exponential backoff for `429` limits (`10 RPM / 100 RPD / 8K TPM`), and **strict `json_schema` constrained decoding** (`strict: true`) validated by Pydantic v2.
- **Zero-LLM-Cost Refusal Gate:** Out-of-scope prompts and low-confidence retrievals short-circuit to safe refusal *before* calling the LLM, eliminating hallucinations and conserving API quota.
- **No-Pickle Persistence:** Persists `faiss.index`, `chunks.jsonl`, and `bm25_tokens.json` safely.
- **Structured Observability & CI:** JSON logs with `X-Request-ID` correlation headers, token/latency tracking, `ruff` linting, and offline `pytest` unit tests run automatically in GitHub Actions.
- **Single-Container Free Deployment:** `Dockerfile` + `start.sh` run FastAPI (`:8000`) and Streamlit (`:7860`) inside one Hugging Face Spaces Docker container (non-root UID `1000`, `/tmp` writable HF caches).

---

## Quickstart (Local)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure secrets (get a free key at https://console.groq.com/keys)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...

# 3. Download RAG-Multi-Corpus (Aventro Motors + CloudWay 24) & parse ground-truth Q&A
python -m scripts.prepare_data

# 4. Build FAISS + BM25 hybrid index
python -m scripts.build_index

# 5. Run Phase 1 retrieval benchmark (0 LLM calls — evaluates ALL labeled queries)
python -m scripts.evaluate_rag

# 6. Run Phase 2 end-to-end Groq benchmark (checkpointed & throttled for 10 RPM / 100 RPD)
python -m scripts.evaluate_rag --run-e2e --max-e2e 30 --sleep-seconds 7.0

# 7. Run unit tests & lint
ruff check src api scripts tests configs
pytest -v

# 8. Launch API and Streamlit UI (two terminals)
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
streamlit run app/streamlit_app.py --server.port 8501
```

---

## Benchmark Results

> Run `python -m scripts.evaluate_rag --run-e2e --max-e2e 30` and paste the generated table from `eval/benchmark_report.md` here — **never commit placeholder metrics**.

| Retrieval Mode | Queries | Hit@5 | Recall@5 | Precision@5 | MRR | NDCG@5 | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | — | — | — | — | — | — | — |
| `dense` | — | — | — | — | — | — | — |
| `hybrid` | — | — | — | — | — | — | — |
| `hybrid_rerank` | — | — | — | — | — | — | — |

---

## Deploy Live for Free on Hugging Face Spaces (Docker SDK)

1. *(Recommended for instant cold-starts)* Build `index/` locally, remove the `index/*` ignore lines in `.gitignore`, and push the compact `index/` folder (typically a few MB).
2. Create a new **Space** on Hugging Face → select **Docker (Blank)** → **CPU Basic (Free: 2 vCPU, 16 GB RAM)**.
3. Push this repository to the Space remote (`git push hf main`).
4. In Space **Settings → Variables and secrets**, add secret `GROQ_API_KEY` (never commit `.env`).
5. Your app will boot FastAPI + Streamlit cleanly on port `7860` and expose a public `.hf.space` demo URL.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status, chunk count, orgs, active Groq models |
| `GET` | `/stats` | Corpus statistics, embedding/reranker configuration |
| `POST` | `/retrieve` | Retrieval-only diagnostics across `bm25`, `dense`, `hybrid`, `hybrid_rerank` |
| `POST` | `/query` | Full LangGraph RAG pipeline with verified citations and refusal metrics |

---

## Dataset Attribution

Uses the MIT-licensed [RAG-Multi-Corpus](https://github.com/udayallu/RAG-Multi-Corpus) synthetic enterprise dataset (Allu et al., 2025) — zero proprietary or confidential employer data.

## License

MIT
