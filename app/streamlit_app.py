"""Interactive Streamlit UI talking to the FastAPI Hybrid-RAG backend."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Enterprise Hybrid-RAG Copilot",
    page_icon="📚",
    layout="wide",
)

st.title("Enterprise Policy & Contract Hybrid-RAG Copilot")
st.caption(
    "FAISS dense vectors + BM25 + Reciprocal Rank Fusion + Cross-Encoder reranking | "
    "LangGraph routing & refusal guardrails | Strict Pydantic citations via Groq"
)


@st.cache_data(ttl=15)
def fetch_health() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


health = fetch_health()

with st.sidebar:
    st.header("System Status")
    if health:
        badge = "🟢 Online" if health.get("index_loaded") else "🟡 Index Missing"
        st.markdown(f"**API:** {badge}")
        st.markdown(f"**Indexed Chunks:** {health.get('total_chunks', 0):,}")
        st.markdown(f"**Primary LLM:** `{health.get('primary_model')}`")
        st.markdown(f"**Fallback LLM:** `{health.get('fallback_model')}`")
        st.markdown(
            f"**Groq Key:** {'Configured' if health.get('groq_key_configured') else '⚠️ Missing'}"
        )
    else:
        st.error(f"Cannot reach FastAPI backend at `{API_BASE_URL}`. Start it with `uvicorn api.main:app --port 8000`.")

    st.divider()
    st.header("Retrieval Controls")
    orgs = ["All Organizations"] + (health.get("organizations", []) if health else [])
    org_choice = st.selectbox("Organization Filter", orgs)
    org_filter = None if org_choice == "All Organizations" else org_choice

    mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid_rerank", "hybrid", "dense", "bm25"],
        index=0,
        help="Compare classical BM25 vs. Dense FAISS vs. Hybrid RRF vs. Hybrid + Cross-Encoder Reranking.",
    )
    top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=8, value=5)
    retrieve_only = st.toggle("Retrieval-only mode (0 LLM calls)", value=False)

    st.divider()
    st.subheader("Sample Queries")
    samples = [
        "What warranty or safety protocol steps apply to Aventro Motors vehicles?",
        "What are the service level or pricing terms offered by CloudWay 24?",
        "Compare the support and escalation procedures across the documented policies.",
        "What is the weather forecast in Chennai tomorrow?",
    ]
    for idx, sample in enumerate(samples):
        if st.button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state["query_input"] = sample

query = st.text_area(
    "Ask a question about the indexed policies, pricing sheets, or vehicle specifications:",
    key="query_input",
    height=90,
    placeholder="e.g., What are the SLA uptime guarantees and refund rules?",
)

run_btn = st.button("Ask Copilot", type="primary", disabled=not (query and query.strip()))

if run_btn:
    payload = {
        "question": query.strip(),
        "org_filter": org_filter,
        "mode": mode,
        "top_k": top_k,
    }
    endpoint = "/retrieve" if retrieve_only else "/query"
    with st.spinner("Retrieving evidence and running grounded synthesis..." if not retrieve_only else "Retrieving chunks..."):
        try:
            resp = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=90)
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    if resp.status_code != 200:
        st.error(f"API error ({resp.status_code}): {resp.text}")
        st.stop()

    data = resp.json()

    if retrieve_only:
        st.subheader(f"Retrieved {len(data['chunks'])} Chunks ({data['latency_ms']} ms, mode=`{data['mode']}`)")
        for item in data["chunks"]:
            ch = item["chunk"]
            page_txt = f" | Page {ch['page']}" if ch.get("page") else ""
            scores = []
            if item.get("rerank_score") is not None:
                scores.append(f"rerank={item['rerank_score']:.3f}")
            if item.get("rrf_score") is not None:
                scores.append(f"rrf={item['rrf_score']:.4f}")
            if item.get("dense_score") is not None:
                scores.append(f"dense={item['dense_score']:.3f}")
            if item.get("bm25_score") is not None:
                scores.append(f"bm25={item['bm25_score']:.2f}")
            with st.expander(f"#{item['rank']} {ch['source_file']} — {ch['section']}{page_txt} ({', '.join(scores)})"):
                st.write(ch["text"])
    else:
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Route", data["route"])
        col2.metric("Confidence", data["confidence"].upper())
        col3.metric("Latency", f"{data['latency_ms']:.0f} ms")
        col4.metric("LLM Tokens", str(data.get("llm_tokens_used", 0)))
        col5.metric("Citation Valid", f"{data.get('citation_valid_rate', 1.0) * 100:.0f}%")

        if data.get("refused"):
            st.warning(f"**Grounded Refusal Triggered** (`{data['route']}`)\n\n{data['answer']}")
        else:
            st.success(f"**Answer** (Model: `{data.get('model_used') or 'n/a'}` | Query type: `{data['query_type']}`)")
            st.markdown(data["answer"])

        st.subheader(f"Verified Citations ({len(data.get('citations', []))})")
        if not data.get("citations"):
            st.caption("No citations emitted.")
        for i, cit in enumerate(data.get("citations", []), start=1):
            page_txt = f" | Page {cit['page']}" if cit.get("page") else ""
            with st.expander(f"[{i}] {cit['source_file']} — {cit['section']}{page_txt} (`{cit['chunk_id']}`)", expanded=True):
                st.markdown(f"> {cit['quote']}")

        with st.expander("Retrieval Diagnostics (Inspect Top-K Chunks & Scores)"):
            for item in data.get("retrieved_chunks", []):
                ch = item["chunk"]
                st.markdown(
                    f"**#{item['rank']} `{ch['chunk_id']}`** — `{ch['org']}` / `{ch['source_file']}` "
                    f"(section: *{ch['section']}*, dense={item.get('dense_score')}, bm25={item.get('bm25_score')}, "
                    f"rrf={item.get('rrf_score')}, rerank={item.get('rerank_score')})"
                )
                st.caption(ch["text"][:450] + ("..." if len(ch["text"]) > 450 else ""))
