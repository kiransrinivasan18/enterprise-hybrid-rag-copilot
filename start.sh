#!/usr/bin/env bash
set -euo pipefail

echo "Starting FastAPI backend on 127.0.0.1:8000..."
uvicorn api.main:app --host 127.0.0.1 --port 8000 --log-level info &
API_PID=$!

cleanup() {
    echo "Shutting down backend (PID=$API_PID)..."
    kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT SIGTERM SIGINT

echo "Waiting for FastAPI /health endpoint..."
for i in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "FastAPI backend is healthy."
        break
    fi
    sleep 2
done

PORT="${PORT:-7860}"
echo "Starting Streamlit frontend on 0.0.0.0:${PORT}..."
exec streamlit run app/streamlit_app.py \
    --server.port "${PORT}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
