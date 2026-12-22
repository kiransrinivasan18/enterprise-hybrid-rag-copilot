FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf_home \
    TRANSFORMERS_CACHE=/tmp/hf_home/transformers \
    SENTENCE_TRANSFORMERS_HOME=/tmp/hf_home/sentence_transformers \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    API_BASE_URL=http://127.0.0.1:8000 \
    INDEX_DIR=/app/index \
    DOCS_DIR=/app/data/processed

WORKDIR /app

# System dependencies for faiss / numpy / healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lean
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy codebase
COPY . .

# Make startup script executable and ensure writable /tmp cache for non-root UID 1000 (HF Spaces)
RUN chmod +x /app/start.sh \
    && useradd -m -u 1000 appuser \
    && mkdir -p /tmp/hf_home /app/index /app/data/processed \
    && chown -R appuser:appuser /app /tmp/hf_home

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["/app/start.sh"]
