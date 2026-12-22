"""Environment-backed application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets & Groq LLM configuration (active Dec 2026 free-tier models)
    groq_api_key: str = Field(default="", description="Groq API key loaded from env/secrets.")
    groq_primary_model: str = Field(default="openai/gpt-oss-120b")
    groq_fallback_model: str = Field(default="openai/gpt-oss-20b")
    groq_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    groq_max_tokens: int = Field(default=900, ge=128, le=4096)
    groq_timeout_seconds: int = Field(default=45, ge=5, le=120)

    # Local CPU embeddings & reranker
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    use_reranker: bool = Field(default=True)

    # Chunking & Hybrid Retrieval
    chunk_size_chars: int = Field(default=1200, ge=200, le=4000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=1000)
    dense_top_k: int = Field(default=15, ge=1, le=50)
    bm25_top_k: int = Field(default=15, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_candidates: int = Field(default=12, ge=1, le=50)
    final_top_k: int = Field(default=5, ge=1, le=15)

    # Confidence thresholds for deterministic zero-LLM-cost out-of-scope refusal
    min_dense_score: float = Field(default=0.38)
    min_rerank_score: float = Field(default=-2.5)

    # Storage paths
    docs_dir: Path = Field(default=Path("data/processed"))
    index_dir: Path = Field(default=Path("index"))

    # Logging & Frontend
    log_level: str = Field(default="INFO")
    api_base_url: str = Field(default="http://127.0.0.1:8000")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
