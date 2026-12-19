"""Runtime configuration for the hybrid RAG system."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = ROOT_DIR / "data" / "documents"
    golden_eval_path: Path = ROOT_DIR / "data" / "golden_eval.json"
    chroma_dir: Path = ROOT_DIR / ".chroma"
    log_dir: Path = ROOT_DIR / "logs"
    collection_name: str = "banking_policies"

    embedding_backend: str = "auto"  # auto | minilm | hashing
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hashing_dim: int = 384

    chunk_size: int = 420
    chunk_overlap: int = 80

    dense_k: int = 8
    bm25_k: int = 8
    rrf_k: int = 60
    rerank_k: int = 5
    fusion_candidates: int = 12

    refusal_score_threshold: float = 0.18
    refusal_coverage_threshold: float = 0.28
    min_confidence: float = 0.22

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    host: str = "0.0.0.0"
    port: int = 8000


def get_settings() -> Settings:
    settings = Settings()
    # Allow OPENAI_API_KEY without the RAG_ prefix, which is the usual convention.
    import os

    if not settings.openai_api_key:
        settings.openai_api_key = os.getenv("OPENAI_API_KEY")
    return settings
