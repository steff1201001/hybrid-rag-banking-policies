from __future__ import annotations

import os
from pathlib import Path

import pytest

from hybrid_rag.config import Settings
from hybrid_rag.pipeline import HybridRAGPipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    chroma_dir = tmp_path_factory.mktemp("chroma")
    log_dir = tmp_path_factory.mktemp("logs")
    os.environ["RAG_EMBEDDING_BACKEND"] = os.getenv("RAG_EMBEDDING_BACKEND", "auto")
    return Settings(
        data_dir=ROOT / "data" / "documents",
        golden_eval_path=ROOT / "data" / "golden_eval.json",
        chroma_dir=chroma_dir,
        log_dir=log_dir,
        collection_name="test_banking_policies",
        embedding_backend=os.getenv("RAG_EMBEDDING_BACKEND", "auto"),
    )


@pytest.fixture(scope="session")
def pipeline(settings: Settings) -> HybridRAGPipeline:
    return HybridRAGPipeline(settings)
