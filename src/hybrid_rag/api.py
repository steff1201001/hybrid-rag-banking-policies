"""FastAPI service and demo UI for the hybrid RAG system."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from hybrid_rag.config import get_settings
from hybrid_rag.evaluate import evaluate_pipeline
from hybrid_rag.pipeline import HybridRAGPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

settings = get_settings()
pipeline: HybridRAGPipeline | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Advanced Hybrid RAG System for Banking Policies & Product Knowledge",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    category: str | None = None
    product_line: str | None = None
    jurisdiction: str | None = None


class QueryResponse(BaseModel):
    query_id: str
    query: str
    answer: str
    refused: bool
    confidence: float
    citations: list[dict[str, Any]]
    retrieved: list[dict[str, Any]]
    generator: str
    embedding_backend: str
    latency_ms: float
    filters: dict[str, Any]
    faithfulness: float


def get_pipeline() -> HybridRAGPipeline:
    global pipeline
    if pipeline is None:
        pipeline = HybridRAGPipeline(settings)
    return pipeline


@app.get("/health")
def health() -> dict[str, Any]:
    rag = get_pipeline()
    return {
        "status": "ok",
        "documents": len(rag.documents),
        "chunks": len(rag.chunks),
        "embedding_backend": rag.embedder.name,
        "generator": rag.generator.name,
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    rag = get_pipeline()
    filters = {
        "category": request.category,
        "product_line": request.product_line,
        "jurisdiction": request.jurisdiction,
    }
    try:
        result = rag.query(request.query, filters=filters)
    except Exception as exc:  # pragma: no cover - defensive API boundary
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QueryResponse(**result.__dict__)


@app.get("/evaluate")
def evaluate() -> dict[str, Any]:
    rag = get_pipeline()
    metrics = evaluate_pipeline(rag)
    metrics.pop("details", None)
    return metrics


@app.get("/")
def demo_ui() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Demo UI is missing")
    return FileResponse(index)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
