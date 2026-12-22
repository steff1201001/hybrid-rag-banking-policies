"""FastAPI service and demo UI for the hybrid RAG system."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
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
    version="1.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    category: str | None = Field(default=None, max_length=40)
    product_line: str | None = Field(default=None, max_length=40)
    jurisdiction: str | None = Field(default=None, max_length=16)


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


@app.middleware("http")
async def reject_cross_site_writes(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        site = request.headers.get("sec-fetch-site")
        if site and site not in {"same-origin", "none"}:
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
    return await call_next(request)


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


@app.get("/examples")
def examples() -> dict[str, Any]:
    payload = json.loads(settings.golden_eval_path.read_text(encoding="utf-8"))
    items = []
    for item in payload.get("items", []):
        items.append(
            {
                "id": item.get("id"),
                "query": item.get("query"),
                "should_refuse": bool(item.get("should_refuse")),
                "filters": item.get("filters") or {},
            }
        )
    return {"items": items}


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
def evaluate(details: bool = False) -> dict[str, Any]:
    rag = get_pipeline()
    metrics = evaluate_pipeline(rag)
    if not details:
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
