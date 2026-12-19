"""End-to-end hybrid RAG pipeline: retrieve, rerank, refuse or generate, cite."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.documents import Chunk, chunk_documents, load_documents
from hybrid_rag.embeddings import build_embedder
from hybrid_rag.generate import REFUSAL_TEXT, answer_faithfulness, build_citations, build_generator
from hybrid_rag.logging_setup import configure_logging, get_logger, write_query_log
from hybrid_rag.rerank import HybridReranker, query_coverage
from hybrid_rag.retrieval import HybridRetriever, ScoredChunk


@dataclass
class RAGResponse:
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
    filters: dict[str, Any] = field(default_factory=dict)
    faithfulness: float = 0.0


class HybridRAGPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_dir)
        self.log = get_logger()
        self.documents = load_documents(self.settings.data_dir)
        self.chunks: list[Chunk] = chunk_documents(
            self.documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.embedder = build_embedder(
            backend=self.settings.embedding_backend,
            model_name=self.settings.embedding_model,
            hashing_dim=self.settings.hashing_dim,
        )
        self.retriever = HybridRetriever(
            chunks=self.chunks,
            embedder=self.embedder,
            chroma_dir=self.settings.chroma_dir,
            collection_name=self.settings.collection_name,
            dense_k=self.settings.dense_k,
            bm25_k=self.settings.bm25_k,
            rrf_k=self.settings.rrf_k,
        )
        self.reranker = HybridReranker(self.embedder)
        self.generator = build_generator(
            api_key=self.settings.openai_api_key,
            model=self.settings.openai_model,
            base_url=self.settings.openai_base_url,
        )

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        fused = self.retriever.hybrid_search(
            query,
            filters=filters,
            fusion_candidates=self.settings.fusion_candidates,
        )
        return self.reranker.rerank(query, fused, top_k=self.settings.rerank_k)

    def _confidence(self, query: str, ranked: list[ScoredChunk]) -> tuple[float, float]:
        if not ranked:
            return 0.0, 0.0
        top = float(ranked[0].rerank_score or ranked[0].score)
        coverage = query_coverage(query, [c.chunk.title + " " + c.chunk.text for c in ranked])
        confidence = 0.55 * top + 0.45 * coverage
        return confidence, coverage

    def should_refuse(self, query: str, ranked: list[ScoredChunk]) -> tuple[bool, float, float]:
        confidence, coverage = self._confidence(query, ranked)
        if not ranked:
            return True, confidence, coverage
        top = float(ranked[0].rerank_score or 0.0)
        refuse = (
            coverage < self.settings.refusal_coverage_threshold
            or top < self.settings.refusal_score_threshold
            or confidence < self.settings.min_confidence
        )
        return refuse, confidence, coverage

    def query(self, query: str, filters: dict[str, Any] | None = None) -> RAGResponse:
        started = time.perf_counter()
        query_id = str(uuid.uuid4())
        filters = {k: v for k, v in (filters or {}).items() if v not in (None, "")}
        ranked = self.retrieve(query, filters=filters)
        refuse, confidence, coverage = self.should_refuse(query, ranked)
        if refuse:
            answer = REFUSAL_TEXT
            citations = []
            faithfulness = 1.0
            cited_chunks = []
        else:
            answer = self.generator.generate(query, ranked)
            cited_ids = {int(num) for num in re.findall(r"\[(\d+)\]", answer)}
            cited_chunks = [ranked[i - 1] for i in sorted(cited_ids) if 1 <= i <= len(ranked)] or ranked[:1]
            citations = build_citations(cited_chunks)
            # Keep citation ids aligned with the markers used in the answer text.
            for cite, original_idx in zip(citations, sorted(cited_ids) or [1]):
                cite["id"] = original_idx
            faithfulness = answer_faithfulness(answer, ranked)
        latency_ms = (time.perf_counter() - started) * 1000
        retrieved_payload = [
            {
                "chunk_id": item.chunk.chunk_id,
                "doc_id": item.chunk.doc_id,
                "title": item.chunk.title,
                "score": round(float(item.rerank_score or item.score), 4),
                "dense_rank": item.dense_rank,
                "bm25_rank": item.bm25_rank,
                "text": item.chunk.text,
                "metadata": item.chunk.metadata,
            }
            for item in ranked
        ]
        response = RAGResponse(
            query_id=query_id,
            query=query,
            answer=answer,
            refused=refuse,
            confidence=round(confidence, 4),
            citations=citations,
            retrieved=retrieved_payload,
            generator=self.generator.name,
            embedding_backend=self.embedder.name,
            latency_ms=round(latency_ms, 2),
            filters=filters,
            faithfulness=round(faithfulness, 4),
        )
        log_event = {
            "query_id": query_id,
            "query": query,
            "filters": filters,
            "refused": refuse,
            "confidence": response.confidence,
            "coverage": round(coverage, 4),
            "generator": response.generator,
            "embedding_backend": response.embedding_backend,
            "latency_ms": response.latency_ms,
            "retrieved": [
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "score": row["score"],
                    "dense_rank": row["dense_rank"],
                    "bm25_rank": row["bm25_rank"],
                    "text": row["text"],
                }
                for row in retrieved_payload
            ],
            "citations": citations,
            "answer": answer,
        }
        write_query_log(log_event, self.settings.log_dir / "queries.jsonl")
        self.log.info("rag_query", **log_event)
        return response
