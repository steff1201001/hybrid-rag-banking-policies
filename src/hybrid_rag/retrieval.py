"""Hybrid dense + BM25 retrieval with reciprocal rank fusion and metadata filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from hybrid_rag.documents import Chunk
from hybrid_rag.embeddings import Embedder, tokenize


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


def metadata_matches(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None or expected == "":
            continue
        actual = chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif str(actual).lower() != str(expected).lower():
            return False
    return True


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        chroma_dir,
        collection_name: str,
        dense_k: int = 8,
        bm25_k: int = 8,
        rrf_k: int = 60,
    ) -> None:
        import chromadb

        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.embedder = embedder
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.rrf_k = rrf_k

        self.tokenized_corpus = [tokenize(c.text + " " + c.title) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._ensure_index()

    def _ensure_index(self) -> None:
        existing = self.collection.count()
        expected_ids = [c.chunk_id for c in self.chunks]
        if existing == len(self.chunks):
            stored = self.collection.get(include=[])
            if set(stored.get("ids") or []) == set(expected_ids):
                return
        # Rebuild the collection when the corpus or embedding backend changes.
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        embeddings = self.embedder.embed([c.text for c in self.chunks])
        self.collection.add(
            ids=expected_ids,
            documents=[c.text for c in self.chunks],
            metadatas=[_chroma_metadata(c.metadata) for c in self.chunks],
            embeddings=embeddings.tolist(),
        )

    def _candidate_chunks(self, filters: dict[str, Any] | None) -> list[Chunk]:
        return [c for c in self.chunks if metadata_matches(c, filters)]

    def dense_search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        candidates = self._candidate_chunks(filters)
        if not candidates:
            return []
        query_vec = self.embedder.embed([query])[0]
        where = _chroma_where(filters)
        n_results = min(max(k, 1), len(candidates))
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec.tolist()],
            "n_results": n_results,
            "include": ["distances", "metadatas", "documents"],
        }
        if where:
            kwargs["where"] = where
        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        scored: list[ScoredChunk] = []
        allowed = {c.chunk_id for c in candidates}
        for rank, (chunk_id, distance) in enumerate(zip(ids, distances), start=1):
            if chunk_id not in allowed:
                continue
            chunk = self.chunk_by_id[chunk_id]
            dense_score = 1.0 - float(distance)
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    score=dense_score,
                    dense_rank=rank,
                    dense_score=dense_score,
                )
            )
        return scored

    def bm25_search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked: list[tuple[int, float]] = []
        for idx, chunk in enumerate(self.chunks):
            if metadata_matches(chunk, filters):
                ranked.append((idx, float(scores[idx])))
        ranked.sort(key=lambda item: item[1], reverse=True)
        results: list[ScoredChunk] = []
        for rank, (idx, score) in enumerate(ranked[:k], start=1):
            if score <= 0:
                continue
            results.append(
                ScoredChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    bm25_rank=rank,
                    bm25_score=score,
                )
            )
        return results

    def hybrid_search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        fusion_candidates: int = 12,
    ) -> list[ScoredChunk]:
        dense_hits = self.dense_search(query, self.dense_k, filters)
        bm25_hits = self.bm25_search(query, self.bm25_k, filters)
        fused = reciprocal_rank_fusion(
            [
                [hit.chunk.chunk_id for hit in dense_hits],
                [hit.chunk.chunk_id for hit in bm25_hits],
            ],
            k=self.rrf_k,
        )
        dense_map = {hit.chunk.chunk_id: hit for hit in dense_hits}
        bm25_map = {hit.chunk.chunk_id: hit for hit in bm25_hits}
        ordered_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:fusion_candidates]
        results: list[ScoredChunk] = []
        for chunk_id in ordered_ids:
            dense_hit = dense_map.get(chunk_id)
            bm25_hit = bm25_map.get(chunk_id)
            chunk = self.chunk_by_id[chunk_id]
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=fused[chunk_id],
                    dense_rank=dense_hit.dense_rank if dense_hit else None,
                    bm25_rank=bm25_hit.bm25_rank if bm25_hit else None,
                    dense_score=dense_hit.dense_score if dense_hit else None,
                    bm25_score=bm25_hit.bm25_score if bm25_hit else None,
                )
            )
        return results


def _chroma_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value if value is not None else ""
        else:
            clean[key] = str(value)
    return clean


def _chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    clauses = []
    for key, expected in filters.items():
        if expected is None or expected == "":
            continue
        if isinstance(expected, (list, tuple, set)):
            clauses.append({key: {"$in": list(expected)}})
        else:
            clauses.append({key: expected})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
