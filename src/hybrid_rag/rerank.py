"""Lightweight reranker combining lexical overlap, dense similarity, and fusion rank."""

from __future__ import annotations

from hybrid_rag.embeddings import Embedder, tokenize
from hybrid_rag.retrieval import ScoredChunk

STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "to",
    "of",
    "and",
    "or",
    "for",
    "on",
    "in",
    "at",
    "by",
    "with",
    "what",
    "when",
    "how",
    "does",
    "do",
    "did",
    "can",
    "may",
    "from",
    "this",
    "that",
    "it",
    "as",
}


def content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def lexical_overlap(query: str, text: str) -> float:
    q = content_tokens(query)
    if not q:
        return 0.0
    d = content_tokens(text)
    return len(q & d) / len(q)


def query_coverage(query: str, texts: list[str]) -> float:
    q = content_tokens(query)
    if not q:
        return 0.0
    joined = content_tokens(" ".join(texts))
    return len(q & joined) / len(q)


class HybridReranker:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        if not candidates:
            return []
        query_vec = self.embedder.embed([query])[0]
        chunk_vecs = self.embedder.embed([c.chunk.text for c in candidates])
        rescored: list[ScoredChunk] = []
        max_fusion = max(c.score for c in candidates) or 1.0
        max_bm25 = max((c.bm25_score or 0.0) for c in candidates) or 1.0
        for candidate, vec in zip(candidates, chunk_vecs):
            dense = float(query_vec @ vec)
            lexical = lexical_overlap(query, candidate.chunk.title + " " + candidate.chunk.text)
            fusion = candidate.score / max_fusion
            bm25 = (candidate.bm25_score or 0.0) / max_bm25
            title_boost = 0.08 if lexical_overlap(query, candidate.chunk.title) >= 0.3 else 0.0
            rerank_score = min(
                1.0,
                0.40 * lexical + 0.30 * max(dense, 0.0) + 0.20 * fusion + 0.10 * bm25 + title_boost,
            )
            candidate.rerank_score = rerank_score
            candidate.score = rerank_score
            rescored.append(candidate)
        rescored.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return rescored[:top_k]
