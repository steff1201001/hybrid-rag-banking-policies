"""Answer generation with OpenAI when configured, otherwise an extractive local fallback."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

from hybrid_rag.rerank import content_tokens, lexical_overlap
from hybrid_rag.retrieval import ScoredChunk

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
REFUSAL_TEXT = (
    "I cannot answer that from the available banking policy and product documents. "
    "Please ask about Northbridge Bank products, fees, eligibility, or servicing policies."
)


def build_citations(chunks: list[ScoredChunk]) -> list[dict[str, Any]]:
    citations = []
    for idx, item in enumerate(chunks, start=1):
        citations.append(
            {
                "id": idx,
                "chunk_id": item.chunk.chunk_id,
                "doc_id": item.chunk.doc_id,
                "title": item.chunk.title,
                "category": item.chunk.metadata.get("category"),
                "product_line": item.chunk.metadata.get("product_line"),
                "excerpt": item.chunk.text[:280],
                "score": round(float(item.rerank_score or item.score), 4),
            }
        )
    return citations


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for idx, item in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] ({item.chunk.doc_id} | {item.chunk.title})\n{item.chunk.text}"
        )
    return "\n\n".join(blocks)


class ExtractiveGenerator:
    """Local mock LLM that answers only from retrieved sentences."""

    name = "extractive-local"

    def generate(self, query: str, chunks: list[ScoredChunk]) -> str:
        if not chunks:
            return REFUSAL_TEXT
        query_terms = content_tokens(query)
        candidates: list[tuple[float, int, str, set[str]]] = []
        for idx, item in enumerate(chunks, start=1):
            sentences = [s.strip(" #") for s in SENTENCE_RE.split(item.chunk.text) if s.strip(" #")]
            sentences = [s for s in sentences if len(s.split()) >= 6]
            if not sentences:
                sentences = [item.chunk.text]
            rank_bonus = 0.22 * (item.rerank_score or 0.0) + 0.08 * (len(chunks) - idx + 1)
            title_bonus = 0.35 * lexical_overlap(query, item.chunk.title)
            for sentence in sentences:
                sent_terms = content_tokens(sentence)
                overlap_terms = query_terms & sent_terms
                if not overlap_terms:
                    continue
                overlap = len(overlap_terms) / max(len(query_terms), 1)
                numeric_bonus = 0.08 if any(ch.isdigit() for ch in sentence) else 0.0
                candidates.append(
                    (overlap + rank_bonus + numeric_bonus + title_bonus, idx, sentence, overlap_terms)
                )
        candidates.sort(key=lambda row: row[0], reverse=True)

        chosen: list[tuple[int, str]] = []
        seen: set[str] = set()
        covered: set[str] = set()
        # Greedy coverage keeps fee, rate, and eligibility sentences that share query terms.
        while candidates and len(chosen) < 5:
            best_i = None
            best_score = -1.0
            for i, (base, cite_id, sentence, overlap_terms) in enumerate(candidates):
                gain = len(overlap_terms - covered)
                score = base + 0.25 * gain
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                break
            _, cite_id, sentence, overlap_terms = candidates.pop(best_i)
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((cite_id, sentence))
            covered |= overlap_terms
        if not chosen:
            top = chunks[0]
            chosen = [(1, top.chunk.text[:400])]
        lines = [f"{sentence} [{cite_id}]" for cite_id, sentence in chosen]
        return " ".join(lines)


class OpenAIGenerator:
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, query: str, chunks: list[ScoredChunk]) -> str:
        context = format_context(chunks)
        system = (
            "You are a banking policy assistant for Northbridge Bank. "
            "Answer only using the numbered context passages. "
            "Cite sources inline like [1] or [2]. "
            "If the context is insufficient, say you cannot answer from the available documents. "
            "Do not invent fees, rates, or policy rules."
        )
        user = f"Question: {query}\n\nContext:\n{context}"
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=45.0) as client:
            response = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"]["content"].strip()


def build_generator(api_key: str | None, model: str, base_url: str):
    key = api_key or os.getenv("OPENAI_API_KEY")
    if key:
        return OpenAIGenerator(api_key=key, model=model, base_url=base_url)
    return ExtractiveGenerator()


def answer_faithfulness(answer: str, chunks: list[ScoredChunk]) -> float:
    """Share of answer content tokens that appear in the retrieved context."""
    answer_tokens = content_tokens(answer)
    # Drop citation markers' leftover digits-only tokens already handled by tokenizer.
    if not answer_tokens:
        return 1.0
    context_tokens = content_tokens(" ".join(c.chunk.text + " " + c.chunk.title for c in chunks))
    supported = answer_tokens & context_tokens
    return len(supported) / len(answer_tokens)
