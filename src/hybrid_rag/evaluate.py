"""Golden-set evaluation: retrieval recall, citation accuracy, faithfulness, refusal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag.pipeline import HybridRAGPipeline


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    lowered = answer.lower()
    return all(keyword.lower() in lowered for keyword in keywords)


def evaluate_pipeline(
    pipeline: HybridRAGPipeline,
    golden_path: Path | None = None,
) -> dict[str, Any]:
    path = golden_path or pipeline.settings.golden_eval_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    k = int(payload.get("k") or pipeline.settings.rerank_k)
    items = payload["items"]

    in_scope = [item for item in items if not item.get("should_refuse")]
    out_scope = [item for item in items if item.get("should_refuse")]

    recall_hits = 0
    citation_hits = 0
    keyword_hits = 0
    faithfulness_scores: list[float] = []
    refusal_correct = 0
    details: list[dict[str, Any]] = []

    for item in items:
        result = pipeline.query(item["query"], filters=item.get("filters"))
        retrieved_docs = []
        for row in result.retrieved:
            if row["doc_id"] not in retrieved_docs:
                retrieved_docs.append(row["doc_id"])
        cited_docs = []
        for cite in result.citations:
            if cite["doc_id"] not in cited_docs:
                cited_docs.append(cite["doc_id"])

        expected = set(item.get("expected_doc_ids") or [])
        detail: dict[str, Any] = {
            "id": item["id"],
            "query": item["query"],
            "should_refuse": bool(item.get("should_refuse")),
            "refused": result.refused,
            "retrieved_doc_ids": retrieved_docs[:k],
            "cited_doc_ids": cited_docs,
            "confidence": result.confidence,
            "faithfulness": result.faithfulness,
            "answer": result.answer,
        }

        if item.get("should_refuse"):
            ok = result.refused
            if ok:
                refusal_correct += 1
            detail["refusal_correct"] = ok
        else:
            recall_ok = bool(expected & set(retrieved_docs[:k]))
            citation_ok = (not result.refused) and bool(expected & set(cited_docs))
            keywords_ok = (not result.refused) and _keyword_hit(result.answer, item.get("expected_keywords") or [])
            if recall_ok:
                recall_hits += 1
            if citation_ok:
                citation_hits += 1
            if keywords_ok:
                keyword_hits += 1
            if not result.refused:
                faithfulness_scores.append(result.faithfulness)
            detail.update(
                {
                    "recall_hit": recall_ok,
                    "citation_hit": citation_ok,
                    "keyword_hit": keywords_ok,
                }
            )
        details.append(detail)

    n_in = max(len(in_scope), 1)
    n_out = max(len(out_scope), 1)
    metrics = {
        "n_items": len(items),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(out_scope),
        "k": k,
        "retrieval_recall_at_k": round(recall_hits / n_in, 4),
        "citation_accuracy": round(citation_hits / n_in, 4),
        "answer_keyword_accuracy": round(keyword_hits / n_in, 4),
        "mean_faithfulness": round(sum(faithfulness_scores) / max(len(faithfulness_scores), 1), 4),
        "refusal_accuracy": round(refusal_correct / n_out, 4),
        "embedding_backend": pipeline.embedder.name,
        "generator": pipeline.generator.name,
        "details": details,
    }
    return metrics


def write_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(metrics)
    output_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
