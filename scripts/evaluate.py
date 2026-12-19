#!/usr/bin/env python3
"""Run the golden evaluation set and print computed metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.config import get_settings
from hybrid_rag.evaluate import evaluate_pipeline, write_metrics
from hybrid_rag.pipeline import HybridRAGPipeline


def main() -> None:
    settings = get_settings()
    pipeline = HybridRAGPipeline(settings)
    metrics = evaluate_pipeline(pipeline)
    output = ROOT / "logs" / "eval_metrics.json"
    write_metrics(metrics, output)
    summary = {k: v for k, v in metrics.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    print(f"Wrote full results to {output}")


if __name__ == "__main__":
    main()
