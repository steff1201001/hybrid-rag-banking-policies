"""Structured JSON logging for queries and retrieved context."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

_LOG_PATH: Path | None = None


def configure_logging(log_dir: Path) -> Path:
    global _LOG_PATH
    log_dir.mkdir(parents=True, exist_ok=True)
    _LOG_PATH = log_dir / "queries.jsonl"
    _LOG_PATH.touch(exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    return _LOG_PATH


def get_logger(name: str = "hybrid_rag"):
    return structlog.get_logger(name)


def write_query_log(event: dict[str, Any], log_path: Path | None = None) -> None:
    path = log_path or _LOG_PATH
    if path is None:
        return
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "rag_query",
        **event,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
