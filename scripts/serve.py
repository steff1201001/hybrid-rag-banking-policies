#!/usr/bin/env python3
"""Start the FastAPI demo server."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.__main__ import main

if __name__ == "__main__":
    main()
