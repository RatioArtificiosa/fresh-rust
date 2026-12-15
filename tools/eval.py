#!/usr/bin/env python3
"""Windows-safe entry point for the FreshRust evaluation harness."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.freshrust_eval.harness import main as harness_main


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation harness CLI and return its exit code."""
    return harness_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
