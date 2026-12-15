#!/usr/bin/env python3
"""Build a compiler-verified Rust repair dataset from JSONL seeds."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine.pipeline import run_pipeline, write_outputs

DEFAULT_EVAL_TASKS = REPO_ROOT / "eval" / "sealed" / "tasks.jsonl"
DEFAULT_SHUFFLE_SEED = 20261215


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_dataset.py",
        description="Compile-verify seeds, mutate, dedup, and write chat JSONL.",
    )
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-card", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--eval-tasks", type=Path, default=DEFAULT_EVAL_TASKS)
    parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = args.output.expanduser()
    data_card = (
        args.data_card.expanduser()
        if args.data_card is not None
        else output.with_suffix(".card.json")
    )
    report = (
        args.report.expanduser()
        if args.report is not None
        else output.with_suffix(".report.json")
    )
    seeds = args.seeds.expanduser()
    eval_tasks = args.eval_tasks.expanduser()

    try:
        result = run_pipeline(seeds, eval_tasks, args.shuffle_seed)
        write_outputs(result, output, data_card, report)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = {
        **result.summary,
        "data_card": str(data_card),
        "output": str(output),
        "report": str(report),
    }
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
