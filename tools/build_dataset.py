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
    parser.add_argument("--seeds", type=Path, default=None)
    parser.add_argument(
        "--seeds-dir",
        type=Path,
        default=None,
        help="Directory of seed JSONL files loaded in sorted filename order.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-card", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--eval-tasks", type=Path, default=DEFAULT_EVAL_TASKS)
    parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    return parser


def _resolve_seed_paths(args: argparse.Namespace) -> list[Path] | None:
    paths: list[Path] = []
    if args.seeds is not None:
        paths.append(args.seeds.expanduser())
    if args.seeds_dir is not None:
        seeds_dir = args.seeds_dir.expanduser()
        if not seeds_dir.is_dir():
            raise FileNotFoundError(f"seeds directory not found: {seeds_dir}")
        paths.extend(sorted(seeds_dir.glob("*.jsonl")))
    if not paths:
        return None
    return paths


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
    eval_tasks = args.eval_tasks.expanduser()

    try:
        seed_paths = _resolve_seed_paths(args)
        if seed_paths is None:
            print("ERROR: provide --seeds and/or --seeds-dir", file=sys.stderr)
            return 2
        seeds_arg: Path | list[Path] = (
            seed_paths[0]
            if len(seed_paths) == 1 and args.seeds_dir is None
            else seed_paths
        )
        result = run_pipeline(seeds_arg, eval_tasks, args.shuffle_seed)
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
