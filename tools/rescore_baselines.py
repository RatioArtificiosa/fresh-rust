#!/usr/bin/env python3
"""Offline rescore of all six baseline prediction sets with symmetric guards.

No API calls are made. Baseline prediction code is re-scored with the same
guard and secondary metrics used for adapter predictions. Sealed task text is
never printed or written into the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.scoring import (
    load_verify_module,
    score_core,
    score_verify,
)
from eval.stats import wilson_interval

DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "results" / "rescore"
SET_CONFIGS = (
    {
        "name": "core",
        "tasks": REPO_ROOT / "eval" / "sealed" / "tasks.jsonl",
        "results": REPO_ROOT / "eval" / "results" / "baseline" / "results.jsonl",
        "verify": None,
    },
    {
        "name": "hard",
        "tasks": REPO_ROOT / "eval" / "sealed-hard" / "tasks.jsonl",
        "results": REPO_ROOT / "eval" / "results" / "baseline-hard" / "results.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-hard" / "_build" / "verify_hard.py",
    },
    {
        "name": "extreme",
        "tasks": REPO_ROOT / "eval" / "sealed-extreme" / "tasks.jsonl",
        "results": REPO_ROOT
        / "eval"
        / "results"
        / "baseline-extreme"
        / "results.jsonl",
        "verify": REPO_ROOT
        / "eval"
        / "sealed-extreme"
        / "_build"
        / "verify_extreme.py",
    },
    {
        "name": "titan",
        "tasks": REPO_ROOT / "eval" / "sealed-titan" / "tasks.jsonl",
        "results": REPO_ROOT / "eval" / "results" / "baseline-titan" / "results.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-titan" / "_build" / "verify_titan.py",
    },
    {
        "name": "abyss",
        "tasks": REPO_ROOT / "eval" / "sealed-abyss" / "tasks.jsonl",
        "results": REPO_ROOT / "eval" / "results" / "baseline-abyss" / "results.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-abyss" / "_build" / "verify_abyss.py",
    },
    {
        "name": "oblivion",
        "tasks": REPO_ROOT / "eval" / "sealed-oblivion" / "tasks.jsonl",
        "results": REPO_ROOT
        / "eval"
        / "results"
        / "baseline-oblivion"
        / "results.jsonl",
        "verify": REPO_ROOT
        / "eval"
        / "sealed-oblivion"
        / "_build"
        / "verify_oblivion.py",
    },
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def rate_block(passed: int, total: int) -> dict[str, Any]:
    interval = wilson_interval(passed, total)
    return {
        "passed": passed,
        "total": total,
        "rate": interval.rate,
        "wilson_95": {"low": interval.low, "high": interval.high},
    }


def rescore_set(
    config: dict[str, Any],
    output_dir: Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    name = config["name"]
    tasks = load_jsonl(config["tasks"])
    records = load_jsonl(config["results"])
    if limit is not None:
        records = records[:limit]
    tasks_by_id = {task["id"]: task for task in tasks}
    verify_module = (
        load_verify_module(config["verify"], f"freshrust_rescore_{name}")
        if config["verify"] is not None
        else None
    )

    rescored_records: list[dict[str, Any]] = []
    guard_flips: list[dict[str, Any]] = []
    non_guard_flips: list[dict[str, Any]] = []
    old_pass_new_fail = 0
    old_fail_new_pass = 0
    old_passed = 0
    new_passed = 0
    compile_pass = 0
    lint_clean = 0
    violation_counts: Counter[str] = Counter()

    for index, record in enumerate(records, start=1):
        task_id = record["task_id"]
        task = tasks_by_id[task_id]
        code = record.get("code", "")
        old_score = record.get("score", {})
        old_ok = bool(old_score.get("passed"))
        if verify_module is None:
            new_score = score_core(task, code)
        else:
            new_score = score_verify(task, code, verify_module)
        new_ok = bool(new_score["passed"])
        violations = list(new_score.get("guards", {}).get("violations", []))
        for violation in violations:
            violation_counts[violation] += 1
        old_passed += int(old_ok)
        new_passed += int(new_ok)
        compile_pass += int(bool(new_score.get("compile_pass")))
        lint_clean += int(bool(new_score.get("lint_clean")))
        if old_ok and not new_ok:
            old_pass_new_fail += 1
            entry = {
                "task_id": task_id,
                "guard_violations": violations,
                "tests_passed": new_score.get("tests_passed", 0),
                "tests_failed": new_score.get("tests_failed", 0),
                "timed_out": bool(new_score.get("timed_out", False)),
            }
            if violations:
                guard_flips.append(entry)
            else:
                non_guard_flips.append(entry)
        elif not old_ok and new_ok:
            old_fail_new_pass += 1

        rescored_records.append(
            {
                "task_id": task_id,
                "old_passed": old_ok,
                "new_passed": new_ok,
                "guards": new_score.get("guards", {}),
                "compile_pass": bool(new_score.get("compile_pass")),
                "lint_clean": bool(new_score.get("lint_clean")),
                "stage": new_score.get("stage", ""),
                "tests_passed": int(new_score.get("tests_passed", 0)),
                "tests_failed": int(new_score.get("tests_failed", 0)),
                "timed_out": bool(new_score.get("timed_out", False)),
            }
        )
        print(
            f"[{name}] {index}/{len(records)} {task_id}: "
            f"old={'PASS' if old_ok else 'FAIL'} "
            f"new={'PASS' if new_ok else 'FAIL'} "
            f"compile={new_score.get('compile_pass')} "
            f"lint={new_score.get('lint_clean')}",
            flush=True,
        )

    total = len(records)
    summary = {
        "set": name,
        "tasks": len(tasks),
        "scored": total,
        "old_passed": old_passed,
        "new_passed": new_passed,
        "old_pass_new_fail": old_pass_new_fail,
        "old_fail_new_pass": old_fail_new_pass,
        "guard_flips": guard_flips,
        "non_guard_flips": non_guard_flips,
        "guard_violation_counts": dict(sorted(violation_counts.items())),
        "rates": {
            "old_passed": rate_block(old_passed, total),
            "primary_pass": rate_block(new_passed, total),
            "compile_pass": rate_block(compile_pass, total),
            "lint_clean": rate_block(lint_clean, total),
        },
    }
    set_dir = output_dir / name
    set_dir.mkdir(parents=True, exist_ok=True)
    (set_dir / "results.jsonl").write_text(
        "".join(
            json.dumps(record, sort_keys=True) + "\n" for record in rescored_records
        ),
        encoding="utf-8",
        newline="\n",
    )
    (set_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline baseline rescore with guards")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sets",
        nargs="*",
        default=None,
        help="Optional subset of set names (default: all six).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    selected = [
        config
        for config in SET_CONFIGS
        if args.sets is None or config["name"] in args.sets
    ]
    summaries = []
    for config in selected:
        summaries.append(rescore_set(config, args.output_dir, limit=args.limit))
    combined = {
        "sets": {summary["set"]: summary for summary in summaries},
        "total_scored": sum(summary["scored"] for summary in summaries),
        "total_new_passed": sum(summary["new_passed"] for summary in summaries),
        "guard_flip_count": sum(len(summary["guard_flips"]) for summary in summaries),
        "non_guard_flip_count": sum(
            len(summary["non_guard_flips"]) for summary in summaries
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(combined, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
