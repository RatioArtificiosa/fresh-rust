#!/usr/bin/env python3
"""Run the base model over the Eval-Oblivion sealed set with Eval-Core settings."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.preload_baseline import (
    MAX_TOKENS,
    MODEL_ID,
    REASONING_EFFORT,
    TEMPERATURE,
    append_result,
    calculate_cost,
    call_model,
    extract_code,
    load_tasks,
    saved_ids,
    usage_tokens,
    utc_timestamp,
)

DEFAULT_TASKS = REPO_ROOT / "eval" / "sealed-oblivion" / "tasks.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "eval" / "results" / "baseline-oblivion" / "results.jsonl"
DEFAULT_SUMMARY = REPO_ROOT / "eval" / "results" / "baseline-oblivion" / "summary.json"
VERIFY_PATH = REPO_ROOT / "eval" / "sealed-oblivion" / "_build" / "verify_oblivion.py"


def _load_verify_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "freshrust_verify_oblivion", VERIFY_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {VERIFY_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_oblivion(
    task: dict[str, Any], code: str, verify_module: Any
) -> dict[str, Any]:
    result = verify_module.run_task(task, {"src/lib.rs": code})
    return {
        "passed": bool(result["ok"]),
        "stage": result["stage"],
        "tests_passed": result.get("passed", 0),
        "tests_failed": result.get("failed", 0),
        "timed_out": bool(result.get("timed_out", False)),
        "output": result.get("output", "")[-8000:],
    }


def summarize_oblivion(
    records: list[dict[str, Any]], tasks: list[dict[str, Any]]
) -> dict[str, Any]:
    scored = [record for record in records if "score" in record]
    passed = sum(record["score"]["passed"] for record in scored)
    by_tier: dict[str, dict[str, Any]] = {}
    for record in scored:
        task = next(item for item in tasks if item["id"] == record["task_id"])
        tier = str(task["tier"])
        tier_stats = by_tier.setdefault(
            tier, {"tier_name": task["tier_name"], "tasks": 0, "passed": 0}
        )
        tier_stats["tasks"] += 1
        tier_stats["passed"] += int(record["score"]["passed"])
    return {
        "model": MODEL_ID,
        "settings": {
            "temperature": TEMPERATURE,
            "top_p": 1,
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": REASONING_EFFORT,
        },
        "total_tasks": len(tasks),
        "scored": len(scored),
        "passed": passed,
        "failed": len(scored) - passed,
        "by_tier": dict(sorted(by_tier.items())),
        "cost": calculate_cost(records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="baseline_oblivion.py",
        description="Run the base model over the Eval-Oblivion sealed set.",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print("ERROR: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    verify_module = _load_verify_module()
    tasks = load_tasks(args.tasks)
    already_saved = saved_ids(args.output)
    records: list[dict[str, Any]] = []
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]

    print(f"model={MODEL_ID}")
    print(
        f"settings={json.dumps(summarize_oblivion([], tasks)['settings'], sort_keys=True)}"
    )
    print(f"tasks={len(tasks)} already_saved={len(already_saved)}")

    for number, task in enumerate(tasks, start=1):
        task_id = task["id"]
        if task_id in already_saved:
            continue
        print(f"[{number:3}/{len(tasks)}] {task_id}: calling", flush=True)
        try:
            response = call_model(api_key, task["prompt"], args.timeout)
        except (RuntimeError, TimeoutError) as exc:
            print(
                f"[{number:3}/{len(tasks)}] {task_id}: API ERROR: {exc}",
                file=sys.stderr,
            )
            continue

        code, extraction_mode = extract_code(response["content"] or "")
        score = score_oblivion(task, code, verify_module)
        record = {
            "task_id": task_id,
            "model": MODEL_ID,
            "settings": {
                "temperature": TEMPERATURE,
                "top_p": 1,
                "max_tokens": MAX_TOKENS,
                "reasoning_effort": REASONING_EFFORT,
            },
            "timestamp": utc_timestamp(),
            "usage": usage_tokens(response),
            "latency_ms": response["latency_ms"],
            "finish_reason": response["finish_reason"],
            "raw_response": response["raw_response"],
            "content": response["content"],
            "code": code,
            "extraction_mode": extraction_mode,
            "score": score,
        }
        append_result(args.output, record)
        records.append(record)
        already_saved.add(task_id)
        print(
            f"[{number:3}/{len(tasks)}] {task_id}: "
            f"{'PASS' if score['passed'] else 'FAIL'} "
            f"({response['latency_ms']:.0f} ms, {usage_tokens(response)['output']} output tokens)",
            flush=True,
        )

    summary = summarize_oblivion(records, tasks)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
