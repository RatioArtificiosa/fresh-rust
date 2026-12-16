#!/usr/bin/env python3
"""Paired base-vs-adapter statistics for one sealed evaluation set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.stats import mcnemar_test, wilson_interval


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def passed_value(record: dict[str, Any]) -> bool:
    if "new_passed" in record:
        return bool(record["new_passed"])
    if "passed" in record:
        return bool(record["passed"])
    return bool(record.get("score", {}).get("passed"))


def compare_records(
    base_records: list[dict[str, Any]],
    adapter_records: list[dict[str, Any]],
) -> dict[str, Any]:
    base_by_id = {record["task_id"]: passed_value(record) for record in base_records}
    adapter_by_id = {
        record["task_id"]: passed_value(record) for record in adapter_records
    }
    missing_in_adapter = sorted(set(base_by_id) - set(adapter_by_id))
    missing_in_base = sorted(set(adapter_by_id) - set(base_by_id))
    task_ids = sorted(set(base_by_id) & set(adapter_by_id))
    base_outcomes = [base_by_id[task_id] for task_id in task_ids]
    adapter_outcomes = [adapter_by_id[task_id] for task_id in task_ids]
    base_interval = wilson_interval(sum(base_outcomes), len(task_ids))
    adapter_interval = wilson_interval(sum(adapter_outcomes), len(task_ids))
    mcnemar = mcnemar_test(base_outcomes, adapter_outcomes)
    return {
        "paired_tasks": len(task_ids),
        "missing_in_adapter": missing_in_adapter,
        "missing_in_base": missing_in_base,
        "base": {
            "passed": sum(base_outcomes),
            "total": len(task_ids),
            "rate": base_interval.rate,
            "wilson_95": {"low": base_interval.low, "high": base_interval.high},
        },
        "adapter": {
            "passed": sum(adapter_outcomes),
            "total": len(task_ids),
            "rate": adapter_interval.rate,
            "wilson_95": {"low": adapter_interval.low, "high": adapter_interval.high},
        },
        "mcnemar": {
            "base_pass_adapter_fail": mcnemar.base_pass_adapter_fail,
            "base_fail_adapter_pass": mcnemar.base_fail_adapter_pass,
            "discordant": mcnemar.discordant,
            "method": mcnemar.method,
            "statistic": mcnemar.statistic,
            "p_value": mcnemar.p_value,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired base-vs-adapter stats")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--set-name", default="")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = compare_records(load_jsonl(args.base), load_jsonl(args.adapter))
    if args.set_name:
        report["set"] = args.set_name
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
