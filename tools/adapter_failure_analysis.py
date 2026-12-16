#!/usr/bin/env python3
"""Aggregate failure analysis for adapter-v1 sealed evaluation.

Reads saved adapter results and guarded baseline rescore outcomes. Outputs
counts, token means, and category-level summaries only; never prints sealed
task text.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SET_CONFIGS = (
    {
        "name": "core",
        "tasks": REPO_ROOT / "eval" / "sealed" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "core"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "core"
        / "results.jsonl",
        "baseline": REPO_ROOT / "eval" / "results" / "baseline" / "results.jsonl",
    },
    {
        "name": "hard",
        "tasks": REPO_ROOT / "eval" / "sealed-hard" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "hard"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "hard"
        / "results.jsonl",
        "baseline": REPO_ROOT / "eval" / "results" / "baseline-hard" / "results.jsonl",
    },
    {
        "name": "extreme",
        "tasks": REPO_ROOT / "eval" / "sealed-extreme" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "extreme"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "extreme"
        / "results.jsonl",
        "baseline": REPO_ROOT
        / "eval"
        / "results"
        / "baseline-extreme"
        / "results.jsonl",
    },
    {
        "name": "titan",
        "tasks": REPO_ROOT / "eval" / "sealed-titan" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "titan"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "titan"
        / "results.jsonl",
        "baseline": REPO_ROOT / "eval" / "results" / "baseline-titan" / "results.jsonl",
    },
    {
        "name": "abyss",
        "tasks": REPO_ROOT / "eval" / "sealed-abyss" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "abyss"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "abyss"
        / "results.jsonl",
        "baseline": REPO_ROOT / "eval" / "results" / "baseline-abyss" / "results.jsonl",
    },
    {
        "name": "oblivion",
        "tasks": REPO_ROOT / "eval" / "sealed-oblivion" / "tasks.jsonl",
        "adapter": REPO_ROOT
        / "eval"
        / "results"
        / "adapter-v1"
        / "oblivion"
        / "results.jsonl",
        "rescore": REPO_ROOT
        / "eval"
        / "results"
        / "rescore"
        / "oblivion"
        / "results.jsonl",
        "baseline": REPO_ROOT
        / "eval"
        / "results"
        / "baseline-oblivion"
        / "results.jsonl",
    },
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def output_tokens(record: dict[str, Any]) -> int:
    usage = record.get("usage")
    if isinstance(usage, dict) and "output" in usage:
        return int(usage.get("output", 0))
    raw = record.get("raw_response", {})
    usage = raw.get("usage", {}) if isinstance(raw, dict) else {}
    return int(usage.get("completion_tokens", 0))


def mean_or_none(values: list[int]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def failure_mode(score: dict[str, Any]) -> str:
    if score.get("guards", {}).get("violations"):
        return "guard_violation"
    if not score.get("compile_pass"):
        return "compile_failed"
    if int(score.get("tests_failed", 0)) > 0:
        return "compile_but_tests_failed"
    if int(score.get("tests_passed", 0)) < 1:
        return "compile_no_tests_passed"
    if score.get("timed_out"):
        return "timeout"
    return "other"


def analyze_set(config: dict[str, Any]) -> dict[str, Any]:
    tasks = load_jsonl(config["tasks"])
    adapter_records = {r["task_id"]: r for r in load_jsonl(config["adapter"])}
    rescore_records = {r["task_id"]: r for r in load_jsonl(config["rescore"])}
    baseline_records = {r["task_id"]: r for r in load_jsonl(config["baseline"])}
    use_tier_name = config["name"] != "core"

    def category_label(task: dict[str, Any]) -> str:
        if use_tier_name and task.get("tier_name"):
            return str(task["tier_name"])
        return str(task.get("category", "unknown"))

    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        categories[category_label(task)].append(task)

    def summarize_tasks(subset: list[dict[str, Any]]) -> dict[str, Any]:
        adapter_passed = 0
        baseline_passed = 0
        base_pass_adapter_fail = 0
        base_fail_adapter_pass = 0
        compile_but_test_fail = 0
        baseline_compile_but_test_fail = 0
        adapter_guard_violations: Counter[str] = Counter()
        baseline_guard_violations: Counter[str] = Counter()
        adapter_pass_tokens: list[int] = []
        adapter_fail_tokens: list[int] = []
        baseline_pass_tokens: list[int] = []
        baseline_fail_tokens: list[int] = []
        failure_modes: Counter[str] = Counter()
        for task in subset:
            task_id = task["id"]
            adapter = adapter_records[task_id]
            rescore = rescore_records[task_id]
            adapter_ok = bool(adapter["score"]["passed"])
            baseline_ok = bool(rescore.get("new_passed"))
            adapter_passed += int(adapter_ok)
            baseline_passed += int(baseline_ok)
            if baseline_ok and not adapter_ok:
                base_pass_adapter_fail += 1
            if not baseline_ok and adapter_ok:
                base_fail_adapter_pass += 1
            if adapter["score"].get("compile_pass") and not adapter_ok:
                compile_but_test_fail += 1
            if rescore.get("compile_pass") and not baseline_ok:
                baseline_compile_but_test_fail += 1
            for violation in adapter["score"].get("guards", {}).get("violations", []):
                adapter_guard_violations[violation] += 1
            for violation in rescore.get("guards", {}).get("violations", []):
                baseline_guard_violations[violation] += 1
            tokens = output_tokens(adapter)
            if adapter_ok:
                adapter_pass_tokens.append(tokens)
            else:
                adapter_fail_tokens.append(tokens)
                failure_modes[failure_mode(adapter["score"])] += 1
            baseline_tokens = output_tokens(baseline_records.get(task_id, {}))
            if baseline_ok:
                baseline_pass_tokens.append(baseline_tokens)
            else:
                baseline_fail_tokens.append(baseline_tokens)
        return {
            "total": len(subset),
            "adapter_passed": adapter_passed,
            "baseline_passed": baseline_passed,
            "discordant": {
                "base_pass_adapter_fail": base_pass_adapter_fail,
                "base_fail_adapter_pass": base_fail_adapter_pass,
                "total": base_pass_adapter_fail + base_fail_adapter_pass,
            },
            "compile_but_test_fail": compile_but_test_fail,
            "baseline_compile_but_test_fail": baseline_compile_but_test_fail,
            "adapter_guard_violations": dict(sorted(adapter_guard_violations.items())),
            "baseline_guard_violations": dict(
                sorted(baseline_guard_violations.items())
            ),
            "mean_output_tokens": {
                "adapter_pass": mean_or_none(adapter_pass_tokens),
                "adapter_fail": mean_or_none(adapter_fail_tokens),
                "baseline_pass": mean_or_none(baseline_pass_tokens),
                "baseline_fail": mean_or_none(baseline_fail_tokens),
            },
            "failure_modes": dict(sorted(failure_modes.items())),
        }

    category_reports = {
        label: summarize_tasks(subset) for label, subset in sorted(categories.items())
    }
    set_report = summarize_tasks(tasks)
    top_failure_categories = sorted(
        (
            {
                "category": label,
                "adapter_failures": report["total"] - report["adapter_passed"],
                "compile_but_test_fail": report["compile_but_test_fail"],
                "failure_modes": report["failure_modes"],
            }
            for label, report in category_reports.items()
            if report["total"] - report["adapter_passed"] > 0
        ),
        key=lambda item: (-item["adapter_failures"], item["category"]),
    )
    return {
        "set": config["name"],
        "overall": set_report,
        "categories": category_reports,
        "top_failure_categories": top_failure_categories,
    }


def main() -> int:
    report = {
        "sets": {config["name"]: analyze_set(config) for config in SET_CONFIGS},
    }
    output = REPO_ROOT / "eval" / "results" / "adapter-v1" / "failure_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
