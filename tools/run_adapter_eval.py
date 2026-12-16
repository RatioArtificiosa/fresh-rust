#!/usr/bin/env python3
"""Run sealed-set evaluation for the freshrust-v1 adapter on SMI.

Primary protocol matches the baselines: same task prompts, no system message,
temperature=0, max_tokens=8192, reasoning_effort=high, top_p=1, same code
extraction, guarded scoring, and env-scrubbed sandboxes. Results are appended
per task so an interrupted run resumes without re-calling completed tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.preload_baseline import extract_code, load_tasks
from eval.scoring import (
    load_verify_module,
    score_core,
    score_verify,
)
from eval.stats import mcnemar_test, wilson_interval

ADAPTER_MODEL = "accounts/ratioartifici-zjutcw/models/freshrust-v1"
API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
TEMPERATURE = 0
TOP_P = 1
MAX_TOKENS = 8192
REASONING_EFFORT = "high"
INPUT_PRICE_PER_M = 0.15
OUTPUT_PRICE_PER_M = 0.50
DEFAULT_OUTPUT_DIR = REPO_ROOT / "eval" / "results" / "adapter-v1"
DEFAULT_RESCORE_DIR = REPO_ROOT / "eval" / "results" / "rescore"
SET_CONFIGS = (
    {
        "name": "core",
        "tasks": REPO_ROOT / "eval" / "sealed" / "tasks.jsonl",
        "verify": None,
        "baseline_rescore": DEFAULT_RESCORE_DIR / "core" / "results.jsonl",
        "baseline_passed": 131,
    },
    {
        "name": "hard",
        "tasks": REPO_ROOT / "eval" / "sealed-hard" / "tasks.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-hard" / "_build" / "verify_hard.py",
        "baseline_rescore": DEFAULT_RESCORE_DIR / "hard" / "results.jsonl",
        "baseline_passed": 47,
    },
    {
        "name": "extreme",
        "tasks": REPO_ROOT / "eval" / "sealed-extreme" / "tasks.jsonl",
        "verify": REPO_ROOT
        / "eval"
        / "sealed-extreme"
        / "_build"
        / "verify_extreme.py",
        "baseline_rescore": DEFAULT_RESCORE_DIR / "extreme" / "results.jsonl",
        "baseline_passed": 48,
    },
    {
        "name": "titan",
        "tasks": REPO_ROOT / "eval" / "sealed-titan" / "tasks.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-titan" / "_build" / "verify_titan.py",
        "baseline_rescore": DEFAULT_RESCORE_DIR / "titan" / "results.jsonl",
        "baseline_passed": 74,
    },
    {
        "name": "abyss",
        "tasks": REPO_ROOT / "eval" / "sealed-abyss" / "tasks.jsonl",
        "verify": REPO_ROOT / "eval" / "sealed-abyss" / "_build" / "verify_abyss.py",
        "baseline_rescore": DEFAULT_RESCORE_DIR / "abyss" / "results.jsonl",
        "baseline_passed": 73,
    },
    {
        "name": "oblivion",
        "tasks": REPO_ROOT / "eval" / "sealed-oblivion" / "tasks.jsonl",
        "verify": REPO_ROOT
        / "eval"
        / "sealed-oblivion"
        / "_build"
        / "verify_oblivion.py",
        "baseline_rescore": DEFAULT_RESCORE_DIR / "oblivion" / "results.jsonl",
        "baseline_passed": 20,
    },
)


class FatalAPIError(RuntimeError):
    """Non-retryable API failure; stop and report the exact error."""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_result(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def usage_tokens(record: dict[str, Any]) -> dict[str, int]:
    usage = record.get("raw_response", {}).get("usage", {})
    prompt_details = usage.get("prompt_tokens_details", {})
    return {
        "input": int(usage.get("prompt_tokens", 0)),
        "cached_input": int(prompt_details.get("cached_tokens", 0)),
        "output": int(usage.get("completion_tokens", 0)),
        "total": int(usage.get("total_tokens", 0)),
    }


def call_adapter(
    api_key: str,
    prompt: str,
    timeout_seconds: float,
    *,
    model: str = ADAPTER_MODEL,
    max_retries: int = 4,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "reasoning_effort": REASONING_EFFORT,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    attempt = 0
    while True:
        attempt += 1
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                status = response.status
                raw = response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (400, 401, 403, 404, 422):
                raise FatalAPIError(f"HTTP {exc.code}: {body}") from exc
            if exc.code == 429 or exc.code >= 500:
                if attempt <= max_retries:
                    time.sleep(min(60.0, 5.0 * (2 ** (attempt - 1))))
                    continue
            raise FatalAPIError(f"HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt <= max_retries:
                time.sleep(min(60.0, 5.0 * (2 ** (attempt - 1))))
                continue
            raise FatalAPIError(f"connection failed: {exc}") from exc
        latency_ms = round((time.monotonic() - started) * 1000, 3)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FatalAPIError(f"invalid JSON response: {exc}") from exc
        if (
            isinstance(parsed, dict)
            and parsed.get("error")
            and not parsed.get("choices")
        ):
            raise FatalAPIError(
                f"API error response: {json.dumps(parsed, ensure_ascii=False)}"
            )
        choices = parsed.get("choices", [])
        finish_reason = choices[0].get("finish_reason") if choices else None
        content = choices[0].get("message", {}).get("content") if choices else None
        return {
            "status": status,
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
            "content": content,
            "raw_response": parsed,
        }


def rate_with_ci(passed: int, total: int) -> dict[str, Any]:
    interval = wilson_interval(passed, total)
    return {
        "passed": passed,
        "total": total,
        "rate": interval.rate,
        "wilson_95": {"low": interval.low, "high": interval.high},
    }


def compute_summary(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    wall_time_seconds: float,
    model: str = ADAPTER_MODEL,
    v1_results_dir: Path | None = None,
) -> dict[str, Any]:
    name = config["name"]
    tasks = load_tasks(config["tasks"])
    tasks_by_id = {task["id"]: task for task in tasks}
    records_by_id = {record["task_id"]: record for record in records}
    ordered_ids = [task["id"] for task in tasks if task["id"] in records_by_id]

    adapter_passed = sum(
        1 for task_id in ordered_ids if records_by_id[task_id]["score"]["passed"]
    )
    compile_pass = sum(
        1
        for task_id in ordered_ids
        if records_by_id[task_id]["score"].get("compile_pass")
    )
    lint_clean = sum(
        1
        for task_id in ordered_ids
        if records_by_id[task_id]["score"].get("lint_clean")
    )
    guard_violations: Counter[str] = Counter()
    tokens = {"input": 0, "cached_input": 0, "output": 0, "total": 0}
    latency_sum_ms = 0.0
    for task_id in ordered_ids:
        record = records_by_id[task_id]
        score = record["score"]
        for violation in score.get("guards", {}).get("violations", []):
            guard_violations[violation] += 1
        record_usage = usage_tokens(record)
        for key in tokens:
            tokens[key] += record_usage[key]
        latency_sum_ms += float(record.get("latency_ms", 0.0))

    baseline_records = load_jsonl(config["baseline_rescore"])
    baseline_by_id = {record["task_id"]: record for record in baseline_records}
    baseline_passed = sum(
        1
        for task_id in ordered_ids
        if baseline_by_id.get(task_id, {}).get("new_passed")
    )
    base_outcomes = [
        bool(baseline_by_id.get(task_id, {}).get("new_passed"))
        for task_id in ordered_ids
    ]
    adapter_outcomes = [
        bool(records_by_id[task_id]["score"]["passed"]) for task_id in ordered_ids
    ]
    mcnemar = mcnemar_test(base_outcomes, adapter_outcomes)
    adapter_rate = rate_with_ci(adapter_passed, len(ordered_ids))
    baseline_rate = rate_with_ci(baseline_passed, len(ordered_ids))
    delta_points = round((adapter_rate["rate"] - baseline_rate["rate"]) * 100.0, 4)
    cost_usd = (
        tokens["input"] * INPUT_PRICE_PER_M / 1_000_000.0
        + tokens["output"] * OUTPUT_PRICE_PER_M / 1_000_000.0
    )
    summary: dict[str, Any] = {
        "set": name,
        "model": model,
        "tasks": len(tasks),
        "scored": len(ordered_ids),
        "adapter": adapter_rate,
        "guarded_baseline": baseline_rate,
        "delta_points": delta_points,
        "mcnemar": {
            "base_pass_adapter_fail": mcnemar.base_pass_adapter_fail,
            "base_fail_adapter_pass": mcnemar.base_fail_adapter_pass,
            "discordant": mcnemar.discordant,
            "method": mcnemar.method,
            "statistic": mcnemar.statistic,
            "p_value": mcnemar.p_value,
        },
        "compile_pass": rate_with_ci(compile_pass, len(ordered_ids)),
        "lint_clean": rate_with_ci(lint_clean, len(ordered_ids)),
        "guard_violation_counts": dict(sorted(guard_violations.items())),
        "tokens": tokens,
        "cost_usd": cost_usd,
        "cost_formula": "input * $0.15/M + output * $0.50/M",
        "wall_time_seconds": round(wall_time_seconds, 3),
        "sum_latency_ms": round(latency_sum_ms, 3),
        "settings": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": REASONING_EFFORT,
            "system_message": False,
        },
    }
    if v1_results_dir is not None:
        v1_path = v1_results_dir / name / "results.jsonl"
        v1_records = {record["task_id"]: record for record in load_jsonl(v1_path)}
        v1_passed = sum(
            1
            for task_id in ordered_ids
            if v1_records.get(task_id, {}).get("score", {}).get("passed")
        )
        v1_outcomes = [
            bool(v1_records.get(task_id, {}).get("score", {}).get("passed"))
            for task_id in ordered_ids
        ]
        mcnemar_v1 = mcnemar_test(v1_outcomes, adapter_outcomes)
        v1_rate = rate_with_ci(v1_passed, len(ordered_ids))
        summary["v1"] = v1_rate
        summary["delta_points_vs_v1"] = round(
            (adapter_rate["rate"] - v1_rate["rate"]) * 100.0, 4
        )
        summary["mcnemar_v1_vs_adapter"] = {
            "v1_pass_adapter_fail": mcnemar_v1.base_pass_adapter_fail,
            "v1_fail_adapter_pass": mcnemar_v1.base_fail_adapter_pass,
            "discordant": mcnemar_v1.discordant,
            "method": mcnemar_v1.method,
            "statistic": mcnemar_v1.statistic,
            "p_value": mcnemar_v1.p_value,
        }
    return summary


def run_set(
    config: dict[str, Any],
    output_dir: Path,
    api_key: str,
    timeout_seconds: float,
    *,
    model: str = ADAPTER_MODEL,
    v1_results_dir: Path | None = None,
) -> tuple[dict[str, Any], int]:
    name = config["name"]
    set_dir = output_dir / name
    results_path = set_dir / "results.jsonl"
    summary_path = set_dir / "summary.json"
    tasks = load_tasks(config["tasks"])
    existing = load_jsonl(results_path)
    existing_ids = {record["task_id"] for record in existing}
    records = list(existing)
    tasks_by_id = {task["id"]: task for task in tasks}
    verify_module = (
        load_verify_module(config["verify"], f"freshrust_adapter_{name}")
        if config["verify"] is not None
        else None
    )

    set_started = time.monotonic()
    print(
        f"[{name}] starting: tasks={len(tasks)} already_saved={len(existing_ids)}",
        flush=True,
    )
    for number, task in enumerate(tasks, start=1):
        task_id = task["id"]
        if task_id in existing_ids:
            continue
        print(f"[{name}] {number}/{len(tasks)} {task_id}: calling", flush=True)
        response = call_adapter(
            api_key, task["prompt"], timeout_seconds, model=model
        )
        code, extraction_mode = extract_code(response["content"] or "")
        if verify_module is None:
            score = score_core(task, code)
        else:
            score = score_verify(task, code, verify_module)
        saved_score = {key: value for key, value in score.items() if key != "output"}
        record = {
            "task_id": task_id,
            "model": model,
            "settings": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "max_tokens": MAX_TOKENS,
                "reasoning_effort": REASONING_EFFORT,
                "system_message": False,
            },
            "timestamp": utc_timestamp(),
            "usage": usage_tokens(response),
            "latency_ms": response["latency_ms"],
            "finish_reason": response["finish_reason"],
            "raw_response": response["raw_response"],
            "content": response["content"],
            "code": code,
            "extraction_mode": extraction_mode,
            "score": saved_score,
        }
        append_result(results_path, record)
        records.append(record)
        existing_ids.add(task_id)
        print(
            f"[{name}] {number}/{len(tasks)} {task_id}: "
            f"{'PASS' if saved_score['passed'] else 'FAIL'} "
            f"({response['latency_ms']:.0f} ms, {record['usage']['output']} output tokens)",
            flush=True,
        )

    wall_time = time.monotonic() - set_started
    summary = compute_summary(
        config,
        records,
        wall_time_seconds=wall_time,
        model=model,
        v1_results_dir=v1_results_dir,
    )
    set_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[{name}] summary: {json.dumps(summary, sort_keys=True)}", flush=True)
    return summary, len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate freshrust-v1 on sealed sets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sets",
        nargs="*",
        default=None,
        help="Optional subset of set names (default: all six in protocol order).",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--model", default=ADAPTER_MODEL)
    parser.add_argument("--v1-results-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print(
            "ERROR: FIREWORKS_API_KEY is not set; refusing to call the model.",
            file=sys.stderr,
        )
        return 2

    selected = [
        config
        for config in SET_CONFIGS
        if args.sets is None or config["name"] in args.sets
    ]
    summaries: list[dict[str, Any]] = []
    for config in selected:
        try:
            summary, _count = run_set(
                config,
                args.output_dir,
                api_key,
                args.timeout,
                model=args.model,
                v1_results_dir=args.v1_results_dir,
            )
        except FatalAPIError as exc:
            print(f"FATAL_API_ERROR set={config['name']} {exc}", flush=True)
            return 3
        summaries.append(summary)
        if config["name"] == "core":
            if summary["adapter"]["passed"] < config["baseline_passed"]:
                print(
                    "CORE_REGRESSION_STOP "
                    f"adapter={summary['adapter']['passed']}/{summary['adapter']['total']} "
                    f"guarded_baseline={config['baseline_passed']}/{summary['adapter']['total']}",
                    flush=True,
                )
                return 4
    print(
        json.dumps(
            {"sets": {summary["set"]: summary for summary in summaries}},
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
