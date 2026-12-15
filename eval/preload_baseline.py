from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = REPO_ROOT / "eval" / "sealed" / "tasks.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "eval" / "results" / "baseline" / "results.jsonl"
DEFAULT_SUMMARY = REPO_ROOT / "eval" / "results" / "baseline" / "summary.json"
MODEL_ID = "accounts/fireworks/models/glm-5p3-flash"
API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
MAX_TOKENS = 8192
REASONING_EFFORT = "high"
TEMPERATURE = 0
SANDBOX_TIMEOUT_SECONDS = 30
# Fireworks Standard serverless pricing, USD per 1M tokens, fetched from
# https://docs.fireworks.ai/serverless/pricing on 2026-12-15.
PRICE_PER_M = {"input": 0.15, "cached_input": 0.03, "output": 0.50}
CARGO_TOML = """[package]
name = "candidate"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]

[lints.rust]
unsafe_code = "forbid"
missing_docs = "allow"
"""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_tasks(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def saved_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if "task_id" in record:
                ids.add(record["task_id"])
    return ids


def append_result(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def call_model(
    api_key: str,
    prompt: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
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
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"connection failed: {exc.reason}") from exc

    latency_ms = round((time.monotonic() - started) * 1000, 3)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON response: {exc}") from exc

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


def extract_code(output: str) -> tuple[str, str]:
    fence_pattern = re.compile(r"```([^\n]*)\n(.*?)\n?```", re.DOTALL)
    blocks = list(fence_pattern.finditer(output))
    rust_blocks = [
        block for block in blocks if block.group(1).strip().lower() == "rust"
    ]
    if rust_blocks:
        return rust_blocks[0].group(2), "rust_fence"
    if blocks:
        return blocks[0].group(2), "first_fence"
    return output, "whole_output"


def score_code(task: dict[str, Any], code: str) -> dict[str, Any]:
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-baseline-"))
    try:
        (sandbox / "Cargo.toml").write_text(CARGO_TOML, encoding="utf-8", newline="\n")
        (sandbox / "src").mkdir()
        (sandbox / "tests").mkdir()
        (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
        hidden_tests = (
            "#![forbid(unsafe_code)]\n\nuse candidate::*;\n\n" + task["hidden_tests"]
        )
        (sandbox / "tests" / "hidden.rs").write_text(
            hidden_tests, encoding="utf-8", newline="\n"
        )
        env = os.environ.copy()
        env["CARGO_NET_OFFLINE"] = "true"
        completed = subprocess.run(
            ["cargo", "test", "--offline", "--quiet"],
            cwd=sandbox,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=SANDBOX_TIMEOUT_SECONDS,
            check=False,
        )
        return {
            "passed": completed.returncode == 0,
            "returncode": completed.returncode,
            "timeout": False,
            "stdout": completed.stdout[-8000:],
            "stderr": completed.stderr[-8000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "passed": False,
            "returncode": None,
            "timeout": True,
            "stdout": (exc.stdout or b"").decode("utf-8", errors="replace")[-8000:],
            "stderr": (exc.stderr or b"").decode("utf-8", errors="replace")[-8000:],
        }
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def usage_tokens(record: dict[str, Any]) -> dict[str, int]:
    usage = record.get("raw_response", {}).get("usage", {})
    prompt_details = usage.get("prompt_tokens_details", {})
    return {
        "input": int(usage.get("prompt_tokens", 0)),
        "cached_input": int(prompt_details.get("cached_tokens", 0)),
        "output": int(usage.get("completion_tokens", 0)),
        "total": int(usage.get("total_tokens", 0)),
    }


def calculate_cost(records: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {"input": 0, "cached_input": 0, "output": 0, "total": 0}
    for record in records:
        tokens = usage_tokens(record)
        for key in totals:
            totals[key] += tokens[key]
    noncached_input = totals["input"] - totals["cached_input"]
    input_cost = noncached_input * PRICE_PER_M["input"] / 1_000_000
    cached_cost = totals["cached_input"] * PRICE_PER_M["cached_input"] / 1_000_000
    output_cost = totals["output"] * PRICE_PER_M["output"] / 1_000_000
    return {
        "input_usd": input_cost,
        "cached_input_usd": cached_cost,
        "output_usd": output_cost,
        "total_usd": input_cost + cached_cost + output_cost,
        "tokens": totals,
    }


def summarize(
    records: list[dict[str, Any]], tasks: list[dict[str, Any]]
) -> dict[str, Any]:
    scored = [record for record in records if "score" in record]
    passed = sum(record["score"]["passed"] for record in scored)
    by_tier: dict[str, dict[str, int]] = {}
    for record in scored:
        task = next(item for item in tasks if item["id"] == record["task_id"])
        tier = str(task["tier"])
        tier_stats = by_tier.setdefault(tier, {"tasks": 0, "passed": 0})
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
        prog="baseline.py",
        description="Run the base model over the sealed FreshRust evaluation set.",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print(
            "ERROR: FIREWORKS_API_KEY is not set; refusing to call the model.",
            file=sys.stderr,
        )
        return 2

    tasks = load_tasks(args.tasks)
    already_saved = saved_ids(args.output)
    records: list[dict[str, Any]] = []
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]

    print(f"model={MODEL_ID}")
    print(f"settings={json.dumps(summarize([], tasks)['settings'], sort_keys=True)}")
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
        score = score_code(task, code)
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

    summary = summarize(records, tasks)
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
