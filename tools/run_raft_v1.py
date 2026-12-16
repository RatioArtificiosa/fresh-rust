#!/usr/bin/env python3
"""RAFT round with freshrust-v1 on delivered seed additions.

Prompts are rendered pair user messages (mutation seeds contribute each
generated pair prompt separately). Each prompt is sampled up to four times
with temperature 0.8, top_p 0.95, max_tokens 8192, reasoning_effort high,
using the FreshRust system prompt plus user message. Completions are
verifier-filtered in env-scrubbed sandboxes (guards clean, curated deny-lint
compile, seed hidden tests >=1 passed and zero failed). At most one shortest
correct completion is kept per prompt and tagged source=raft-v1.

Prompts run with configurable parallelism (default 4 in flight). Work records
are appended under a lock with fsync, and final rows are emitted in the
deterministic input prompt order so interrupted runs resume safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.preload_baseline import extract_code

from tools.engine.assembler import SYSTEM_PROMPT, build_user_message
from tools.engine.guards import guard_violations
from tools.engine.pipeline import run_pipeline
from tools.engine.sandbox import compile_candidate, run_hidden_tests

RAFT_MODEL = "accounts/ratioartifici-zjutcw/models/freshrust-v1"
API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
DEFAULT_OUTPUT_DIR = REPO_ROOT / ".tmp" / "checkpoints" / "raft-v1"
DEFAULT_SAMPLES = 4
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 8192
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_WORKERS = 4
INPUT_PRICE_PER_M = 0.15
OUTPUT_PRICE_PER_M = 0.50


class FatalAPIError(RuntimeError):
    """Non-retryable API failure; stop and report the exact error."""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def usage_tokens(parsed: dict[str, Any]) -> dict[str, int]:
    usage = parsed.get("usage", {}) if isinstance(parsed, dict) else {}
    prompt_details = usage.get("prompt_tokens_details", {})
    return {
        "input": int(usage.get("prompt_tokens", 0)),
        "cached_input": int(prompt_details.get("cached_tokens", 0)),
        "output": int(usage.get("completion_tokens", 0)),
        "total": int(usage.get("total_tokens", 0)),
    }


def sample_completion(
    api_key: str,
    prompt: str,
    timeout_seconds: float,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    reasoning_effort: str,
    max_retries: int = 4,
) -> dict[str, Any]:
    payload = {
        "model": RAFT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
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
                raw = response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (400, 401, 403, 404, 422):
                raise FatalAPIError(f"HTTP {exc.code}: {body}") from exc
            if (exc.code == 429 or exc.code >= 500) and attempt <= max_retries:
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
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
            "content": content or "",
            "raw_response": parsed,
            "usage": usage_tokens(parsed),
        }


def validate_seed_additions(seed_paths: list[Path]) -> None:
    """Refuse additions that lack an explicit seed_id -> hidden-tests mapping."""
    for path in seed_paths:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"ERROR: {path}:{line_number}: invalid seed JSON: {exc}; stopping"
                ) from exc
            if not isinstance(record, dict):
                raise SystemExit(
                    f"ERROR: {path}:{line_number}: seed record is not an object; stopping"
                )
            if "messages" in record:
                raise SystemExit(
                    f"ERROR: {path}:{line_number}: chat rows without seed_id->tests "
                    "mapping; stopping"
                )
            seed_id = record.get("id")
            tests = record.get("tests")
            if not isinstance(seed_id, str) or not seed_id.strip():
                raise SystemExit(
                    f"ERROR: {path}:{line_number}: missing seed_id; stopping"
                )
            if not isinstance(tests, str) or not tests.strip():
                raise SystemExit(
                    f"ERROR: {path}:{line_number}: missing hidden-tests mapping for "
                    f"seed_id {seed_id!r}; stopping"
                )


def load_seed_prompts(
    seed_paths: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="freshrust-raft-seeds-") as tmp:
        empty_eval = Path(tmp) / "empty_eval.jsonl"
        empty_eval.write_text("", encoding="utf-8")
        result = run_pipeline(seed_paths, empty_eval, 0)
    seeds = {seed.id: seed for seed in result.seed_report.accepted}
    prompts: list[dict[str, Any]] = []
    for index, pair in enumerate(result.assembly.kept_pairs):
        seed = seeds.get(pair.seed_id)
        if seed is None:
            raise SystemExit(
                "ERROR: missing seed_id->tests mapping for generated pair "
                f"{pair.id} (seed_id {pair.seed_id!r}); stopping"
            )
        if not seed.tests.strip():
            raise SystemExit(
                "ERROR: missing hidden-tests mapping for seed_id "
                f"{pair.seed_id!r} (pair {pair.id}); stopping"
            )
        prompt = (
            pair.user_message
            if hasattr(pair, "user_message")
            else build_user_message(pair)
        )
        uses_cargo = seed.use_cargo or "ringbuf" in seed.tests or "ringbuf" in prompt
        prompts.append(
            {
                "prompt_index": index,
                "pair_id": pair.id,
                "seed_id": pair.seed_id,
                "category": pair.category,
                "edition": pair.edition,
                "primary_code": pair.primary_code,
                "prompt": prompt,
                "tests": seed.tests,
                "uses_cargo": uses_cargo,
            }
        )
    pipeline_summary = {
        "seeds_accepted": len(result.seed_report.accepted),
        "seeds_rejected": len(result.seed_report.rejected),
        "seed_rejection_reasons": dict(
            sorted(Counter(item.reason for item in result.seed_report.rejected).items())
        ),
        "verified_targets": len(result.verified_seed_ids),
        "pairs": len(result.assembly.kept_pairs),
        "pipeline_dropped": result.assembly.dropped,
    }
    return prompts, pipeline_summary


def load_pair_prompts(
    additions_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chat_path = additions_dir / "chat.jsonl"
    meta_path = additions_dir / "meta.jsonl"
    seed_tests_path = additions_dir / "seed_tests.jsonl"
    if not chat_path.exists() or not meta_path.exists():
        raise SystemExit(
            f"ERROR: additions directory missing chat.jsonl or meta.jsonl: {additions_dir}"
        )
    chat_rows = load_jsonl(chat_path)
    meta_rows = load_jsonl(meta_path)
    seed_tests_rows = load_jsonl(seed_tests_path) if seed_tests_path.exists() else []
    if len(chat_rows) != len(meta_rows):
        raise SystemExit(
            f"ERROR: additions chat/meta count mismatch: {len(chat_rows)} != {len(meta_rows)}"
        )
    tests_by_pair: dict[str, str] = {}
    tests_by_seed: dict[str, str] = {}
    for record in seed_tests_rows:
        tests = record.get("tests")
        if isinstance(tests, str) and tests.strip():
            if record.get("pair_id"):
                tests_by_pair[str(record["pair_id"])] = tests
            if record.get("seed_id"):
                tests_by_seed[str(record["seed_id"])] = tests
    meta_by_row = {
        int(meta.get("row_index", i)): meta for i, meta in enumerate(meta_rows)
    }
    prompts: list[dict[str, Any]] = []
    missing: list[str] = []
    for index, row in enumerate(chat_rows):
        meta = meta_by_row.get(index)
        if meta is None:
            raise SystemExit(f"ERROR: missing meta row_index {index}; stopping")
        messages = row.get("messages", [])
        user_message = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"),
            "",
        )
        if not user_message.strip():
            raise SystemExit(
                f"ERROR: additions row {index} missing user message; stopping"
            )
        pair_id = str(meta.get("pair_id", f"addition-{index}"))
        seed_id = str(meta.get("seed_id", ""))
        tests = meta.get("tests")
        if not (isinstance(tests, str) and tests.strip()):
            tests = tests_by_pair.get(pair_id) or tests_by_seed.get(seed_id)
        if not (isinstance(tests, str) and tests.strip()):
            missing.append(pair_id)
            continue
        category = str(meta.get("category", "unknown"))
        uses_cargo = category == "D" or "ringbuf" in tests or "ringbuf" in user_message
        prompts.append(
            {
                "prompt_index": index,
                "pair_id": pair_id,
                "seed_id": seed_id,
                "category": category,
                "edition": str(meta.get("edition", "2024")),
                "primary_code": str(meta.get("primary_code", "none")),
                "prompt": user_message,
                "tests": tests,
                "uses_cargo": uses_cargo,
            }
        )
    if missing:
        preview = ", ".join(missing[:5])
        raise SystemExit(
            f"ERROR: missing seed_id->tests mapping for {len(missing)} additions "
            f"(first: {preview}); stopping"
        )
    summary = {
        "additions_dir": str(additions_dir),
        "chat_rows": len(chat_rows),
        "meta_rows": len(meta_rows),
        "seed_tests_rows": len(seed_tests_rows),
        "prompts": len(prompts),
        "tests_mapping": "meta.tests + seed_tests.jsonl (pair_id/seed_id)",
    }
    return prompts, summary


def verify_completion(
    content: str,
    tests: str,
    edition: str,
    uses_cargo: bool,
) -> tuple[bool, str, dict[str, Any]]:
    code, extraction_mode = extract_code(content)
    uses_cargo = uses_cargo or "ringbuf" in code
    violations = guard_violations(code)
    if violations:
        return (
            False,
            code,
            {"reason": "guard_violation", "violations": list(violations)},
        )
    compile_result = compile_candidate(code, edition, uses_ringbuf=uses_cargo)
    if not compile_result.success:
        return (
            False,
            code,
            {
                "reason": "compile_failed",
                "compile_method": compile_result.method,
                "extraction_mode": extraction_mode,
            },
        )
    test_result = run_hidden_tests(code, tests, edition, uses_ringbuf=uses_cargo)
    if not (
        test_result.ok
        and test_result.passed >= 1
        and test_result.failed == 0
        and not test_result.timed_out
    ):
        return (
            False,
            code,
            {
                "reason": "hidden_tests_failed",
                "tests_passed": test_result.passed,
                "tests_failed": test_result.failed,
                "timed_out": test_result.timed_out,
                "extraction_mode": extraction_mode,
            },
        )
    return (
        True,
        code,
        {
            "reason": "passed",
            "tests_passed": test_result.passed,
            "tests_failed": test_result.failed,
            "compile_method": test_result.method,
            "extraction_mode": extraction_mode,
        },
    )


def process_prompt(
    item: dict[str, Any],
    args: argparse.Namespace,
    api_key: str,
) -> dict[str, Any]:
    started = time.monotonic()
    passing: list[dict[str, Any]] = []
    usage_totals = {"input": 0, "cached_input": 0, "output": 0, "total": 0}
    sample_latencies: list[float] = []
    reasons: Counter[str] = Counter()
    samples_completed = 0
    for sample_index in range(args.samples_per_prompt):
        response = sample_completion(
            api_key,
            item["prompt"],
            args.timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
        samples_completed += 1
        sample_latencies.append(float(response["latency_ms"]))
        for key in usage_totals:
            usage_totals[key] += response["usage"][key]
        ok, code, detail = verify_completion(
            response["content"],
            item["tests"],
            item["edition"],
            item["uses_cargo"],
        )
        reasons[str(detail.get("reason", "unknown"))] += 1
        if ok:
            passing.append(
                {
                    "sample_index": sample_index,
                    "content": response["content"],
                    "code": code,
                    "code_len": len(code.strip()),
                    "content_len": len(response["content"]),
                    "usage": response["usage"],
                    "latency_ms": response["latency_ms"],
                    "finish_reason": response["finish_reason"],
                    "detail": detail,
                }
            )
    kept = None
    if passing:
        kept = min(
            passing,
            key=lambda entry: (
                entry["code_len"],
                entry["content_len"],
                entry["sample_index"],
            ),
        )
    cost_usd = (
        usage_totals["input"] * INPUT_PRICE_PER_M / 1_000_000.0
        + usage_totals["output"] * OUTPUT_PRICE_PER_M / 1_000_000.0
    )
    record: dict[str, Any] = {
        "prompt_index": item["prompt_index"],
        "pair_id": item["pair_id"],
        "seed_id": item["seed_id"],
        "category": item["category"],
        "edition": item["edition"],
        "primary_code": item["primary_code"],
        "prompt_sha256": sha256_text(item["prompt"]),
        "samples_requested": args.samples_per_prompt,
        "samples_completed": samples_completed,
        "passing_completions": len(passing),
        "sample_reasons": dict(sorted(reasons.items())),
        "sample_latencies_ms": sample_latencies,
        "prompt_wall_seconds": round(time.monotonic() - started, 3),
        "kept": kept is not None,
        "usage": usage_totals,
        "cost_usd": cost_usd,
        "timestamp": utc_timestamp(),
    }
    if kept is not None:
        record["kept_sample_index"] = kept["sample_index"]
        record["kept_code_len"] = kept["code_len"]
        record["kept_row"] = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": kept["content"]},
            ]
        }
        record["kept_meta"] = {
            "pair_id": f"{item['pair_id']}::raft-v1",
            "seed_id": item["seed_id"],
            "category": item["category"],
            "target": "raft",
            "operator": "raft",
            "primary_code": item["primary_code"],
            "edition": item["edition"],
            "source": "raft-v1",
            "license": "MIT",
        }
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAFT round with freshrust-v1")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed-additions", type=Path, nargs="+")
    source.add_argument("--additions-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples-per-prompt", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("ERROR: --workers must be >= 1")

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print(
            "ERROR: FIREWORKS_API_KEY is not set; refusing to call the model.",
            file=sys.stderr,
        )
        return 2

    if args.additions_dir is not None:
        prompts, source_summary = load_pair_prompts(args.additions_dir)
    else:
        validate_seed_additions(args.seed_additions)
        prompts, source_summary = load_seed_prompts(args.seed_additions)
    prompts_total = len(prompts)
    if args.limit is not None:
        prompts = prompts[: args.limit]

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    work_path = output_dir / "raft_work.jsonl"
    existing_work = load_jsonl(work_path)
    done_ids = {str(record["pair_id"]) for record in existing_work}
    work_records = list(existing_work)
    work_lock = threading.Lock()
    fatal_lock = threading.Lock()
    fatal_holder: dict[str, BaseException] = {}
    stop_event = threading.Event()

    pending = [item for item in prompts if item["pair_id"] not in done_ids]
    run_started = time.monotonic()
    print(
        f"[raft] prompts_total={prompts_total} run_prompts={len(prompts)} "
        f"already_done={len(done_ids)} pending={len(pending)} "
        f"workers={args.workers} samples_per_prompt={args.samples_per_prompt}",
        flush=True,
    )

    def run_one(item: dict[str, Any]) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        try:
            return process_prompt(item, args, api_key)
        except BaseException as exc:  # noqa: BLE001
            with fatal_lock:
                fatal_holder.setdefault("error", exc)
            stop_event.set()
            return None

    if args.workers == 1:
        for number, item in enumerate(pending, start=1):
            record = run_one(item)
            if record is not None:
                with work_lock:
                    append_jsonl(work_path, record)
                    work_records.append(record)
                    done_ids.add(str(record["pair_id"]))
                print(
                    f"[raft] {number}/{len(pending)} {record['pair_id']}: "
                    f"kept={record['kept']} passing={record['passing_completions']}/"
                    f"{record['samples_completed']} "
                    f"tokens={record['usage']['input']}/{record['usage']['output']} "
                    f"cost=${record['cost_usd']:.6f}",
                    flush=True,
                )
            if stop_event.is_set():
                break
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_one, item): item for item in pending}
            completed = 0
            for future in as_completed(futures):
                record = future.result()
                if record is None:
                    continue
                with work_lock:
                    append_jsonl(work_path, record)
                    work_records.append(record)
                    done_ids.add(str(record["pair_id"]))
                completed += 1
                if completed % 10 == 0 or completed == len(pending):
                    print(
                        f"[raft] completed {completed}/{len(pending)} "
                        f"(last {record['pair_id']}: kept={record['kept']} "
                        f"passing={record['passing_completions']}/"
                        f"{record['samples_completed']})",
                        flush=True,
                    )
                if stop_event.is_set():
                    for pending_future in futures:
                        pending_future.cancel()
    run_wall = time.monotonic() - run_started
    if fatal_holder:
        error = fatal_holder["error"]
        print(f"FATAL_API_ERROR {type(error).__name__}: {error}", flush=True)
        return 3

    order = {item["pair_id"]: item["prompt_index"] for item in prompts}
    work_records.sort(
        key=lambda record: order.get(
            str(record["pair_id"]), int(record.get("prompt_index", 0))
        )
    )

    chat_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    total_usage = {"input": 0, "cached_input": 0, "output": 0, "total": 0}
    total_samples = 0
    total_passing = 0
    total_cost = 0.0
    total_sample_latency_ms = 0.0
    for record in work_records:
        for key in total_usage:
            total_usage[key] += int(record.get("usage", {}).get(key, 0))
        total_samples += int(record.get("samples_completed", 0))
        total_passing += int(record.get("passing_completions", 0))
        total_cost += float(record.get("cost_usd", 0.0))
        total_sample_latency_ms += sum(
            float(value) for value in record.get("sample_latencies_ms", [])
        )
        if record.get("kept"):
            meta = dict(record["kept_meta"])
            meta["row_index"] = len(chat_rows)
            chat_rows.append(record["kept_row"])
            meta_rows.append(meta)
    write_jsonl(output_dir / "raft_chat.jsonl", chat_rows)
    write_jsonl(output_dir / "raft_meta.jsonl", meta_rows)
    sample_latency_seconds = total_sample_latency_ms / 1000.0
    report = {
        "model": RAFT_MODEL,
        "prompts_total": prompts_total,
        "prompts_in_scope": len(prompts),
        "prompts_processed": len(work_records),
        "prompts_kept": len(chat_rows),
        "sampled_completions": total_samples,
        "passing_completions": total_passing,
        "tokens": total_usage,
        "cost_usd": total_cost,
        "cost_formula": "input * $0.15/M + output * $0.50/M",
        "wall_time_seconds": round(run_wall, 3),
        "sum_sample_latency_seconds": round(sample_latency_seconds, 3),
        "concurrency_estimate": (
            round(sample_latency_seconds / run_wall, 3) if run_wall > 0 else None
        ),
        "settings": {
            "workers": args.workers,
            "samples_per_prompt": args.samples_per_prompt,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort or None,
            "system_message": True,
            "source_tag": "raft-v1",
        },
        "verifier": {
            "guards": "masked inner/outer allow and todo/unimplemented clean",
            "compile": "curated deny lints",
            "hidden_tests": ">=1 passed, zero failed",
            "sandbox_env": "allowlisted env only",
            "keep_rule": "at most 1 per prompt, shortest correct",
        },
        "source_summary": source_summary,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
