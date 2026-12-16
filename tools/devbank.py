#!/usr/bin/env python3
"""Check and score the non-sealed FreshRust dev/task bank.

The dev bank lives at ``data/devbank/tasks.jsonl`` and is a small, public task
set for checkpoint checks during training. It is never used for training and
is checked for overlap against the sealed evaluation set programmatically.

Commands:
    python tools/devbank.py --check
    python tools/devbank.py --check --json
    python tools/devbank.py --list
    python tools/devbank.py --score predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine.assembler import (
    EVAL_OVERLAP_THRESHOLD,
    _jaccard,
    _sha,
    _shingle_set,
    load_eval_signatures,
)
from tools.engine.sandbox import (
    SandboxInputError,
    compile_candidate,
    run_hidden_tests,
)

DEFAULT_TASKS = REPO_ROOT / "data" / "devbank" / "tasks.jsonl"
DEFAULT_SEALED_TASKS = REPO_ROOT / "eval" / "sealed" / "tasks.jsonl"
VALID_CATEGORIES = frozenset("ABCDEFGH")
VALID_KINDS = frozenset(
    {
        "repair",
        "generation",
        "modern",
        "ringbuf_api",
        "refactor",
        "agent_repair",
        "honesty",
        "tests",
        "docs",
    }
)
VALID_MODES = ("implement", "tests")
VALID_EDITIONS = ("2015", "2018", "2021", "2024")
TEST_ATTR_RE = re.compile(r"#\s*\[\s*test\s*\]")
RUST_FENCE_RE = re.compile(
    r"```(?:rust|rs)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE
)


@dataclass(frozen=True)
class DevTask:
    """One validated dev-bank task."""

    id: str
    category: str
    kind: str
    mode: str
    edition: str
    crate: str
    prompt: str
    signature: str
    golden: str
    hidden_tests: str
    min_tests: int

    @property
    def uses_ringbuf(self) -> bool:
        return self.crate == "ringbuf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "kind": self.kind,
            "mode": self.mode,
            "edition": self.edition,
            "crate": self.crate,
            "prompt": self.prompt,
            "signature": self.signature,
            "golden": self.golden,
            "hidden_tests": self.hidden_tests,
            "min_tests": self.min_tests,
        }


def _load_tasks(path: Path) -> tuple[list[DevTask], list[str]]:
    tasks: list[DevTask] = []
    errors: list[str] = []
    if not path.is_file():
        return [], [f"tasks file not found: {path}"]
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                errors.append(f"line {line_number}: blank line")
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"line {line_number}: task must be an object")
                continue
            prefix = f"line {line_number}"
            task_id = obj.get("id")
            if not isinstance(task_id, str) or not task_id.startswith("DEV-"):
                errors.append(f"{prefix}: id must be a string starting with DEV-")
                continue
            prefix = f"{prefix} ({task_id})"
            if task_id in seen:
                errors.append(f"{prefix}: duplicate id")
                continue
            required = ("category", "kind", "edition", "crate", "prompt", "signature")
            required += ("golden", "hidden_tests")
            missing = [
                key
                for key in required
                if not isinstance(obj.get(key), str) or not str(obj.get(key)).strip()
            ]
            if missing:
                errors.append(f"{prefix}: missing field(s): {', '.join(missing)}")
                continue
            category = str(obj["category"])
            kind = str(obj["kind"])
            edition = str(obj["edition"])
            crate = str(obj["crate"])
            mode = str(obj.get("mode", "implement"))
            min_tests = obj.get("min_tests", 1)
            if category not in VALID_CATEGORIES:
                errors.append(f"{prefix}: invalid category {category!r}")
                continue
            if kind not in VALID_KINDS:
                errors.append(f"{prefix}: invalid kind {kind!r}")
                continue
            if edition not in VALID_EDITIONS:
                errors.append(f"{prefix}: invalid edition {edition!r}")
                continue
            if crate not in ("std", "ringbuf"):
                errors.append(f"{prefix}: invalid crate {crate!r}")
                continue
            if mode not in VALID_MODES:
                errors.append(f"{prefix}: invalid mode {mode!r}")
                continue
            if (
                isinstance(min_tests, bool)
                or not isinstance(min_tests, int)
                or min_tests < 1
            ):
                errors.append(f"{prefix}: min_tests must be a positive integer")
                continue
            hidden_tests = str(obj["hidden_tests"])
            if not TEST_ATTR_RE.search(hidden_tests):
                errors.append(f"{prefix}: hidden_tests must contain #[test]")
                continue
            seen.add(task_id)
            tasks.append(
                DevTask(
                    id=task_id,
                    category=category,
                    kind=kind,
                    mode=mode,
                    edition=edition,
                    crate=crate,
                    prompt=str(obj["prompt"]),
                    signature=str(obj["signature"]),
                    golden=str(obj["golden"]),
                    hidden_tests=hidden_tests,
                    min_tests=min_tests,
                )
            )
    return tasks, errors


def _task_overlap(task: DevTask, eval_signatures: Any) -> tuple[bool, float]:
    text = f"{task.prompt}\n{task.signature}\n{task.golden}\n{task.hidden_tests}"
    golden_hash = _sha(task.golden)
    task_shingles = _shingle_set(text)
    best = 0.0
    exact = False
    for eval_task in eval_signatures.shingle_sets:
        best = max(best, _jaccard(task_shingles, eval_task))
    if golden_hash in eval_signatures.code_hashes:
        exact = True
    return exact or best >= EVAL_OVERLAP_THRESHOLD, best


def check_bank(
    tasks_path: Path,
    sealed_tasks_path: Path | None,
) -> tuple[dict[str, Any], bool]:
    tasks, errors = _load_tasks(tasks_path)
    results: list[dict[str, Any]] = []
    ok = not errors

    for task in tasks:
        try:
            compile_result = compile_candidate(
                task.golden, task.edition, task.uses_ringbuf
            )
            test_result = run_hidden_tests(
                task.golden, task.hidden_tests, task.edition, task.uses_ringbuf
            )
        except SandboxInputError as exc:
            results.append({"id": task.id, "ok": False, "reasons": [str(exc)]})
            ok = False
            continue
        reasons: list[str] = []
        if not compile_result.success:
            reasons.append("golden_compile_failed")
        if test_result.timed_out:
            reasons.append("hidden_tests_timeout")
        if not test_result.ok:
            reasons.append(
                "hidden_tests_not_run"
                if test_result.passed == 0 and test_result.failed == 0
                else "hidden_tests_failed"
            )
        if test_result.passed < task.min_tests:
            reasons.append("too_few_tests")
        results.append(
            {
                "id": task.id,
                "ok": not reasons,
                "reasons": reasons,
                "tests_passed": test_result.passed,
                "tests_failed": test_result.failed,
            }
        )
        if reasons:
            ok = False

    overlap: dict[str, Any] = {"checked": False}
    if sealed_tasks_path is not None and sealed_tasks_path.is_file():
        signatures = load_eval_signatures(sealed_tasks_path)
        overlaps: list[dict[str, Any]] = []
        max_similarity = 0.0
        for task in tasks:
            is_overlap, similarity = _task_overlap(task, signatures)
            max_similarity = max(max_similarity, similarity)
            if is_overlap:
                overlaps.append({"id": task.id, "similarity": round(similarity, 4)})
        overlap = {
            "checked": True,
            "eval_task_count": len(signatures.shingle_sets),
            "threshold": EVAL_OVERLAP_THRESHOLD,
            "max_similarity": round(max_similarity, 4),
            "overlaps": overlaps,
        }
        if overlaps:
            ok = False
    elif sealed_tasks_path is not None:
        overlap = {"checked": False, "reason": "sealed tasks file not present"}

    by_category = Counter(task.category for task in tasks)
    by_kind = Counter(task.kind for task in tasks)
    summary = {
        "tasks": len(tasks),
        "passed": sum(1 for item in results if item["ok"]),
        "failed": sum(1 for item in results if not item["ok"]),
        "errors": errors,
        "by_category": dict(sorted(by_category.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "overlap": overlap,
        "results": results,
    }
    return summary, ok


def extract_rust_code(completion: str) -> str:
    """Extract the first fenced Rust block, or return the raw completion."""
    match = RUST_FENCE_RE.search(completion)
    if match is not None:
        return match.group(1)
    return completion.strip() + "\n"


def score_predictions(
    tasks_path: Path,
    predictions_path: Path,
) -> tuple[dict[str, Any], bool]:
    tasks, errors = _load_tasks(tasks_path)
    if errors:
        return {"errors": errors, "total": 0, "passed": 0, "failed": 0}, False

    predictions: dict[str, str] = {}
    prediction_errors: list[str] = []
    with predictions_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                prediction_errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
                prediction_errors.append(f"line {line_number}: missing string id")
                continue
            completion = obj.get("completion", obj.get("code"))
            if not isinstance(completion, str):
                prediction_errors.append(
                    f"line {line_number}: missing string completion"
                )
                continue
            predictions[str(obj["id"])] = completion

    results: list[dict[str, Any]] = []
    for task in tasks:
        completion = predictions.get(task.id)
        if completion is None:
            results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "kind": task.kind,
                    "passed": False,
                    "reason": "missing_prediction",
                }
            )
            continue
        code = extract_rust_code(completion)
        if task.mode == "tests":
            subject = task.golden
            tests = code
        else:
            subject = code
            tests = task.hidden_tests
        try:
            if task.mode == "tests":
                # The predicted tests run against the fixed library code.
                test_result = run_hidden_tests(
                    subject, tests, task.edition, task.uses_ringbuf
                )
                compile_ok = True
            else:
                compile_result = compile_candidate(
                    subject, task.edition, task.uses_ringbuf
                )
                compile_ok = compile_result.success
                if not compile_ok:
                    test_result = None
                else:
                    test_result = run_hidden_tests(
                        subject, tests, task.edition, task.uses_ringbuf
                    )
        except SandboxInputError as exc:
            results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "kind": task.kind,
                    "passed": False,
                    "reason": f"sandbox_limit:{exc}",
                }
            )
            continue

        if not compile_ok:
            results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "kind": task.kind,
                    "passed": False,
                    "reason": "compile_failed",
                }
            )
            continue
        assert test_result is not None
        passed = (
            test_result.ok
            and not test_result.timed_out
            and test_result.failed == 0
            and test_result.passed >= task.min_tests
        )
        reason = "passed"
        if not passed:
            if test_result.timed_out:
                reason = "tests_timeout"
            elif test_result.passed == 0 and test_result.failed == 0:
                reason = "tests_not_run"
            elif test_result.failed > 0:
                reason = "tests_failed"
            else:
                reason = "too_few_tests"
        results.append(
            {
                "id": task.id,
                "category": task.category,
                "kind": task.kind,
                "passed": passed,
                "reason": reason,
                "tests_passed": test_result.passed,
                "tests_failed": test_result.failed,
            }
        )

    by_category: dict[str, dict[str, int]] = {}
    by_kind: dict[str, dict[str, int]] = {}
    for item in results:
        for bucket, key in ((by_category, item["category"]), (by_kind, item["kind"])):
            entry = bucket.setdefault(key, {"total": 0, "passed": 0})
            entry["total"] += 1
            entry["passed"] += 1 if item["passed"] else 0
    passed_count = sum(1 for item in results if item["passed"])
    summary = {
        "tasks": len(tasks),
        "total": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "by_category": dict(sorted(by_category.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "prediction_errors": prediction_errors,
        "results": results,
    }
    return summary, True


def _format_check(summary: dict[str, Any]) -> str:
    lines = [
        "FreshRust dev bank check",
        f"Tasks: {summary['tasks']}",
        f"Passed: {summary['passed']}",
        f"Failed: {summary['failed']}",
    ]
    for item in summary["results"]:
        if not item["ok"]:
            lines.append(f"  FAIL {item['id']}: {', '.join(item['reasons'])}")
    overlap = summary.get("overlap", {})
    if overlap.get("checked"):
        lines.append(
            f"Sealed overlap check: max similarity {overlap['max_similarity']} "
            f"(threshold {overlap['threshold']}, eval tasks {overlap['eval_task_count']})"
        )
        for item in overlap.get("overlaps", []):
            lines.append(f"  OVERLAP {item['id']}: {item['similarity']}")
    else:
        lines.append(f"Sealed overlap check: skipped ({overlap.get('reason', 'n/a')})")
    if summary.get("errors"):
        lines.append("Schema errors:")
        lines.extend(f"  - {error}" for error in summary["errors"])
    lines.append("")
    lines.append(
        "Check: OK"
        if summary["failed"] == 0
        and not summary["errors"]
        and not overlap.get("overlaps")
        else "Check: FAILED"
    )
    return "\n".join(lines) + "\n"


def _format_score(summary: dict[str, Any]) -> str:
    lines = [
        "FreshRust dev bank score",
        f"Total: {summary.get('total', 0)}",
        f"Passed: {summary.get('passed', 0)}",
        f"Failed: {summary.get('failed', 0)}",
    ]
    for name, bucket in summary.get("by_category", {}).items():
        lines.append(f"  category {name}: {bucket['passed']}/{bucket['total']} passed")
    for name, bucket in summary.get("by_kind", {}).items():
        lines.append(f"  kind {name}: {bucket['passed']}/{bucket['total']} passed")
    for item in summary.get("results", []):
        if not item.get("passed"):
            lines.append(f"  FAIL {item['id']}: {item.get('reason')}")
    if summary.get("prediction_errors"):
        lines.append("Prediction errors:")
        lines.extend(f"  - {error}" for error in summary["prediction_errors"])
    if summary.get("errors"):
        lines.append("Task errors:")
        lines.extend(f"  - {error}" for error in summary["errors"])
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devbank.py",
        description="Check and score the non-sealed FreshRust dev/task bank.",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--sealed-tasks", type=Path, default=DEFAULT_SEALED_TASKS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--score", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks_path = args.tasks.expanduser()

    if args.list:
        tasks, errors = _load_tasks(tasks_path)
        payload = [task.to_dict() for task in tasks]
        if args.json:
            sys.stdout.write(
                json.dumps({"tasks": payload, "errors": errors}, indent=2) + "\n"
            )
        else:
            for task in tasks:
                first_line = task.prompt.splitlines()[0] if task.prompt else ""
                sys.stdout.write(
                    f"{task.id} [{task.category}/{task.kind}/{task.mode}] {first_line}\n"
                )
            for error in errors:
                sys.stdout.write(f"ERROR: {error}\n")
        return 0 if not errors else 1

    if args.score is not None:
        summary, ok = score_predictions(tasks_path, args.score.expanduser())
        if args.json:
            sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        else:
            sys.stdout.write(_format_score(summary))
        return 0 if ok else 1

    sealed = args.sealed_tasks.expanduser() if args.sealed_tasks is not None else None
    summary, ok = check_bank(tasks_path, sealed)
    if args.json:
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    else:
        sys.stdout.write(_format_check(summary))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
