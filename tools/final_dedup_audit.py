#!/usr/bin/env python3
"""Final assembler-side dedup audit against all six sealed eval sets.

Outputs counts and row hashes only; sealed task text is never printed or
written into the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine import assembler

DEFAULT_DATASET = REPO_ROOT / ".tmp" / "checkpoints" / "final" / "chat.jsonl"
DEFAULT_SMOKE = REPO_ROOT / ".tmp" / "checkpoints" / "final" / "smoke" / "smoke50.jsonl"
SEALED_SETS = (
    ("core", REPO_ROOT / "eval" / "sealed" / "tasks.jsonl", 140),
    ("hard", REPO_ROOT / "eval" / "sealed-hard" / "tasks.jsonl", 60),
    ("extreme", REPO_ROOT / "eval" / "sealed-extreme" / "tasks.jsonl", 60),
    ("titan", REPO_ROOT / "eval" / "sealed-titan" / "tasks.jsonl", 100),
    ("abyss", REPO_ROOT / "eval" / "sealed-abyss" / "tasks.jsonl", 100),
    ("oblivion", REPO_ROOT / "eval" / "sealed-oblivion" / "tasks.jsonl", 60),
)
RUST_FENCE_RE = re.compile(r"```rust\s*\n(.*?)\n?```", re.DOTALL)


def load_sealed_signatures(path: Path) -> tuple[assembler.EvalSignatures, int]:
    code_hashes: set[str] = set()
    shingle_sets: list[frozenset[str]] = []
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(line)
            golden = task.get("golden")
            if not isinstance(golden, str):
                files = task.get("golden_files") or {}
                golden = "\n".join(str(value) for value in files.values())
            text = "\n".join(
                (
                    str(task.get("prompt", "")),
                    str(task.get("signature", "")),
                    golden,
                    str(task.get("hidden_tests", "")),
                )
            )
            shingle_sets.append(assembler._shingle_set(text))
            code_hashes.add(assembler._sha(golden))
            count += 1
    return assembler.EvalSignatures(frozenset(code_hashes), tuple(shingle_sets)), count


def extract_first_rust(text: str) -> str:
    match = RUST_FENCE_RE.search(text)
    return match.group(1) if match else ""


def row_codes(row: dict[str, Any]) -> tuple[str, str, bool]:
    messages = row.get("messages", [])
    user = next(
        (
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "user"
        ),
        "",
    )
    assistant = next(
        (
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "assistant"
        ),
        "",
    )
    user_code = extract_first_rust(user)
    assistant_code = extract_first_rust(assistant)
    if not user_code and not assistant_code:
        return user, assistant, False
    mutated = user_code or assistant_code
    target = assistant_code or user_code
    return mutated, target, True


def row_hash(row: dict[str, Any]) -> str:
    payload = json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_rows(
    path: Path,
    signatures: dict[str, assembler.EvalSignatures],
    counts: dict[str, int],
) -> dict[str, Any]:
    per_set = {
        name: {"checked": 0, "removed": 0, "reasons": Counter()} for name in signatures
    }
    removed_rows: list[dict[str, Any]] = []
    no_block = 0
    rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            mutated, target, has_block = row_codes(row)
            if not has_block:
                no_block += 1
            pair = SimpleNamespace(target_code=target, mutated_code=mutated)
            reasons: dict[str, str] = {}
            for name, signature in signatures.items():
                per_set[name]["checked"] += 1
                overlap = assembler._overlaps_eval(pair, signature)
                if overlap is not None:
                    per_set[name]["removed"] += 1
                    per_set[name]["reasons"][overlap] += 1
                    reasons[name] = overlap
            if reasons:
                removed_rows.append(
                    {
                        "row_index": index,
                        "row_sha256": row_hash(row),
                        "sets": reasons,
                    }
                )
    return {
        "path": str(path),
        "rows": rows,
        "rows_without_rust_block": no_block,
        "removed_unique_rows": len(removed_rows),
        "removed_rows": removed_rows,
        "per_set": {
            name: {
                "checked": data["checked"],
                "removed": data["removed"],
                "reasons": dict(sorted(data["reasons"].items())),
                "sealed_tasks_expected": counts[name],
            }
            for name, data in per_set.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit final dataset against all sealed eval sets."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--smoke", type=Path, default=DEFAULT_SMOKE)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    signatures: dict[str, assembler.EvalSignatures] = {}
    counts: dict[str, int] = {}
    for name, path, expected in SEALED_SETS:
        if not path.exists():
            print(f"ERROR: missing sealed set {name}: {path}", file=sys.stderr)
            return 2
        signatures[name], loaded = load_sealed_signatures(path)
        if loaded != expected:
            print(
                f"ERROR: sealed set {name} has {loaded} tasks; expected {expected}",
                file=sys.stderr,
            )
            return 2
        counts[name] = loaded

    report = {
        "threshold": assembler.EVAL_OVERLAP_THRESHOLD,
        "method": "assembler exact normalized target-code hash + 4-token shingle Jaccard vs sealed task text",
        "dataset": audit_rows(args.dataset, signatures, counts),
        "smoke": audit_rows(args.smoke, signatures, counts),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
