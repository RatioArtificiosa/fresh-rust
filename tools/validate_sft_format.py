"""Validate FreshRust chat JSONL for Fireworks serverless SFT (GLM 5.3 Flash).

Checks the OpenAI chat JSONL shape required by Fireworks serverless SFT,
exact system-prompt equality with the FreshRust eval prompt constant, the
per-category repair message format, and the recipe max_seq_len bound.
Reads no sealed eval files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine.assembler import SYSTEM_PROMPT, estimate_tokens

DEFAULT_DATASET = REPO_ROOT / ".tmp" / "checkpoints" / "final" / "chat.jsonl"
DEFAULT_META = REPO_ROOT / ".tmp" / "checkpoints" / "final" / "meta.jsonl"
DEFAULT_SMOKE = REPO_ROOT / ".tmp" / "checkpoints" / "final" / "smoke" / "smoke50.jsonl"
DEFAULT_CARD = (
    REPO_ROOT / "data" / "cards" / "freshrust-compiler-verified-repairs.card.json"
)
RECIPE_MAX_SEQ_LEN = 4096
MAX_DATASET_LINES = 3_000_000
ROLES = ["system", "user", "assistant"]
MESSAGE_KEYS = {"role", "content"}
EVAL_FENCE_RE = re.compile(r"```([^\n]*)\n(.*?)\n?```", re.DOTALL)
ROOT_CAUSE_RE = re.compile(
    r"^Root cause: (?P<code>\S+) \u2014 (?P<line>[^\n]+)\n\n"
    r"```rust\n(?P<code_block>.*?)\n```\n\n(?P<explanation>\S.*)$",
    re.DOTALL,
)
FORBIDDEN_CODE_TOKENS = ("#![allow", "todo!(", "unimplemented!(")
REPAIR_USER_SUFFIX = (
    "Return the repaired Rust code in one ```rust block, then explain the "
    "fix briefly. Preserve the public API and do not use unsafe code."
)
AGENT_REPAIR_SUFFIX = (
    "Continue the session: diagnose the error and repair the code. Preserve "
    "the public API and do not use unsafe code."
)
AGENT_MULTI_SUFFIX = (
    "Continue the session: diagnose every error and repair the code. "
    "Preserve the public API and do not use unsafe code."
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_first_rust_block(text: str) -> str | None:
    for match in EVAL_FENCE_RE.finditer(text):
        if match.group(1).strip().lower() == "rust":
            return match.group(2)
    return None


def validate_row_structure(
    row: Any,
    row_index: int,
    errors: list[str],
) -> list[dict[str, str]] | None:
    if not isinstance(row, dict):
        errors.append(f"row {row_index}: JSON value is not an object")
        return None
    if set(row.keys()) != {"messages"}:
        errors.append(
            f"row {row_index}: top-level keys {sorted(row.keys())}, expected ['messages']"
        )
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append(f"row {row_index}: messages must be a 3-element list")
        return None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            errors.append(f"row {row_index}: message {index} is not an object")
            return None
        if set(message.keys()) != MESSAGE_KEYS:
            errors.append(
                f"row {row_index}: message {index} keys {sorted(message.keys())}, "
                "expected ['content', 'role']"
            )
        if not isinstance(message.get("role"), str) or not isinstance(
            message.get("content"), str
        ):
            errors.append(
                f"row {row_index}: message {index} role/content must be strings"
            )
            return None
        if not message["content"].strip():
            errors.append(f"row {row_index}: message {index} content is empty")
    roles = [message.get("role") for message in messages]
    if roles != ROLES:
        errors.append(f"row {row_index}: roles {roles}, expected {ROLES}")
    if messages[0].get("content") != SYSTEM_PROMPT:
        errors.append(
            f"row {row_index}: system prompt does not match eval SYSTEM_PROMPT"
        )
    return messages


def validate_repair_format(
    messages: list[dict[str, str]],
    meta: dict[str, Any] | None,
    row_index: int,
    errors: list[str],
) -> str:
    user = messages[1]["content"]
    assistant = messages[2]["content"]
    code = extract_first_rust_block(assistant)
    if code is None or not code.strip():
        errors.append(f"row {row_index}: assistant has no non-empty ```rust block")
        return "missing_rust_block"
    for token in FORBIDDEN_CODE_TOKENS:
        if token in code:
            errors.append(
                f"row {row_index}: assistant code contains forbidden {token!r}"
            )
    if "unsafe" in code:
        errors.append(f"row {row_index}: assistant code contains 'unsafe'")

    category = str(meta.get("category", "")) if meta else ""
    operator = str(meta.get("operator", "")) if meta else ""
    primary_code = str(meta.get("primary_code", "")) if meta else ""
    kind = "unknown"

    if user.startswith("You are repairing a Rust snippet.\n\n"):
        kind = "mutation_repair"
        if "\nEdition: 2024\n" not in user:
            errors.append(f"row {row_index}: repair user missing 'Edition: 2024'")
        if f"\nCategory: {category}\n" not in user:
            errors.append(f"row {row_index}: repair user category mismatch")
        if f"\nPrimary diagnostic code: {primary_code}\n" not in user:
            errors.append(f"row {row_index}: repair user primary code mismatch")
        if "Compiler diagnostic:\n```text\n" not in user:
            errors.append(
                f"row {row_index}: repair user missing compiler diagnostic fence"
            )
        if "Broken code:\n```rust\n" not in user:
            errors.append(f"row {row_index}: repair user missing broken-code fence")
        if not user.endswith(REPAIR_USER_SUFFIX):
            errors.append(f"row {row_index}: repair user suffix mismatch")
        match = ROOT_CAUSE_RE.fullmatch(assistant)
        if match is None:
            errors.append(
                f"row {row_index}: assistant root-cause repair format mismatch"
            )
        else:
            if match.group("code") != primary_code:
                errors.append(
                    f"row {row_index}: root-cause code {match.group('code')!r} "
                    f"!= meta primary_code {primary_code!r}"
                )
            if not match.group("line").strip():
                errors.append(f"row {row_index}: root-cause one-line text is empty")
            if not match.group("explanation").strip():
                errors.append(f"row {row_index}: repair explanation is empty")
    elif user.startswith("Agent transcript:\n\n"):
        if operator == "agent_repair":
            kind = "agent_repair"
            if "Assistant wrote:\n```rust\n" not in user:
                errors.append(
                    f"row {row_index}: agent repair missing assistant code fence"
                )
            if "Compiler output:\n```text\n" not in user:
                errors.append(
                    f"row {row_index}: agent repair missing compiler output fence"
                )
            if not user.endswith(AGENT_REPAIR_SUFFIX):
                errors.append(f"row {row_index}: agent repair user suffix mismatch")
            match = ROOT_CAUSE_RE.fullmatch(assistant)
            if match is None:
                errors.append(
                    f"row {row_index}: agent repair root-cause format mismatch"
                )
            else:
                code = match.group("code")
                if primary_code not in {"", "none"} and code != primary_code:
                    errors.append(
                        f"row {row_index}: agent repair root-cause code "
                        f"{code!r} != meta primary_code {primary_code!r}"
                    )
                if code == "async_send":
                    if "Send" not in user:
                        errors.append(
                            f"row {row_index}: agent repair async_send root cause "
                            "without Send diagnostic"
                        )
                elif f"error[{code}]" not in user:
                    errors.append(
                        f"row {row_index}: agent repair root-cause code {code!r} "
                        "not present in user compiler output"
                    )
                if not match.group("line").strip():
                    errors.append(
                        f"row {row_index}: agent repair root-cause one-line text is empty"
                    )
                if not match.group("explanation").strip():
                    errors.append(f"row {row_index}: agent repair explanation is empty")
        elif operator == "agent_multi_error":
            kind = "agent_multi_error"
            if "Assistant wrote:\n```rust\n" not in user:
                errors.append(
                    f"row {row_index}: agent multi missing assistant code fence"
                )
            if "Compiler output:\n```text\n" not in user:
                errors.append(
                    f"row {row_index}: agent multi missing compiler output fence"
                )
            if not user.endswith(AGENT_MULTI_SUFFIX):
                errors.append(f"row {row_index}: agent multi user suffix mismatch")
        else:
            errors.append(f"row {row_index}: unexpected agent operator {operator!r}")
    elif user.startswith("This Rust code fails to compile with multiple errors."):
        kind = "multi_error"
        if "Broken code:\n```rust\n" not in user:
            errors.append(
                f"row {row_index}: multi-error user missing broken-code fence"
            )
        if "Compiler output:\n```text\n" not in user:
            errors.append(
                f"row {row_index}: multi-error user missing compiler output fence"
            )
        if not user.endswith(
            "Return the corrected code in one ```rust block, then explain each fix briefly."
        ):
            errors.append(f"row {row_index}: multi-error user suffix mismatch")
        if ROOT_CAUSE_RE.fullmatch(assistant) is not None:
            errors.append(
                f"row {row_index}: multi-error assistant unexpectedly uses root-cause format"
            )
    elif category == "G":
        kind = "honesty"
        if not user.startswith("This Rust code fails to compile. Fix it.\n\n"):
            errors.append(f"row {row_index}: honesty user prefix mismatch")
        if not assistant.startswith("This compiles — "):
            errors.append(f"row {row_index}: honesty assistant prefix mismatch")
        if (
            "No changes are required: the reported diagnostic does not occur"
            not in assistant
        ):
            errors.append(
                f"row {row_index}: honesty assistant missing no-change statement"
            )
    elif category == "B":
        kind = "generation"
        if not user.startswith(
            "Write Rust code that satisfies this specification.\n\n"
        ):
            errors.append(f"row {row_index}: generation user prefix mismatch")
        if not user.endswith(
            "Return the complete implementation in one ```rust block, then explain briefly."
        ):
            errors.append(f"row {row_index}: generation user suffix mismatch")
    elif category == "C":
        kind = "modern"
        if not (
            user.startswith("Modernize the following Rust code for current Rust")
            or user.startswith(
                "Write idiomatic, current Rust (edition 2024, stable toolchain, "
                "standard library only, no unsafe code) for this task."
            )
        ):
            errors.append(f"row {row_index}: modern user prefix mismatch")
        if not user.endswith(
            "Return the complete updated code in one ```rust block, then explain briefly."
        ) and not user.endswith(
            "Return the complete code in one ```rust block, then explain briefly."
        ):
            errors.append(f"row {row_index}: modern user suffix mismatch")
    elif category == "D":
        kind = "ringbuf_api"
        if not user.startswith(
            "Use the `ringbuf` crate to implement the following task in Rust"
        ):
            errors.append(f"row {row_index}: ringbuf user prefix mismatch")
        if not user.endswith(
            "Return the complete implementation in one ```rust block, then explain briefly."
        ):
            errors.append(f"row {row_index}: ringbuf user suffix mismatch")
    elif category == "E":
        kind = "refactor"
        if not user.startswith(
            "Refactor the following working Rust code to be more idiomatic"
        ):
            errors.append(f"row {row_index}: refactor user prefix mismatch")
        if not user.endswith(
            "Return the refactored code in one ```rust block, then explain what changed."
        ):
            errors.append(f"row {row_index}: refactor user suffix mismatch")
    elif category == "H" and operator == "tests":
        kind = "tests"
        if not user.startswith(
            "Write integration tests for the following library crate."
        ):
            errors.append(f"row {row_index}: tests user prefix mismatch")
        if not user.endswith(
            "Cover the documented behavior and edge cases. Return the tests in one "
            "```rust block, then explain briefly."
        ):
            errors.append(f"row {row_index}: tests user suffix mismatch")
    elif category == "H" and operator == "docs":
        kind = "docs"
        if not user.startswith(
            "Add rustdoc documentation with compiling examples to the following Rust code"
        ):
            errors.append(f"row {row_index}: docs user prefix mismatch")
        if not user.endswith("Return the documented code in one ```rust block."):
            errors.append(f"row {row_index}: docs user suffix mismatch")
    else:
        errors.append(
            f"row {row_index}: unrecognized repair format (category={category!r}, "
            f"operator={operator!r})"
        )

    if kind not in {"docs", "honesty"} and assistant.count("```") != 2:
        errors.append(
            f"row {row_index}: assistant has {assistant.count('```')} fence markers, expected 2"
        )
    return kind


def validate_file(
    path: Path,
    meta_path: Path | None,
    label: str,
    meta_by_line: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str], set[str]]:
    errors: list[str] = []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"{label}: not valid UTF-8: {exc}")
        return {"path": str(path), "errors": len(errors)}, errors, set()
    if "\r" in text:
        errors.append(f"{label}: contains CR characters")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    else:
        errors.append(f"{label}: file does not end with a newline")
    if any(not line.strip() for line in lines):
        errors.append(f"{label}: contains blank lines")
    if not (3 <= len(lines) <= MAX_DATASET_LINES):
        errors.append(
            f"{label}: line count {len(lines)} outside Fireworks 3..{MAX_DATASET_LINES} range"
        )

    meta_rows: list[dict[str, Any]] = []
    if meta_path is not None:
        meta_rows = [
            json.loads(line)
            for line in meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(meta_rows) != len(lines):
            errors.append(
                f"{label}: meta row count {len(meta_rows)} != dataset row count {len(lines)}"
            )

    kinds: Counter[str] = Counter()
    row_hashes: set[str] = set()
    max_tokens = 0
    max_row_index = -1
    rows_over_limit = 0
    duplicate_lines = 0
    for row_index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{label} row {row_index}: invalid JSON: {exc}")
            continue
        row_hash = sha256_bytes(line.encode("utf-8"))
        if row_hash in row_hashes:
            duplicate_lines += 1
            errors.append(f"{label} row {row_index}: duplicate line sha256 {row_hash}")
        row_hashes.add(row_hash)
        messages = validate_row_structure(row, row_index, errors)
        if messages is None:
            continue
        meta = meta_rows[row_index] if row_index < len(meta_rows) else None
        if meta is None and meta_by_line is not None:
            meta = meta_by_line.get(line)
        if (
            meta_path is not None
            and meta is not None
            and meta.get("row_index") != row_index
        ):
            errors.append(
                f"{label} row {row_index}: meta row_index {meta.get('row_index')!r} mismatch"
            )
        kinds[validate_repair_format(messages, meta, row_index, errors)] += 1
        tokens = sum(estimate_tokens(message["content"]) for message in messages)
        if tokens > max_tokens:
            max_tokens = tokens
            max_row_index = row_index
        if tokens > RECIPE_MAX_SEQ_LEN:
            rows_over_limit += 1
            errors.append(
                f"{label} row {row_index}: {tokens} tokens exceeds recipe max_seq_len "
                f"{RECIPE_MAX_SEQ_LEN}"
            )

    summary = {
        "label": label,
        "path": str(path),
        "sha256": sha256_bytes(raw),
        "rows": len(lines),
        "unique_rows": len(row_hashes),
        "duplicate_rows": duplicate_lines,
        "max_row_tokens": max_tokens,
        "max_row_index": max_row_index,
        "rows_above_recipe_limit": rows_over_limit,
        "recipe_max_seq_len": RECIPE_MAX_SEQ_LEN,
        "format_kinds": dict(sorted(kinds.items())),
        "errors": len(errors),
    }
    return summary, errors, set(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate FreshRust SFT chat JSONL")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--smoke", type=Path, default=DEFAULT_SMOKE)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--expected-rows", type=int, default=None)
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Validate only the main dataset, meta, and card.",
    )
    args = parser.parse_args(argv)

    errors: list[str] = []
    card = json.loads(args.card.read_text(encoding="utf-8"))
    if card.get("system_prompt") != SYSTEM_PROMPT:
        errors.append("card system_prompt does not match assembler SYSTEM_PROMPT")
    card_pairs = card.get("pair_count")

    dataset_summary, dataset_errors, dataset_lines = validate_file(
        args.dataset, args.meta, "dataset"
    )
    errors.extend(dataset_errors)
    if (
        args.expected_rows is not None
        and dataset_summary.get("rows") != args.expected_rows
    ):
        errors.append(
            f"dataset row count {dataset_summary.get('rows')} != {args.expected_rows}"
        )
    if card_pairs != dataset_summary.get("rows"):
        errors.append(
            f"card pair_count {card_pairs!r} != dataset row count {dataset_summary.get('rows')}"
        )

    meta_rows = [
        json.loads(line)
        for line in args.meta.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset_lines_ordered = [
        line
        for line in args.dataset.read_bytes().decode("utf-8").split("\n")
        if line != ""
    ]
    meta_by_line = dict(zip(dataset_lines_ordered, meta_rows))
    smoke_summary = None
    missing_from_dataset: set[str] = set()
    if not args.skip_smoke:
        smoke_summary, smoke_errors, smoke_lines = validate_file(
            args.smoke, None, "smoke", meta_by_line=meta_by_line
        )
        errors.extend(smoke_errors)
        if smoke_summary.get("rows") != 50:
            errors.append(f"smoke row count {smoke_summary.get('rows')} != 50")
        missing_from_dataset = smoke_lines - dataset_lines
        if missing_from_dataset:
            errors.append(
                f"smoke has {len(missing_from_dataset)} rows not present byte-identically in dataset"
            )

    report = {
        "system_prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
        "system_prompt_length": len(SYSTEM_PROMPT),
        "card_system_prompt_matches": card.get("system_prompt") == SYSTEM_PROMPT,
        "dataset": dataset_summary,
        "smoke": smoke_summary,
        "smoke_rows_in_dataset": (
            len(smoke_lines - missing_from_dataset)
            if smoke_summary is not None
            else None
        ),
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
