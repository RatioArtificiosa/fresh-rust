"""Assemble repair chat rows with exact/near dedup and eval isolation."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.engine.mutator import MutationPair
from tools.engine.pairs import DirectPair
from tools.engine.sandbox import (
    ALLOWED_DEPENDENCIES,
    COMPILE_TIMEOUT_SECONDS,
    CURATED_DENY_LINTS,
    TEST_TIMEOUT_SECONDS,
    TOOLCHAIN,
)

PairLike = MutationPair | DirectPair

SYSTEM_PROMPT = (
    "You are a Rust specialist. Write correct, idiomatic, current Rust "
    "(edition 2024, stable toolchain). Prefer safe Rust and minimal diffs. "
    "State the root cause in one line, give the corrected code, then explain "
    "briefly. Never invent APIs; if code already compiles, say so."
)

NEAR_DUP_THRESHOLD = 0.85
EVAL_OVERLAP_THRESHOLD = 0.80
SHINGLE_SIZE = 4
TOKEN_ESTIMATE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\s]")
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
TOKEN_BUCKETS = (
    ("0-128", 0, 128),
    ("129-256", 129, 256),
    ("257-512", 257, 512),
    ("513-1024", 513, 1024),
    ("1025-2048", 1025, 2048),
    ("2049-4096", 2049, 4096),
    ("4097+", 4097, None),
)

EXPLANATIONS = {
    "E0308": "The corrected code restores the type expected at the failing expression.",
    "E0433": "The corrected code restores the in-scope path used by the snippet.",
    "E0599": "The corrected code calls an existing method on the receiver type.",
    "E0277": "The corrected code satisfies the required trait bound.",
    "E0382": "The corrected code stops using the value after it has been moved.",
    "E0502": "The corrected code removes the conflicting immutable borrow.",
    "E0499": "The corrected code ensures mutable borrows do not overlap.",
    "E0425": "The corrected code declares or restores the missing identifier.",
    "E0597": "The corrected code keeps the borrowed value alive long enough.",
    "E0515": "The corrected code returns an owned value instead of a local reference.",
    "E0106": "The corrected code adds the missing lifetime relationship.",
    "E0596": "The corrected code declares the value mutable before borrowing it.",
    "E0507": "The corrected code clones or borrows instead of moving out of a reference.",
    "async_send": "The corrected code avoids holding a non-Send value across an await.",
}


@dataclass(frozen=True)
class EvalSignatures:
    code_hashes: frozenset[str]
    shingle_sets: tuple[frozenset[str], ...]


@dataclass(frozen=True)
class AssemblyResult:
    rows: tuple[dict[str, Any], ...]
    kept_pairs: tuple[PairLike, ...]
    dropped: dict[str, int]
    eval_task_count: int
    token_histogram: dict[str, int]
    max_row: dict[str, Any] | None
    distribution: dict[str, dict[str, int]]
    shuffle_seed: int


def _normalize(text: str) -> str:
    return " ".join(COMMENT_RE.sub(" ", text).lower().split())


def _tokens(text: str) -> list[str]:
    return TOKEN_ESTIMATE_RE.findall(_normalize(text))


def _shingle_set(text: str) -> frozenset[str]:
    tokens = _tokens(text)
    if not tokens:
        return frozenset()
    if len(tokens) < SHINGLE_SIZE:
        return frozenset(tokens)
    return frozenset(
        " ".join(tokens[index : index + SHINGLE_SIZE])
        for index in range(len(tokens) - SHINGLE_SIZE + 1)
    )


def _sha(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def estimate_tokens(text: str) -> int:
    """Lexical token estimate used for the data-card histogram."""
    return len(TOKEN_ESTIMATE_RE.findall(text))


def load_eval_signatures(path: Path) -> EvalSignatures:
    """Load sealed eval signatures for overlap checks without exposing them."""
    code_hashes: set[str] = set()
    shingle_sets: list[frozenset[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(line)
            text = "\n".join(
                str(task.get(key, ""))
                for key in ("prompt", "signature", "golden", "hidden_tests")
            )
            shingle_sets.append(_shingle_set(text))
            code_hashes.add(_sha(str(task.get("golden", ""))))
    return EvalSignatures(frozenset(code_hashes), tuple(shingle_sets))


def build_user_message(pair: MutationPair) -> str:
    return (
        "You are repairing a Rust snippet.\n\n"
        f"Edition: {pair.edition}\n"
        f"Category: {pair.category}\n"
        f"Primary diagnostic code: {pair.primary_code}\n\n"
        "Compiler diagnostic:\n"
        "```text\n"
        f"{pair.diagnostic_text.strip()}\n"
        "```\n\n"
        "Broken code:\n"
        "```rust\n"
        f"{pair.mutated_code.strip()}\n"
        "```\n\n"
        "Return the repaired Rust code in one ```rust block, then explain the "
        "fix briefly. Preserve the public API and do not use unsafe code."
    )


def build_assistant_message(pair: MutationPair) -> str:
    explanation = EXPLANATIONS.get(
        pair.primary_code,
        EXPLANATIONS.get(
            pair.target, "The corrected code resolves the reported compiler error."
        ),
    )
    return (
        f"Root cause: {pair.primary_code} — {pair.root_cause}\n\n"
        "```rust\n"
        f"{pair.target_code.strip()}\n"
        "```\n\n"
        f"{explanation}"
    )


def build_row(pair: PairLike) -> dict[str, Any]:
    if isinstance(pair, DirectPair):
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": pair.user_message},
                {"role": "assistant", "content": pair.assistant_message},
            ]
        }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(pair)},
            {"role": "assistant", "content": build_assistant_message(pair)},
        ]
    }


def _pair_dedup_text(pair: PairLike) -> str:
    if isinstance(pair, DirectPair):
        return f"{pair.user_message}\n{pair.target_code}"
    return f"{pair.mutated_code}\n{pair.primary_code}"


def _overlaps_eval(pair: PairLike, eval_signatures: EvalSignatures) -> str | None:
    if _sha(pair.target_code) in eval_signatures.code_hashes:
        return "eval_exact_overlap"
    target_shingles = _shingle_set(pair.target_code)
    mutated_shingles = _shingle_set(pair.mutated_code)
    for eval_shingles in eval_signatures.shingle_sets:
        similarity = max(
            _jaccard(target_shingles, eval_shingles),
            _jaccard(mutated_shingles, eval_shingles),
        )
        if similarity >= EVAL_OVERLAP_THRESHOLD:
            return "eval_near_overlap"
    return None


def _token_count(row: dict[str, Any]) -> int:
    return sum(estimate_tokens(message["content"]) for message in row["messages"])


def _histogram(
    rows: tuple[dict[str, Any], ...],
) -> tuple[dict[str, int], dict[str, Any] | None]:
    histogram = {label: 0 for label, _, _ in TOKEN_BUCKETS}
    max_row: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        tokens = _token_count(row)
        for label, low, high in TOKEN_BUCKETS:
            if tokens >= low and (high is None or tokens <= high):
                histogram[label] += 1
                break
        if max_row is None or tokens > max_row["tokens"]:
            max_row = {"row_index": index, "tokens": tokens}
    return histogram, max_row


def _distribution(pairs: tuple[PairLike, ...]) -> dict[str, dict[str, int]]:
    fields = {
        "category": lambda pair: pair.category,
        "edition": lambda pair: pair.edition,
        "license": lambda pair: pair.license,
        "source": lambda pair: pair.source,
        "primary_code": lambda pair: pair.primary_code,
        "target": lambda pair: pair.target,
        "operator": lambda pair: pair.operator,
    }
    return {
        name: dict(sorted(Counter(getter(pair) for pair in pairs).items()))
        for name, getter in fields.items()
    }


def assemble(
    pairs: Sequence[PairLike],
    eval_tasks_path: Path,
    shuffle_seed: int,
) -> AssemblyResult:
    """Dedup, shuffle, and render final chat rows."""
    eval_signatures = load_eval_signatures(eval_tasks_path)
    dropped: Counter[str] = Counter()
    kept_pairs: list[PairLike] = []
    kept_rows: list[dict[str, Any]] = []
    exact_seen: set[str] = set()
    shingle_sets: list[frozenset[str]] = []

    for pair in pairs:
        eval_overlap = _overlaps_eval(pair, eval_signatures)
        if eval_overlap is not None:
            dropped[eval_overlap] += 1
            continue

        dedup_text = _pair_dedup_text(pair)
        exact_key = _sha(dedup_text)
        if exact_key in exact_seen:
            dropped["exact_duplicate"] += 1
            continue
        shingles = _shingle_set(dedup_text)
        if any(
            _jaccard(shingles, previous) >= NEAR_DUP_THRESHOLD
            for previous in shingle_sets
        ):
            dropped["near_duplicate"] += 1
            continue

        exact_seen.add(exact_key)
        shingle_sets.append(shingles)
        kept_pairs.append(pair)
        kept_rows.append(build_row(pair))

    combined = list(zip(kept_pairs, kept_rows, strict=True))
    random.Random(shuffle_seed).shuffle(combined)
    shuffled_pairs = tuple(pair for pair, _ in combined)
    shuffled_rows = tuple(row for _, row in combined)
    histogram, max_row = _histogram(shuffled_rows)

    return AssemblyResult(
        rows=shuffled_rows,
        kept_pairs=shuffled_pairs,
        dropped=dict(sorted(dropped.items())),
        eval_task_count=len(eval_signatures.shingle_sets),
        token_histogram=histogram,
        max_row=max_row,
        distribution=_distribution(shuffled_pairs),
        shuffle_seed=shuffle_seed,
    )


def build_data_card(
    result: AssemblyResult,
    rejection_reasons: dict[str, int],
) -> dict[str, Any]:
    """Build the data card for an assembled dataset."""
    max_row = None
    if result.max_row is not None:
        index = result.max_row["row_index"]
        pair = result.kept_pairs[index]
        max_row = {
            **result.max_row,
            "pair_id": pair.id,
            "seed_id": pair.seed_id,
            "edition": pair.edition,
            "category": pair.category,
            "primary_code": pair.primary_code,
            "target": pair.target,
        }
    return {
        "dataset": "freshrust-compiler-verified-repairs",
        "format": "chat-jsonl",
        "system_prompt": SYSTEM_PROMPT,
        "pair_count": len(result.rows),
        "shuffle_seed": result.shuffle_seed,
        "verification": {
            "toolchain": TOOLCHAIN,
            "edition": "per-pair from seed metadata",
            "deny_lints": list(CURATED_DENY_LINTS),
            "unsafe_code": "forbid",
            "offline": True,
            "throwaway_sandbox": True,
            "allowed_dependencies": list(ALLOWED_DEPENDENCIES),
            "ringbuf_dependency": "path = crate/",
            "compile_timeout_seconds": COMPILE_TIMEOUT_SECONDS,
            "test_timeout_seconds": TEST_TIMEOUT_SECONDS,
        },
        "eval_dedup": {
            "eval_task_count": result.eval_task_count,
            "dropped": result.dropped,
            "method": "exact normalized hash + 4-token shingle Jaccard >= 0.80",
        },
        "token_count_method": "regex lexical-token estimate (not model tokenizer)",
        "token_histogram": result.token_histogram,
        "max_row": max_row,
        "distribution": result.distribution,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
    }
