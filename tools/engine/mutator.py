"""Deterministic compiler-error mutations for Rust repair pairs."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from tools.engine.masking import mask_non_code
from tools.engine.sandbox import (
    SandboxInputError,
    compile_candidate,
    primary_diagnostic,
)
from tools.engine.seed_loader import Seed
from tools.engine.verifier import verify_mutation_integrity

TARGET_CODES = (
    "E0308",
    "E0433",
    "E0599",
    "E0277",
    "E0382",
    "E0502/E0499",
    "E0425",
    "E0597/E0515/E0106",
    "E0596",
    "E0507",
    "async_send",
)

ROOT_CAUSES = {
    "E0308": "the expression's type does not match the expected type",
    "E0433": "a path refers to a module or crate that is not in scope",
    "E0599": "the called method does not exist for this type",
    "E0277": "a required trait bound is not satisfied",
    "E0382": "a non-Copy value is used after being moved",
    "E0502": "a mutable borrow conflicts with an existing immutable borrow",
    "E0499": "two mutable borrows overlap",
    "E0425": "an identifier is used without being declared in scope",
    "E0597": "a borrowed value does not live long enough",
    "E0515": "a reference to a local value is returned",
    "E0106": "a reference return type is missing a lifetime",
    "E0596": "a value is mutably borrowed without being declared mutable",
    "E0507": "a value is moved out of a shared reference",
}

INT_LITERAL_RE = re.compile(r"(?<![\w.])(\d+)(?:_[A-Za-z0-9_]+)?")
PATH_RE = re.compile(r"\b(std|core|ringbuf)::")
METHOD_RE = re.compile(r"\.([a-z_][a-z0-9_]*)\s*\(")

# Backward-compatible private alias for existing callers and tests.
_mask_non_code = mask_non_code


INJECTED_SNIPPETS = {
    "E0277": (
        "inject_trait_bound_failure",
        """
#[expect(dead_code)]
fn _freshrust_trait_bound_check() {
    fn require_copy<T: Copy>(_: T) {}
    require_copy(String::from("x"));
}
""",
    ),
    "E0382": (
        "inject_use_after_move",
        """
#[expect(dead_code)]
fn _freshrust_use_after_move_check() {
    let value = String::from("x");
    let _moved = value;
    let _again = value;
}
""",
    ),
    "E0502/E0499": (
        "inject_borrow_conflict",
        """
#[expect(dead_code)]
fn _freshrust_borrow_conflict_check() {
    let mut values = vec![1_u8];
    let shared = &values;
    let exclusive = &mut values;
    let _ = (shared, exclusive);
}
""",
    ),
    "E0425": (
        "inject_undefined_value",
        """
#[expect(dead_code)]
fn _freshrust_undefined_value_check() {
    let _ = freshrust_undefined_value;
}
""",
    ),
    "E0597/E0515/E0106": (
        "inject_local_reference_return",
        """
#[expect(dead_code)]
fn _freshrust_local_reference_check() -> &'static str {
    let value = String::from("x");
    &value
}
""",
    ),
    "E0596": (
        "inject_immutable_mut_borrow",
        """
#[expect(dead_code)]
fn _freshrust_immutable_mut_borrow_check() {
    let value = 1_u8;
    let _ = &mut value;
}
""",
    ),
    "E0507": (
        "inject_move_out_of_reference",
        """
#[expect(dead_code)]
fn _freshrust_move_out_of_reference_check(value: &String) -> String {
    *value
}
""",
    ),
}

SECOND_INJECTIONS = {
    "E0502/E0499": (
        "inject_two_mutable_borrows",
        """
#[expect(dead_code)]
fn _freshrust_two_mutable_borrows_check() {
    let mut values = vec![1_u8];
    let first = &mut values;
    let second = &mut values;
    let _ = (first, second);
}
""",
    ),
    "E0597/E0515/E0106": (
        "inject_missing_lifetime",
        """
#[expect(dead_code)]
fn _freshrust_missing_lifetime_check(a: &str, b: &str) -> &str {
    if a.len() > b.len() { a } else { b }
}
""",
    ),
}

ASYNC_SEND_SNIPPET = """
#[expect(dead_code)]
fn _freshrust_async_send_check() {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    struct Ready;

    impl Future for Ready {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }

    fn require_send<T: Send>(_: T) {}

    async fn work() {
        let guard = std::rc::Rc::new(0_u8);
        Ready.await;
        let _ = &guard;
    }

    require_send(work());
}
"""


@dataclass(frozen=True)
class MutationCandidate:
    operator: str
    target: str
    code: str


@dataclass(frozen=True)
class MutationPair:
    id: str
    seed_id: str
    edition: str
    category: str
    source: str
    license: str
    operator: str
    target: str
    primary_code: str
    primary_message: str
    root_cause: str
    mutated_code: str
    target_code: str
    diagnostic_json: tuple[dict[str, Any], ...]
    diagnostic_text: str


@dataclass(frozen=True)
class MutationRejection:
    seed_id: str
    operator: str
    target: str
    reason: str
    primary_code: str | None = None


@dataclass(frozen=True)
class MutationReport:
    pairs: tuple[MutationPair, ...]
    rejections: tuple[MutationRejection, ...]
    attempted: int

    def to_dict(self) -> dict[str, Any]:
        reasons = Counter(item.reason for item in self.rejections)
        codes = Counter(pair.primary_code for pair in self.pairs)
        targets = Counter(pair.target for pair in self.pairs)
        return {
            "attempted": self.attempted,
            "accepted": len(self.pairs),
            "rejected": len(self.rejections),
            "rejection_reasons": dict(sorted(reasons.items())),
            "by_primary_code": dict(sorted(codes.items())),
            "by_target": dict(sorted(targets.items())),
        }


def _append_private(code: str, snippet: str) -> str:
    return code.rstrip() + "\n\n" + snippet.strip() + "\n"


def _literal_candidates(code: str) -> list[MutationCandidate]:
    masked, string_spans = mask_non_code(code)
    candidates: list[MutationCandidate] = []
    for index, match in enumerate(INT_LITERAL_RE.finditer(masked)):
        if index >= 4:
            break
        mutated = code[: match.start()] + "false" + code[match.end() :]
        candidates.append(MutationCandidate("int_literal_to_bool", "E0308", mutated))
    for index, (start, end) in enumerate(string_spans[:2]):
        mutated = code[:start] + "0" + code[end:]
        candidates.append(MutationCandidate("string_literal_to_int", "E0308", mutated))
    return candidates


def _path_candidates(code: str) -> list[MutationCandidate]:
    masked, _ = mask_non_code(code)
    candidates: list[MutationCandidate] = []
    replacements = {"std": "stx", "core": "corx", "ringbuf": "ringbux"}
    for index, match in enumerate(PATH_RE.finditer(masked)):
        if index >= 2:
            break
        replacement = replacements[match.group(1)]
        mutated = code[: match.start()] + replacement + "::" + code[match.end() :]
        candidates.append(MutationCandidate("break_path", "E0433", mutated))
    return candidates


def _method_candidates(code: str) -> list[MutationCandidate]:
    masked, _ = mask_non_code(code)
    candidates: list[MutationCandidate] = []
    for index, match in enumerate(METHOD_RE.finditer(masked)):
        if index >= 4:
            break
        method = match.group(1)
        start = match.start(1)
        end = match.end(1)
        mutated = code[:start] + method + "x" + code[end:]
        candidates.append(MutationCandidate("misspell_method", "E0599", mutated))
    return candidates


def _injection_candidates(seed: Seed) -> list[MutationCandidate]:
    candidates: list[MutationCandidate] = []
    for target, (operator, snippet) in INJECTED_SNIPPETS.items():
        candidates.append(
            MutationCandidate(operator, target, _append_private(seed.code, snippet))
        )
    for target, (operator, snippet) in SECOND_INJECTIONS.items():
        candidates.append(
            MutationCandidate(operator, target, _append_private(seed.code, snippet))
        )
    if int(seed.edition) >= 2018:
        candidates.append(
            MutationCandidate(
                "inject_async_send_failure",
                "async_send",
                _append_private(seed.code, ASYNC_SEND_SNIPPET),
            )
        )
    return candidates


def generate_candidates(seed: Seed) -> list[MutationCandidate]:
    """Generate deterministic mutation candidates in stable order."""
    return [
        *_literal_candidates(seed.code),
        *_path_candidates(seed.code),
        *_method_candidates(seed.code),
        *_injection_candidates(seed),
    ]


def _matches_target(target: str, code: str, message: str) -> bool:
    if target == "E0502/E0499":
        return code in {"E0502", "E0499"}
    if target == "E0597/E0515/E0106":
        return code in {"E0597", "E0515", "E0106"}
    if target == "async_send":
        lowered = message.lower()
        return code in {"", "E0277"} and (
            "cannot be sent between threads safely" in lowered
            or "future cannot be sent" in lowered
        )
    return code == target


def root_cause_line(target: str, primary_code: str, message: str) -> str:
    """Return the one-line root cause used in assistant targets."""
    if target == "async_send":
        return "the async future holds a non-Send value across an await"
    return ROOT_CAUSES.get(
        primary_code, message.splitlines()[0] if message else primary_code
    )


def mutate_seed(seed: Seed) -> MutationReport:
    """Compile every deterministic mutation and keep only matching rejections."""
    pairs: list[MutationPair] = []
    rejections: list[MutationRejection] = []
    seen_codes: set[str] = set()
    attempted = 0
    allowed = set(seed.mutations) if seed.mutations is not None else None

    for index, candidate in enumerate(generate_candidates(seed)):
        if allowed is not None and candidate.operator not in allowed:
            continue
        attempted += 1
        digest = hashlib.sha256(candidate.code.encode("utf-8")).hexdigest()
        if digest in seen_codes:
            rejections.append(
                MutationRejection(
                    seed.id, candidate.operator, candidate.target, "duplicate_candidate"
                )
            )
            continue
        seen_codes.add(digest)

        try:
            compile_result = compile_candidate(
                candidate.code, seed.edition, seed.uses_ringbuf
            )
        except SandboxInputError as exc:
            rejections.append(
                MutationRejection(
                    seed.id,
                    candidate.operator,
                    candidate.target,
                    f"sandbox_limit:{exc}",
                )
            )
            continue

        if compile_result.success:
            rejections.append(
                MutationRejection(
                    seed.id,
                    candidate.operator,
                    candidate.target,
                    "compiled_successfully",
                )
            )
            continue

        primary = primary_diagnostic(compile_result)
        if primary is None:
            rejections.append(
                MutationRejection(
                    seed.id,
                    candidate.operator,
                    candidate.target,
                    "no_coded_diagnostic",
                )
            )
            continue

        if candidate.target == "async_send":
            if not _matches_target(
                candidate.target, primary.code or "", primary.message
            ):
                rejections.append(
                    MutationRejection(
                        seed.id,
                        candidate.operator,
                        candidate.target,
                        "wrong_error_code",
                        primary.code or "async_send",
                    )
                )
                continue
            primary_code = "async_send"
        else:
            if primary.code is None:
                rejections.append(
                    MutationRejection(
                        seed.id,
                        candidate.operator,
                        candidate.target,
                        "no_coded_diagnostic",
                    )
                )
                continue
            if not _matches_target(candidate.target, primary.code, primary.message):
                rejections.append(
                    MutationRejection(
                        seed.id,
                        candidate.operator,
                        candidate.target,
                        "wrong_error_code",
                        primary.code,
                    )
                )
                continue
            primary_code = primary.code

        integrity = verify_mutation_integrity(seed, candidate.code)
        if integrity:
            rejections.append(
                MutationRejection(
                    seed.id,
                    candidate.operator,
                    candidate.target,
                    "verification:" + ";".join(integrity),
                    primary_code,
                )
            )
            continue

        pair = MutationPair(
            id=f"{seed.id}::{candidate.operator}::{index:02d}",
            seed_id=seed.id,
            edition=seed.edition,
            category=seed.category,
            source=seed.source,
            license=seed.license,
            operator=candidate.operator,
            target=candidate.target,
            primary_code=primary_code,
            primary_message=primary.message,
            root_cause=root_cause_line(candidate.target, primary_code, primary.message),
            mutated_code=candidate.code,
            target_code=seed.code,
            diagnostic_json=tuple(d.raw for d in compile_result.diagnostics),
            diagnostic_text=compile_result.diagnostic_text,
        )
        pairs.append(pair)

    return MutationReport(tuple(pairs), tuple(rejections), attempted)
