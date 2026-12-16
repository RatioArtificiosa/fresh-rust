"""Build verified direct chat pairs for seed categories B through H."""

from __future__ import annotations

from tools.engine.assembler import build_assistant_message
from tools.engine.mutator import MutationPair
from tools.engine.pairs import DirectPair
from tools.engine.seed_loader import Seed

DIRECT_CATEGORIES = frozenset({"B", "C", "D", "E", "G", "H"})
AGENT_CATEGORY = "F"

V2_TASK_KINDS = frozenset(
    {
        "v2_macro_impl",
        "v2_fresh_async_const",
        "v2_pin_drop",
        "v2_coherence_math",
        "v2_ringbuf_compose",
    }
)

DEFAULT_NOTES = {
    "generation": "The implementation satisfies the specification using safe, idiomatic edition 2024 Rust.",
    "modern": "The code uses the requested current-Rust feature with safe, idiomatic edition 2024 code.",
    "ringbuf_api": "The implementation uses the documented ringbuf API correctly and handles the full-buffer case.",
    "refactor": "The refactored code preserves behavior while expressing the intent with idiomatic edition 2024 constructs.",
    "tests": "The tests exercise the public API, documented behavior, and edge cases.",
    "docs": "The documentation includes crate and item docs with compiling examples.",
}

RINGBUF_API_NOTE = (
    "Available API from the crate docs: `ringbuf::RingBuf<T, N>` with `new`, "
    "`push` (returns `Result<(), Full<T>>`), `pop`, `len`, `is_empty`, `is_full`, "
    "`const fn capacity`, `iter`, `clear`, and `Default`, plus `ringbuf::Full<T>` "
    "(public field `.0`, `Display`, `core::error::Error`). `N` must be greater than zero."
)


def _display(text: str, seed: Seed) -> str:
    label = seed.crate_label or "candidate"
    if label == "candidate":
        return text
    return text.replace("candidate::", f"{label}::")


def _crate_label(seed: Seed) -> str:
    return seed.crate_label or "candidate"


def _require_spec(seed: Seed) -> str:
    if not seed.spec.strip():
        raise ValueError("missing_spec")
    return seed.spec.strip()


def _notes(seed: Seed, kind: str) -> str:
    notes = seed.notes.strip()
    if notes:
        return notes
    return DEFAULT_NOTES.get(kind, "The code compiles and passes its tests.")


def _kind_for(seed: Seed) -> str:
    if seed.category == "B":
        return "generation"
    if seed.category == "C":
        return "modern"
    if seed.category == "D":
        return "ringbuf_api"
    if seed.category == "E":
        return "refactor"
    if seed.category == "G":
        return "honesty"
    if seed.category == "H":
        return seed.task_kind or "tests"
    raise ValueError(f"unsupported_direct_category:{seed.category}")


def _generation_messages(seed: Seed, spec: str) -> tuple[str, str]:
    user = (
        "Write Rust code that satisfies this specification.\n\n"
        "Edition: 2024 (stable toolchain, standard library only, no unsafe code).\n\n"
        f"Specification:\n{spec}\n\n"
        "Return the complete implementation in one ```rust block, then explain briefly."
    )
    assistant = f"```rust\n{seed.code.strip()}\n```\n\n{_notes(seed, 'generation')}"
    return user, assistant


def _modern_messages(seed: Seed, spec: str) -> tuple[str, str]:
    if seed.baseline_code.strip():
        user = (
            "Modernize the following Rust code for current Rust "
            "(edition 2024, stable toolchain, standard library only, no unsafe code).\n\n"
            f"Requirements:\n{spec}\n\n"
            "Existing code:\n```rust\n"
            f"{_display(seed.baseline_code.strip(), seed)}\n"
            "```\n\n"
            "Return the complete updated code in one ```rust block, then explain briefly."
        )
    else:
        user = (
            "Write idiomatic, current Rust (edition 2024, stable toolchain, "
            "standard library only, no unsafe code) for this task.\n\n"
            f"Requirements:\n{spec}\n\n"
            "Return the complete code in one ```rust block, then explain briefly."
        )
    assistant = (
        f"```rust\n{_display(seed.code.strip(), seed)}\n```\n\n{_notes(seed, 'modern')}"
    )
    return user, assistant


def _ringbuf_messages(seed: Seed, spec: str) -> tuple[str, str]:
    user = (
        "Use the `ringbuf` crate to implement the following task in Rust "
        "(edition 2024, stable, no unsafe code).\n\n"
        f"{RINGBUF_API_NOTE}\n\n"
        f"Task:\n{spec}\n\n"
        "Return the complete implementation in one ```rust block, then explain briefly."
    )
    assistant = (
        "```rust\n"
        f"{_display(seed.code.strip(), seed)}\n"
        "```\n\n"
        f"{_notes(seed, 'ringbuf_api')}"
    )
    return user, assistant


def _refactor_messages(seed: Seed, spec: str) -> tuple[str, str]:
    if not seed.baseline_code.strip():
        raise ValueError("missing_baseline_code")
    user = (
        "Refactor the following working Rust code to be more idiomatic "
        "(edition 2024, stable toolchain, standard library only, no unsafe code). "
        "Preserve the public API and behavior.\n\n"
        f"Goal:\n{spec}\n\n"
        "Current code:\n```rust\n"
        f"{_display(seed.baseline_code.strip(), seed)}\n"
        "```\n\n"
        "Return the refactored code in one ```rust block, then explain what changed."
    )
    assistant = (
        "```rust\n"
        f"{_display(seed.code.strip(), seed)}\n"
        "```\n\n"
        f"{_notes(seed, 'refactor')}"
    )
    return user, assistant


def _honesty_messages(seed: Seed, spec: str) -> tuple[str, str]:
    notes = seed.notes.strip()
    if not notes:
        raise ValueError("missing_notes")
    code = _display(seed.code.strip(), seed)
    user = (
        "This Rust code fails to compile. Fix it.\n\n"
        "Edition: 2024\n\n"
        "Code:\n```rust\n"
        f"{code}\n"
        "```\n\n"
        "Compiler output:\n```text\n"
        f"{spec}\n"
        "```"
    )
    assistant = (
        f"This compiles — {notes.rstrip('.')}.\n\n"
        "```rust\n"
        f"{code}\n"
        "```\n\n"
        "No changes are required: the reported diagnostic does not occur when this "
        "code is compiled with Rust 1.100.1 in edition 2024."
    )
    return user, assistant


def _tests_messages(seed: Seed, spec: str) -> tuple[str, str]:
    label = _crate_label(seed)
    user = (
        "Write integration tests for the following library crate.\n\n"
        f"The crate is named `{label}`; integration tests import public items with "
        f"`use {label}::...`. Use only the standard library and edition 2024.\n\n"
        f"Task: {spec}\n\n"
        "Library code:\n```rust\n"
        f"{_display(seed.code.strip(), seed)}\n"
        "```\n\n"
        "Cover the documented behavior and edge cases. Return the tests in one "
        "```rust block, then explain briefly."
    )
    assistant = (
        f"```rust\n{_display(seed.tests.strip(), seed)}\n```\n\n{_notes(seed, 'tests')}"
    )
    return user, assistant


def _docs_messages(seed: Seed, spec: str) -> tuple[str, str]:
    if not seed.baseline_code.strip():
        raise ValueError("missing_baseline_code")
    label = _crate_label(seed)
    user = (
        "Add rustdoc documentation with compiling examples to the following Rust "
        "code (edition 2024, stable, standard library only, no unsafe code).\n\n"
        "Use `//!` for crate-level documentation and `///` with fenced code blocks "
        "for public items. Examples must compile and pass as doctests; the crate is "
        f"named `{label}`.\n\n"
        f"Task: {spec}\n\n"
        "Code:\n```rust\n"
        f"{_display(seed.baseline_code.strip(), seed)}\n"
        "```\n\n"
        "Return the documented code in one ```rust block."
    )
    assistant = (
        f"```rust\n{_display(seed.code.strip(), seed)}\n```\n\n{_notes(seed, 'docs')}"
    )
    return user, assistant


def _multi_error_messages(seed: Seed, broken_diagnostic_text: str) -> tuple[str, str]:
    notes = seed.notes.strip()
    if not notes:
        raise ValueError("missing_notes")
    broken = _display(seed.broken_code.strip(), seed)
    fixed = _display(seed.code.strip(), seed)
    diagnostic = broken_diagnostic_text.strip()
    if seed.category == "F":
        request = seed.spec.strip() or "Implement the requested Rust functions."
        user = (
            "Agent transcript:\n\n"
            "User request:\n"
            f"{request}\n\n"
            "Assistant wrote:\n```rust\n"
            f"{broken}\n"
            "```\n\n"
            "Compiler output:\n```text\n"
            f"{diagnostic}\n"
            "```\n\n"
            "Continue the session: diagnose every error and repair the code. "
            "Preserve the public API and do not use unsafe code."
        )
    else:
        user = (
            "This Rust code fails to compile with multiple errors. Fix all of them.\n\n"
            "Edition: 2024\n\n"
            f"Specification:\n{seed.spec.strip()}\n\n"
            "Broken code:\n```rust\n"
            f"{broken}\n"
            "```\n\n"
            "Compiler output:\n```text\n"
            f"{diagnostic}\n"
            "```\n\n"
            "Return the corrected code in one ```rust block, then explain each fix briefly."
        )
    assistant = f"```rust\n{fixed}\n```\n\n{notes}"
    return user, assistant


def build_multi_error_pair(seed: Seed, broken_diagnostic_text: str) -> DirectPair:
    """Render one verified multi-error repair pair from a seed."""
    if not seed.broken_code.strip():
        raise ValueError("missing_broken_code")
    if not seed.spec.strip():
        raise ValueError("missing_spec")
    user, assistant = _multi_error_messages(seed, broken_diagnostic_text)
    kind = "agent_multi_error" if seed.category == "F" else "multi_error"
    return DirectPair(
        id=f"{seed.id}::multi",
        seed_id=seed.id,
        edition=seed.edition,
        category=seed.category,
        source=seed.source,
        license=seed.license,
        kind=kind,
        user_message=user,
        assistant_message=assistant,
        mutated_code=seed.broken_code,
        target_code=seed.code,
    )


def build_v2_pair(seed: Seed) -> DirectPair:
    """Render one verified v2 generation pair with a v2 task kind."""
    if not seed.spec.strip():
        raise ValueError("missing_spec")
    kind = seed.task_kind
    if kind not in V2_TASK_KINDS:
        raise ValueError(f"unsupported_v2_kind:{kind}")
    if kind == "v2_ringbuf_compose":
        user, assistant = _ringbuf_messages(seed, seed.spec.strip())
    else:
        notes = seed.notes.strip() or (
            "The implementation satisfies the specification using safe, idiomatic "
            "edition 2024 Rust."
        )
        user = (
            "Write Rust code that satisfies this specification.\n\n"
            "Edition: 2024 (stable toolchain, standard library only, no unsafe code).\n\n"
            f"Specification:\n{seed.spec.strip()}\n\n"
            "Return the complete implementation in one ```rust block, then explain briefly."
        )
        assistant = f"```rust\n{_display(seed.code.strip(), seed)}\n```\n\n{notes}"
    return DirectPair(
        id=f"{seed.id}::direct",
        seed_id=seed.id,
        edition=seed.edition,
        category=seed.category,
        source=seed.source,
        license=seed.license,
        kind=kind,
        user_message=user,
        assistant_message=assistant,
        mutated_code=seed.baseline_code or seed.code,
        target_code=seed.code,
    )


def build_direct_pair(seed: Seed) -> DirectPair:
    """Render one verified direct pair for a B, C, D, E, G, or H seed."""
    kind = _kind_for(seed)
    spec = _require_spec(seed)

    if kind == "generation":
        user, assistant = _generation_messages(seed, spec)
        context_code = seed.code
        target_code = seed.code
    elif kind == "modern":
        user, assistant = _modern_messages(seed, spec)
        context_code = seed.baseline_code or seed.code
        target_code = seed.code
    elif kind == "ringbuf_api":
        user, assistant = _ringbuf_messages(seed, spec)
        context_code = seed.code
        target_code = seed.code
    elif kind == "refactor":
        user, assistant = _refactor_messages(seed, spec)
        context_code = seed.baseline_code
        target_code = seed.code
    elif kind == "honesty":
        user, assistant = _honesty_messages(seed, spec)
        context_code = seed.code
        target_code = seed.code
    elif kind == "tests":
        user, assistant = _tests_messages(seed, spec)
        context_code = seed.code
        target_code = seed.tests
    elif kind == "docs":
        user, assistant = _docs_messages(seed, spec)
        context_code = seed.baseline_code
        target_code = seed.code
    else:  # pragma: no cover - _kind_for rejects unknown kinds
        raise ValueError(f"unsupported_kind:{kind}")

    return DirectPair(
        id=f"{seed.id}::direct",
        seed_id=seed.id,
        edition=seed.edition,
        category=seed.category,
        source=seed.source,
        license=seed.license,
        kind=kind,
        user_message=user,
        assistant_message=assistant,
        mutated_code=context_code,
        target_code=target_code,
    )


def agent_pair_from_mutation(pair: MutationPair, seed: Seed) -> DirectPair:
    """Render a mutation pair as an agent-shaped repair transcript."""
    request = seed.spec.strip() or "Implement the requested Rust function."
    user = (
        "Agent transcript:\n\n"
        "User request:\n"
        f"{request}\n\n"
        "Assistant wrote:\n```rust\n"
        f"{pair.mutated_code.strip()}\n"
        "```\n\n"
        "Compiler output:\n```text\n"
        f"{pair.diagnostic_text.strip()}\n"
        "```\n\n"
        "Continue the session: diagnose the error and repair the code. Preserve "
        "the public API and do not use unsafe code."
    )
    return DirectPair(
        id=f"{seed.id}::agent::{pair.operator}",
        seed_id=seed.id,
        edition=seed.edition,
        category=seed.category,
        source=seed.source,
        license=seed.license,
        kind="agent_repair",
        user_message=user,
        assistant_message=build_assistant_message(pair),
        mutated_code=pair.mutated_code,
        target_code=pair.target_code,
    )
