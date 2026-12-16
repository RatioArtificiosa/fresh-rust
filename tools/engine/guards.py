"""Source guards checked on masked Rust text before trusting a candidate."""

from __future__ import annotations

import re

from tools.engine.masking import mask_non_code

INNER_ALLOW_RE = re.compile(r"#\s*!\s*\[\s*allow\b")
OUTER_ALLOW_RE = re.compile(r"#\s*\[\s*allow\b")
UNFINISHED_MACRO_RE = re.compile(r"\b(?:todo|unimplemented)\s*!\s*\(")


def guard_violations(code: str) -> tuple[str, ...]:
    """Return guard violation labels found in Rust source outside strings/comments.

    Both inner ``#![allow(...)]`` and outer ``#[allow(...)]`` are rejected.
    ``#[expect(...)]`` is permitted because rustc enforces that the expected
    lint fires. Comments, string literals, raw strings, and char literals are
    masked first so text in them cannot trigger a false positive.
    """
    masked, _ = mask_non_code(code)
    found: list[str] = []
    if INNER_ALLOW_RE.search(masked):
        found.append("inner_allow_attribute")
    if OUTER_ALLOW_RE.search(masked):
        found.append("outer_allow_attribute")
    if UNFINISHED_MACRO_RE.search(masked):
        found.append("todo_or_unimplemented_macro")
    return tuple(found)


def guard_clean(code: str) -> bool:
    """Return True when no guard violation is present in code."""
    return not guard_violations(code)
