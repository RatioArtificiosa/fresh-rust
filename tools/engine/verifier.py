"""Target and mutation verification rules for the FreshRust data engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from tools.engine.sandbox import (
    CURATED_DENY_LINTS,
    SandboxInputError,
    compile_candidate,
    run_hidden_tests,
)
from tools.engine.seed_loader import Seed

INNER_ALLOW_RE = re.compile(r"#!\s*\[\s*allow\b")
UNFINISHED_MACRO_RE = re.compile(r"\b(?:todo|unimplemented)\s*!\s*\(")
PUBLIC_ITEM_RE = re.compile(
    r"\bpub\s+(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(fn|struct|enum|trait|type|const|static|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
PUBLIC_USE_RE = re.compile(r"\bpub\s+use\s+([^;]+);")


@dataclass(frozen=True)
class VerificationResult:
    """Result of verifying one target or mutation."""

    ok: bool
    reasons: tuple[str, ...]
    tests_passed: int = 0
    tests_failed: int = 0
    compile_method: str = ""
    diagnostic_text: str = ""
    broken_diagnostic_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "tests_passed": self.tests_passed,
            "tests_failed": self.tests_failed,
            "compile_method": self.compile_method,
            "deny_lints": list(CURATED_DENY_LINTS),
        }


def forbidden_constructs(code: str) -> list[str]:
    """Return forbidden-construct labels found in Rust source."""
    found: list[str] = []
    if INNER_ALLOW_RE.search(code):
        found.append("inner_allow_attribute")
    if UNFINISHED_MACRO_RE.search(code):
        found.append("todo_or_unimplemented_macro")
    return found


def public_api_items(code: str) -> set[str]:
    """Extract public item and re-export identities from Rust source."""
    items = {
        f"{match.group(1)}:{match.group(2)}" for match in PUBLIC_ITEM_RE.finditer(code)
    }
    uses = {
        f"use:{' '.join(match.group(1).split())}"
        for match in PUBLIC_USE_RE.finditer(code)
    }
    return items | uses


def deleted_api_items(target_code: str, mutated_code: str) -> set[str]:
    """Return target public API items missing from a mutation."""
    return public_api_items(target_code) - public_api_items(mutated_code)


def verify_target(seed: Seed) -> VerificationResult:
    """Verify a seed target compiles cleanly and its hidden tests run."""
    reasons: list[str] = []
    for label in forbidden_constructs(seed.code):
        reasons.append(f"target:{label}")
    for label in forbidden_constructs(seed.tests):
        reasons.append(f"tests:{label}")
    if seed.baseline_code:
        for label in forbidden_constructs(seed.baseline_code):
            reasons.append(f"baseline:{label}")
    if seed.broken_code:
        for label in forbidden_constructs(seed.broken_code):
            reasons.append(f"broken:{label}")
    if reasons:
        return VerificationResult(False, tuple(reasons))

    use_cargo = seed.use_cargo

    try:
        compile_result = compile_candidate(
            seed.code, seed.edition, seed.uses_ringbuf, force_cargo=use_cargo
        )
    except SandboxInputError as exc:
        return VerificationResult(
            False, ("target:sandbox_limit",), diagnostic_text=str(exc)
        )

    if not compile_result.success:
        reasons.append("target_compile_failed")
        return VerificationResult(
            False,
            tuple(reasons),
            compile_method=compile_result.method,
            diagnostic_text=compile_result.diagnostic_text,
        )

    try:
        test_result = run_hidden_tests(
            seed.code,
            seed.tests,
            seed.edition,
            seed.uses_ringbuf,
            force_cargo=use_cargo,
        )
    except SandboxInputError as exc:
        return VerificationResult(
            False,
            ("tests:sandbox_limit",),
            compile_method=compile_result.method,
            diagnostic_text=str(exc),
        )

    if test_result.timed_out:
        reasons.append("hidden_tests_timeout")
    if not test_result.ok:
        if test_result.passed == 0 and test_result.failed == 0:
            reasons.append("hidden_tests_not_run")
        else:
            reasons.append("hidden_tests_failed")
    if test_result.passed < 1:
        reasons.append("no_tests_executed")

    if seed.baseline_code:
        try:
            baseline_result = run_hidden_tests(
                seed.baseline_code,
                seed.tests,
                seed.edition,
                "ringbuf::" in seed.baseline_code or seed.uses_ringbuf,
                force_cargo=use_cargo,
            )
        except SandboxInputError:
            reasons.append("baseline_hidden_tests_not_run")
            baseline_result = None
        if baseline_result is not None:
            if baseline_result.timed_out:
                reasons.append("baseline_hidden_tests_timeout")
            if baseline_result.passed == 0 and baseline_result.failed == 0:
                reasons.append("baseline_hidden_tests_not_run")
            elif baseline_result.failed > 0 or baseline_result.returncode != 0:
                reasons.append("baseline_hidden_tests_failed")
            if baseline_result.passed < 1:
                reasons.append("baseline_no_tests_executed")

    broken_diagnostic_text = ""
    if seed.broken_code:
        try:
            broken_result = compile_candidate(
                seed.broken_code,
                seed.edition,
                "ringbuf::" in seed.broken_code or seed.uses_ringbuf,
                force_cargo=use_cargo,
            )
        except SandboxInputError as exc:
            return VerificationResult(
                False,
                tuple(dict.fromkeys(reasons + ["broken_code:sandbox_limit"])),
                tests_passed=test_result.passed,
                tests_failed=test_result.failed,
                compile_method=compile_result.method,
                diagnostic_text=test_result.output,
                broken_diagnostic_text=str(exc),
            )
        broken_diagnostic_text = broken_result.diagnostic_text
        if broken_result.success:
            reasons.append("broken_code_compiles")
        else:
            error_count = sum(
                1
                for diagnostic in broken_result.diagnostics
                if diagnostic.level == "error"
                and not diagnostic.message.startswith("aborting due to")
            )
            if error_count < 2:
                reasons.append("broken_code_not_multi_error")

    return VerificationResult(
        ok=not reasons,
        reasons=tuple(dict.fromkeys(reasons)),
        tests_passed=test_result.passed,
        tests_failed=test_result.failed,
        compile_method=compile_result.method,
        diagnostic_text=test_result.output,
        broken_diagnostic_text=broken_diagnostic_text,
    )


def verify_mutation_integrity(seed: Seed, mutated_code: str) -> list[str]:
    """Check mutation-only constraints that do not require compiling it."""
    reasons: list[str] = []
    for label in forbidden_constructs(mutated_code):
        reasons.append(f"mutation:{label}")
    deleted = deleted_api_items(seed.code, mutated_code)
    if deleted:
        reasons.append(f"api_deleted:{','.join(sorted(deleted))}")
    return reasons
