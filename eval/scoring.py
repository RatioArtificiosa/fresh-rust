"""Shared guarded scoring for FreshRust sealed evaluation predictions.

Primary pass metric: hidden tests passed >= 1, zero failed, and source guards
clean. Secondary metrics: compile_pass (full build, not --emit=metadata) and
lint_clean (curated deny lints clean).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine.guards import guard_violations
from tools.engine.sandbox import (
    CURATED_DENY_LINTS,
    TOOLCHAIN,
    SandboxInputError,
    sandbox_env,
)

SANDBOX_TIMEOUT_SECONDS = 30
TEST_RESULT_RE = re.compile(
    r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;"
)
CORE_CARGO_TOML = """[package]
name = "candidate"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]

[lints.rust]
unsafe_code = "forbid"
missing_docs = "allow"
"""
RUSTC_LINT_FLAGS = {
    "warnings": "-D",
    "unused": "-D",
    "unused_must_use": "-D",
    "unreachable_code": "-D",
    "deprecated": "-D",
}


def sandbox_run(
    args: list[str],
    cwd: Path,
    timeout: int = SANDBOX_TIMEOUT_SECONDS,
) -> tuple[int | None, bool, str, str]:
    """Run a sandbox command with the allowlisted environment only."""
    try:
        completed = subprocess.run(
            args,
            cwd=cwd,
            env=sandbox_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return None, True, stdout[-12000:], stderr[-12000:]
    return (
        completed.returncode,
        False,
        completed.stdout[-12000:],
        completed.stderr[-12000:],
    )


def install_scrubbed_runner(verify_module: Any) -> None:
    """Route a sealed verify module's subprocess runner through sandbox_run.

    The sealed verify modules are frozen artifacts (their hashes are part of
    the sealed manifest), so their module-level ``_run`` is replaced in memory
    instead of editing the sealed files.
    """
    verify_module._run = sandbox_run


def load_verify_module(path: Path, name: str) -> Any:
    """Load a sealed verify module and install the scrubbed runner."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    install_scrubbed_runner(module)
    return module


def _parse_test_counts(output: str) -> tuple[int, int, int]:
    passed = failed = ignored = 0
    for match in TEST_RESULT_RE.finditer(output):
        passed += int(match.group(2))
        failed += int(match.group(3))
        ignored += int(match.group(4))
    return passed, failed, ignored


def _core_cargo_toml(*, deny_lints: bool) -> str:
    if not deny_lints:
        return CORE_CARGO_TOML
    lint_lines = "\n".join(f'{lint} = "deny"' for lint in CURATED_DENY_LINTS)
    return CORE_CARGO_TOML.replace(
        'missing_docs = "allow"\n',
        f'missing_docs = "allow"\n{lint_lines}\n',
    )


def _core_build(code: str, *, deny_lints: bool) -> bool:
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-core-build-"))
    try:
        (sandbox / "Cargo.toml").write_text(
            _core_cargo_toml(deny_lints=deny_lints),
            encoding="utf-8",
            newline="\n",
        )
        (sandbox / "src").mkdir()
        (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
        returncode, timed_out, _stdout, _stderr = sandbox_run(
            ["cargo", "build", "--offline", "--quiet"], sandbox
        )
        return returncode == 0 and not timed_out
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def score_core(task: dict[str, Any], code: str) -> dict[str, Any]:
    """Score one Eval-Core prediction with guards and secondary metrics."""
    violations = guard_violations(code)
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-baseline-"))
    try:
        (sandbox / "Cargo.toml").write_text(
            CORE_CARGO_TOML, encoding="utf-8", newline="\n"
        )
        (sandbox / "src").mkdir()
        (sandbox / "tests").mkdir()
        (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
        hidden_tests = (
            "#![forbid(unsafe_code)]\n\nuse candidate::*;\n\n" + task["hidden_tests"]
        )
        (sandbox / "tests" / "hidden.rs").write_text(
            hidden_tests, encoding="utf-8", newline="\n"
        )
        returncode, timed_out, stdout, stderr = sandbox_run(
            ["cargo", "test", "--offline", "--quiet"], sandbox
        )
        output = stdout + stderr
        passed, failed, _ignored = _parse_test_counts(output)
        tests_ran = passed + failed > 0 or "test result:" in output
        primary_tests_ok = (
            returncode == 0 and not timed_out and failed == 0 and passed >= 1
        )
        if tests_ran:
            compile_pass = True
        else:
            compile_pass = _core_build(code, deny_lints=False)
        lint_clean = _core_build(code, deny_lints=True)
        return {
            "passed": primary_tests_ok and not violations,
            "stage": "cargo_test",
            "tests_passed": passed,
            "tests_failed": failed,
            "timed_out": timed_out,
            "output": output[-8000:],
            "guards": {
                "clean": not violations,
                "violations": list(violations),
            },
            "compile_pass": compile_pass,
            "lint_clean": lint_clean,
        }
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def _strip_deny_lints(cargo_toml: str) -> str:
    lines = []
    for line in cargo_toml.splitlines():
        stripped = line.strip()
        if any(stripped == f'{lint} = "deny"' for lint in CURATED_DENY_LINTS):
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def _rustc_lint_args(*, deny_lints: bool) -> list[str]:
    args = ["-F", "unsafe_code"]
    if deny_lints:
        for lint in CURATED_DENY_LINTS:
            args.extend(["-D", lint])
    return args


def _verify_candidate_build(
    task: dict[str, Any],
    code: str,
    verify_module: Any,
    *,
    deny_lints: bool,
) -> bool:
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-metric-build-"))
    try:
        if task["runner"] == "rustc":
            (sandbox / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
            returncode, timed_out, _stdout, _stderr = sandbox_run(
                [
                    "rustc",
                    "--edition",
                    "2024",
                    "--crate-type",
                    "lib",
                    "--crate-name",
                    "candidate",
                    *_rustc_lint_args(deny_lints=deny_lints),
                    "lib.rs",
                    "-o",
                    str(sandbox / "libcandidate.rlib"),
                ],
                sandbox,
            )
            return returncode == 0 and not timed_out
        cargo_toml = verify_module._cargo_toml(task)
        if not deny_lints:
            cargo_toml = _strip_deny_lints(cargo_toml)
        (sandbox / "Cargo.toml").write_text(cargo_toml, encoding="utf-8", newline="\n")
        (sandbox / "src").mkdir()
        (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
        command = ["cargo", "build", "--offline", "--quiet"]
        features = task.get("features", [])
        if features:
            command.extend(["--features", ",".join(features)])
        returncode, timed_out, _stdout, _stderr = sandbox_run(command, sandbox)
        return returncode == 0 and not timed_out
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def score_verify(
    task: dict[str, Any],
    code: str,
    verify_module: Any,
) -> dict[str, Any]:
    """Score one prediction with a sealed verify module plus guards/metrics."""
    install_scrubbed_runner(verify_module)
    violations = guard_violations(code)
    try:
        result = verify_module.run_task(task, {"src/lib.rs": code})
    except SandboxInputError as exc:
        result = {
            "ok": False,
            "stage": "sandbox_limit",
            "timed_out": False,
            "passed": 0,
            "failed": 0,
            "output": str(exc),
        }
    stage = str(result.get("stage", ""))
    passed = int(result.get("passed", 0) or 0)
    failed = int(result.get("failed", 0) or 0)
    if task["runner"] == "rustc":
        if stage in {"compile_tests", "run_tests"}:
            compile_pass = True
            lint_clean = True
        else:
            lint_clean = False
            compile_pass = _verify_candidate_build(
                task, code, verify_module, deny_lints=False
            )
    else:
        if stage == "cargo_test" and passed + failed > 0:
            compile_pass = True
            lint_clean = True
        else:
            lint_clean = _verify_candidate_build(
                task, code, verify_module, deny_lints=True
            )
            compile_pass = (
                True
                if lint_clean
                else _verify_candidate_build(
                    task, code, verify_module, deny_lints=False
                )
            )
    return {
        "passed": bool(result.get("ok")) and not violations,
        "stage": stage,
        "tests_passed": passed,
        "tests_failed": failed,
        "timed_out": bool(result.get("timed_out", False)),
        "output": str(result.get("output", ""))[-8000:],
        "guards": {
            "clean": not violations,
            "violations": list(violations),
        },
        "compile_pass": compile_pass,
        "lint_clean": lint_clean,
    }


def rate_summary(passed: int, total: int) -> dict[str, Any]:
    """Return a count/rate dictionary without confidence intervals."""
    rate = passed / total if total else 0.0
    return {"passed": passed, "total": total, "rate": rate}


__all__ = [
    "CORE_CARGO_TOML",
    "SANDBOX_TIMEOUT_SECONDS",
    "TOOLCHAIN",
    "install_scrubbed_runner",
    "load_verify_module",
    "rate_summary",
    "sandbox_run",
    "score_core",
    "score_verify",
]
