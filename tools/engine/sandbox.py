"""Throwaway, offline Rust compilation and test sandboxes."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE_DIR = REPO_ROOT / "crate"
TOOLCHAIN = "1.100.1"
SANDBOX_ENV_ALLOWLIST = (
    "SYSTEMROOT",
    "WINDIR",
    "SystemDrive",
    "COMSPEC",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "RUSTUP_HOME",
    "CARGO_HOME",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)
CURATED_DENY_LINTS = (
    "warnings",
    "unused",
    "unused_must_use",
    "unreachable_code",
    "deprecated",
)
MAX_SOURCE_BYTES = 256 * 1024
MAX_CAPTURED_CHARS = 64_000
COMPILE_TIMEOUT_SECONDS = 30
TEST_TIMEOUT_SECONDS = 30
ALLOWED_DEPENDENCIES = ("ringbuf",)
TEST_RESULT_RE = re.compile(
    r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;"
)


@dataclass(frozen=True)
class Diagnostic:
    """One real rustc diagnostic parsed from JSON output."""

    code: str | None
    level: str
    message: str
    rendered: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class CompileResult:
    """Result of compiling candidate Rust source."""

    success: bool
    returncode: int | None
    timed_out: bool
    diagnostics: tuple[Diagnostic, ...]
    diagnostic_text: str
    method: str
    stderr: str


@dataclass(frozen=True)
class TestResult:
    """Result of compiling and running hidden tests."""

    ok: bool
    passed: int
    failed: int
    ignored: int
    timed_out: bool
    returncode: int | None
    output: str
    method: str


class SandboxInputError(ValueError):
    """Raised when input exceeds a sandbox limit."""


def _truncate(text: str) -> str:
    if len(text) <= MAX_CAPTURED_CHARS:
        return text
    return text[:MAX_CAPTURED_CHARS] + "\n... [truncated]"


def sandbox_env() -> dict[str, str]:
    """Return the minimal allowlisted environment for sandbox subprocesses.

    Never copy os.environ: API keys and other parent secrets must not reach
    model-generated code or the test binaries it builds.
    """
    allowed = {name.upper() for name in SANDBOX_ENV_ALLOWLIST}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env["RUSTUP_TOOLCHAIN"] = TOOLCHAIN
    env["CARGO_NET_OFFLINE"] = "true"
    return env


def _run(
    args: list[str],
    cwd: Path,
    timeout_seconds: int,
) -> tuple[int | None, bool, str, str]:
    env = sandbox_env()
    try:
        completed = subprocess.run(
            args,
            cwd=cwd,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return None, True, _truncate(stdout), _truncate(stderr)
    return (
        completed.returncode,
        False,
        _truncate(completed.stdout),
        _truncate(completed.stderr),
    )


def _check_size(code: str, label: str) -> None:
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise SandboxInputError(f"{label} exceeds {MAX_SOURCE_BYTES} bytes")


def _to_diagnostic(raw: dict[str, Any]) -> Diagnostic:
    code_obj = raw.get("code")
    code = code_obj.get("code") if isinstance(code_obj, dict) else None
    return Diagnostic(
        code=code,
        level=str(raw.get("level", "")),
        message=str(raw.get("message", "")),
        rendered=str(raw.get("rendered", "")),
        raw=raw,
    )


def _parse_rustc_json(stderr: str) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    for line in stderr.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "level" in obj and "message" in obj:
            diagnostics.append(_to_diagnostic(obj))
    return diagnostics


def _parse_cargo_json(stdout: str) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("reason") != "compiler-message":
            continue
        message = obj.get("message")
        if isinstance(message, dict) and "level" in message and "message" in message:
            diagnostics.append(_to_diagnostic(message))
    return diagnostics


def _diagnostic_text(diagnostics: list[Diagnostic], fallback: str) -> str:
    rendered = "\n".join(d.rendered.rstrip() for d in diagnostics if d.rendered.strip())
    return rendered if rendered else fallback


def primary_diagnostic(result: CompileResult) -> Diagnostic | None:
    """Return the primary error diagnostic, preferring a coded primary span."""
    errors = [d for d in result.diagnostics if d.level == "error"]
    for diagnostic in errors:
        spans = diagnostic.raw.get("spans", [])
        if diagnostic.code and any(span.get("is_primary") for span in spans):
            return diagnostic
    for diagnostic in errors:
        if diagnostic.code:
            return diagnostic
    return errors[0] if errors else None


def _rustc_lint_args() -> list[str]:
    args = ["-F", "unsafe_code"]
    for lint in CURATED_DENY_LINTS:
        args.extend(["-D", lint])
    return args


def _cargo_toml(edition: str) -> str:
    lint_lines = "\n".join(f'{lint} = "deny"' for lint in CURATED_DENY_LINTS)
    return (
        "[package]\n"
        'name = "candidate"\n'
        'version = "0.0.0"\n'
        f'edition = "{edition}"\n'
        "publish = false\n\n"
        "[dependencies]\n"
        f'ringbuf = {{ path = "{CRATE_DIR.as_posix()}" }}\n\n'
        "[lints.rust]\n"
        'unsafe_code = "forbid"\n'
        f"{lint_lines}\n"
    )


def _compile_rustc(code: str, edition: str, sandbox: Path) -> CompileResult:
    source = sandbox / "lib.rs"
    source.write_text(code, encoding="utf-8", newline="\n")
    command = [
        "rustc",
        "--edition",
        edition,
        "--crate-type",
        "lib",
        "--crate-name",
        "candidate",
        "--error-format=json",
        "--emit=metadata",
        *_rustc_lint_args(),
        str(source),
        "-o",
        str(sandbox / "candidate.rmeta"),
    ]
    returncode, timed_out, _stdout, stderr = _run(
        command, sandbox, COMPILE_TIMEOUT_SECONDS
    )
    diagnostics = _parse_rustc_json(stderr)
    return CompileResult(
        success=returncode == 0 and not timed_out,
        returncode=returncode,
        timed_out=timed_out,
        diagnostics=tuple(diagnostics),
        diagnostic_text=_diagnostic_text(diagnostics, stderr),
        method="rustc_direct",
        stderr=stderr,
    )


def _compile_cargo(code: str, edition: str, sandbox: Path) -> CompileResult:
    (sandbox / "Cargo.toml").write_text(
        _cargo_toml(edition), encoding="utf-8", newline="\n"
    )
    (sandbox / "src").mkdir()
    (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
    command = [
        "cargo",
        "check",
        "--offline",
        "--quiet",
        "--message-format=json",
    ]
    returncode, timed_out, stdout, stderr = _run(
        command, sandbox, COMPILE_TIMEOUT_SECONDS
    )
    diagnostics = _parse_cargo_json(stdout)
    return CompileResult(
        success=returncode == 0 and not timed_out,
        returncode=returncode,
        timed_out=timed_out,
        diagnostics=tuple(diagnostics),
        diagnostic_text=_diagnostic_text(diagnostics, stderr or stdout),
        method="cargo_ringbuf_template",
        stderr=stderr,
    )


def compile_candidate(
    code: str,
    edition: str,
    uses_ringbuf: bool = False,
    force_cargo: bool = False,
) -> CompileResult:
    """Compile one candidate source in a throwaway offline sandbox."""
    _check_size(code, "candidate source")
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-compile-"))
    try:
        if uses_ringbuf or force_cargo:
            return _compile_cargo(code, edition, sandbox)
        return _compile_rustc(code, edition, sandbox)
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def _parse_test_counts(output: str) -> tuple[int, int, int]:
    passed = failed = ignored = 0
    for match in TEST_RESULT_RE.finditer(output):
        passed += int(match.group(2))
        failed += int(match.group(3))
        ignored += int(match.group(4))
    return passed, failed, ignored


def _prepare_hidden_tests(tests: str, edition: str) -> str:
    if edition == "2015" and not re.search(r"\bextern\s+crate\s+candidate\b", tests):
        return "extern crate candidate;\n" + tests
    return tests


def _run_rustc_tests(
    code: str,
    tests: str,
    edition: str,
    sandbox: Path,
) -> TestResult:
    (sandbox / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
    prepared_tests = _prepare_hidden_tests(tests, edition)
    (sandbox / "hidden.rs").write_text(
        "#![forbid(unsafe_code)]\n" + prepared_tests,
        encoding="utf-8",
        newline="\n",
    )
    lib_path = sandbox / "libcandidate.rlib"
    lib_command = [
        "rustc",
        "--edition",
        edition,
        "--crate-type",
        "lib",
        "--crate-name",
        "candidate",
        *_rustc_lint_args(),
        str(sandbox / "lib.rs"),
        "-o",
        str(lib_path),
    ]
    returncode, timed_out, stdout, stderr = _run(
        lib_command, sandbox, COMPILE_TIMEOUT_SECONDS
    )
    if returncode != 0 or timed_out:
        return TestResult(
            ok=False,
            passed=0,
            failed=0,
            ignored=0,
            timed_out=timed_out,
            returncode=returncode,
            output=_truncate(stdout + stderr),
            method="rustc_direct",
        )

    test_binary = sandbox / "hidden_tests.exe"
    test_command = [
        "rustc",
        "--edition",
        edition,
        "--test",
        "--crate-name",
        "hidden",
        *_rustc_lint_args(),
        "--extern",
        f"candidate={lib_path}",
        "-L",
        f"dependency={sandbox}",
        str(sandbox / "hidden.rs"),
        "-o",
        str(test_binary),
    ]
    returncode, timed_out, stdout, stderr = _run(
        test_command, sandbox, COMPILE_TIMEOUT_SECONDS
    )
    if returncode != 0 or timed_out:
        return TestResult(
            ok=False,
            passed=0,
            failed=0,
            ignored=0,
            timed_out=timed_out,
            returncode=returncode,
            output=_truncate(stdout + stderr),
            method="rustc_direct",
        )

    returncode, timed_out, stdout, stderr = _run(
        [str(test_binary), "--test-threads=1"], sandbox, TEST_TIMEOUT_SECONDS
    )
    output = _truncate(stdout + stderr)
    passed, failed, ignored = _parse_test_counts(output)
    return TestResult(
        ok=(returncode == 0 and not timed_out and failed == 0 and passed >= 1),
        passed=passed,
        failed=failed,
        ignored=ignored,
        timed_out=timed_out,
        returncode=returncode,
        output=output,
        method="rustc_direct",
    )


def _run_cargo_tests(
    code: str,
    tests: str,
    edition: str,
    sandbox: Path,
) -> TestResult:
    (sandbox / "Cargo.toml").write_text(
        _cargo_toml(edition), encoding="utf-8", newline="\n"
    )
    (sandbox / "src").mkdir()
    (sandbox / "src" / "lib.rs").write_text(code, encoding="utf-8", newline="\n")
    (sandbox / "tests").mkdir()
    (sandbox / "tests" / "hidden.rs").write_text(
        _prepare_hidden_tests(tests, edition), encoding="utf-8", newline="\n"
    )
    command = [
        "cargo",
        "test",
        "--offline",
        "--quiet",
        "--",
        "--test-threads=1",
    ]
    returncode, timed_out, stdout, stderr = _run(command, sandbox, TEST_TIMEOUT_SECONDS)
    output = _truncate(stdout + stderr)
    passed, failed, ignored = _parse_test_counts(output)
    return TestResult(
        ok=(returncode == 0 and not timed_out and failed == 0 and passed >= 1),
        passed=passed,
        failed=failed,
        ignored=ignored,
        timed_out=timed_out,
        returncode=returncode,
        output=output,
        method="cargo_ringbuf_template",
    )


def run_hidden_tests(
    code: str,
    tests: str,
    edition: str,
    uses_ringbuf: bool = False,
    force_cargo: bool = False,
) -> TestResult:
    """Compile a target and run its hidden tests in a throwaway sandbox."""
    _check_size(code, "candidate source")
    _check_size(tests, "hidden tests")
    sandbox = Path(tempfile.mkdtemp(prefix="freshrust-tests-"))
    try:
        if uses_ringbuf or force_cargo:
            return _run_cargo_tests(code, tests, edition, sandbox)
        return _run_rustc_tests(code, tests, edition, sandbox)
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)
