"""Preflight checks for the FreshRust evaluation harness.

Scoring and metric reporting are added when the sealed held-out set and model
adapter are wired in. Until then this module verifies that the evaluation
environment is safe to use.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEALED_DIR = REPO_ROOT / "eval" / "sealed"
MIN_PYTHON = (3, 11)
PLACEHOLDER_NAMES = frozenset({".gitkeep", ".gitignore", "Thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class Check:
    """Result of one preflight check."""

    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class PreflightReport:
    """Result of all preflight checks."""

    sealed_dir: Path
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        """Return True when every preflight check passed."""
        return all(check.ok for check in self.checks)


def _python_check() -> Check:
    version = sys.version_info[:3]
    ok = version >= MIN_PYTHON
    detail = (
        f"Python {platform.python_version()} "
        f"(requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})"
    )
    return Check("python", ok, detail)


def _sealed_dir_check(sealed_dir: Path) -> Check:
    if sealed_dir.is_dir():
        return Check("sealed_dir", True, f"{sealed_dir} exists")
    return Check("sealed_dir", False, f"missing directory: {sealed_dir}")


def _sealed_contents_check(sealed_dir: Path) -> Check:
    if not sealed_dir.is_dir():
        return Check(
            "sealed_contents",
            False,
            "cannot inspect sealed directory because it is missing",
        )

    files = [
        path
        for path in sealed_dir.rglob("*")
        if path.is_file() and path.name not in PLACEHOLDER_NAMES
    ]
    if not files:
        return Check(
            "sealed_contents",
            False,
            f"no sealed data files found under {sealed_dir}",
        )
    return Check(
        "sealed_contents",
        True,
        f"{len(files)} sealed file(s) found under {sealed_dir}",
    )


def _sealed_ignored_check(sealed_dir: Path) -> Check:
    if not sealed_dir.is_dir():
        return Check(
            "sealed_ignored",
            False,
            "cannot check git ignore status because the sealed directory is missing",
        )

    try:
        relative_sealed = sealed_dir.resolve().relative_to(REPO_ROOT.resolve())
    except ValueError:
        return Check(
            "sealed_ignored",
            True,
            "sealed directory is outside the repository; git ignore check skipped",
        )

    git = shutil.which("git")
    if git is None:
        return Check("sealed_ignored", True, "git not found; ignore check skipped")

    completed = subprocess.run(
        [
            git,
            "-C",
            str(REPO_ROOT),
            "check-ignore",
            "-q",
            "--",
            relative_sealed.as_posix(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return Check("sealed_ignored", True, "sealed directory is ignored by git")
    if completed.returncode == 1:
        return Check(
            "sealed_ignored",
            False,
            "sealed directory is NOT ignored by git; update .gitignore before adding data",
        )

    detail = (completed.stderr or completed.stdout).strip()
    if not detail:
        detail = f"git check-ignore exited with status {completed.returncode}"
    return Check(
        "sealed_ignored", False, f"could not verify git ignore status: {detail}"
    )


def run_preflight(sealed_dir: Path) -> PreflightReport:
    """Run all preflight checks for the given sealed directory."""
    resolved_sealed_dir = sealed_dir.expanduser().resolve()
    checks = (
        _python_check(),
        _sealed_dir_check(resolved_sealed_dir),
        _sealed_contents_check(resolved_sealed_dir),
        _sealed_ignored_check(resolved_sealed_dir),
    )
    return PreflightReport(sealed_dir=resolved_sealed_dir, checks=checks)


def format_human(report: PreflightReport) -> str:
    """Render a preflight report for terminal output."""
    lines = [
        "FreshRust evaluation preflight",
        f"Sealed directory: {report.sealed_dir}",
        "",
    ]
    for check in report.checks:
        status = "PASS" if check.ok else "FAIL"
        lines.append(f"[{status}] {check.name}: {check.detail}")

    lines.append("")
    if report.ok:
        lines.append("Preflight: OK")
    else:
        lines.append("Preflight: NOT READY")
        lines.append(
            "Place the sealed evaluation set under eval/sealed/ "
            "(it stays gitignored) and re-run."
        )
    return "\n".join(lines)


def format_json(report: PreflightReport) -> str:
    """Render a preflight report as JSON with a trailing newline."""
    payload = {
        "ok": report.ok,
        "sealed_dir": str(report.sealed_dir),
        "checks": [asdict(check) for check in report.checks],
    }
    return json.dumps(payload, indent=2) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="eval.py",
        description=(
            "FreshRust evaluation entry point. Runs sealed-set preflight checks; "
            "scoring is added with the sealed harness."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run preflight checks (this is the default behavior).",
    )
    parser.add_argument(
        "--sealed-dir",
        type=Path,
        default=DEFAULT_SEALED_DIR,
        help="Sealed evaluation directory (default: <repo>/eval/sealed).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation preflight CLI and return its exit code."""
    args = build_parser().parse_args(argv)

    sealed_dir = args.sealed_dir.expanduser()
    if not sealed_dir.is_absolute():
        sealed_dir = Path.cwd() / sealed_dir

    report = run_preflight(sealed_dir)
    output = format_json(report) if args.json else f"{format_human(report)}\n"
    sys.stdout.write(output)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
