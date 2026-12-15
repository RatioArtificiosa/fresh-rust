"""Load Rust seed snippets with metadata and verify them via rustc-direct."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.engine.sandbox import SandboxInputError, compile_candidate

VALID_EDITIONS = ("2015", "2018", "2021", "2024")
TEST_ATTR_RE = re.compile(r"#\s*\[\s*test\s*\]")


@dataclass(frozen=True)
class Seed:
    """A metadata-complete, compile-verified Rust seed snippet."""

    id: str
    source: str
    license: str
    edition: str
    category: str
    code: str
    tests: str
    uses_ringbuf: bool
    raw: dict[str, Any]


@dataclass(frozen=True)
class RejectedSeed:
    """A seed rejected during loading, with a concrete reason."""

    id: str | None
    line: int
    reason: str
    detail: str
    diagnostics: tuple[dict[str, Any], ...] = ()
    diagnostic_text: str = ""


@dataclass(frozen=True)
class SeedLoadReport:
    """Complete accepted/rejected result of loading a seed file."""

    accepted: tuple[Seed, ...]
    rejected: tuple[RejectedSeed, ...]

    def to_dict(self) -> dict[str, Any]:
        reasons = Counter(item.reason for item in self.rejected)
        return {
            "accepted": len(self.accepted),
            "rejected": len(self.rejected),
            "rejection_reasons": dict(sorted(reasons.items())),
            "rejected_seeds": [
                {
                    "id": item.id,
                    "line": item.line,
                    "reason": item.reason,
                    "detail": item.detail,
                    "diagnostic_text": item.diagnostic_text,
                }
                for item in self.rejected
            ],
        }


def _non_empty_string(obj: dict[str, Any], key: str) -> str | None:
    value = obj.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return None


def _validate_and_compile(
    obj: Any,
    line: int,
) -> tuple[Seed | None, RejectedSeed | None]:
    if not isinstance(obj, dict):
        return None, RejectedSeed(
            None, line, "invalid_schema", "seed must be a JSON object"
        )

    seed_id = obj.get("id") if isinstance(obj.get("id"), str) else None
    missing = [
        key
        for key in ("id", "source", "license", "edition", "category", "code", "tests")
        if _non_empty_string(obj, key) is None
    ]
    if missing:
        return None, RejectedSeed(
            seed_id,
            line,
            "missing_metadata",
            f"missing or empty required field(s): {', '.join(missing)}",
        )

    edition = str(obj["edition"])
    if edition not in VALID_EDITIONS:
        return None, RejectedSeed(
            seed_id,
            line,
            "invalid_edition",
            f"edition must be one of {', '.join(VALID_EDITIONS)}; got {edition!r}",
        )

    crate_name = obj.get("crate", "std")
    if crate_name not in ("std", "ringbuf"):
        return None, RejectedSeed(
            seed_id,
            line,
            "invalid_crate",
            f"crate must be 'std' or 'ringbuf'; got {crate_name!r}",
        )

    code = str(obj["code"])
    tests = str(obj["tests"])
    if not TEST_ATTR_RE.search(tests):
        return None, RejectedSeed(
            seed_id,
            line,
            "no_hidden_tests",
            "tests must contain at least one #[test] function",
        )

    uses_ringbuf = (
        crate_name == "ringbuf" or "ringbuf::" in code or "ringbuf::" in tests
    )
    try:
        compile_result = compile_candidate(code, edition, uses_ringbuf)
    except SandboxInputError as exc:
        return None, RejectedSeed(seed_id, line, "sandbox_limit", str(exc))

    if not compile_result.success:
        return None, RejectedSeed(
            seed_id,
            line,
            "target_compile_failed",
            f"rustc rejected the seed with edition {edition}",
            tuple(diagnostic.raw for diagnostic in compile_result.diagnostics),
            compile_result.diagnostic_text,
        )

    seed = Seed(
        id=str(obj["id"]),
        source=str(obj["source"]),
        license=str(obj["license"]),
        edition=edition,
        category=str(obj["category"]),
        code=code,
        tests=tests,
        uses_ringbuf=uses_ringbuf,
        raw=obj,
    )
    return seed, None


def load_seed_file(path: Path) -> SeedLoadReport:
    """Load every JSONL seed, recording every rejection explicitly."""
    accepted: list[Seed] = []
    rejected: list[RejectedSeed] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                rejected.append(
                    RejectedSeed(None, line_number, "empty_line", "blank JSONL line")
                )
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                rejected.append(
                    RejectedSeed(
                        None,
                        line_number,
                        "invalid_json",
                        f"JSON decode error: {exc.msg}",
                    )
                )
                continue

            seed_id = obj.get("id") if isinstance(obj, dict) else None
            if isinstance(seed_id, str) and seed_id in seen_ids:
                rejected.append(
                    RejectedSeed(
                        seed_id,
                        line_number,
                        "duplicate_id",
                        f"duplicate seed id {seed_id!r}",
                    )
                )
                continue

            seed, rejection = _validate_and_compile(obj, line_number)
            if rejection is not None:
                rejected.append(rejection)
                continue
            if seed is None:
                continue
            seen_ids.add(seed.id)
            accepted.append(seed)

    return SeedLoadReport(tuple(accepted), tuple(rejected))
