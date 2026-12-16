"""Load Rust seed snippets with metadata and verify them via rustc-direct."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.engine.operators import validate_operator_names
from tools.engine.sandbox import SandboxInputError, compile_candidate

VALID_EDITIONS = ("2015", "2018", "2021", "2024")
VALID_RUNNERS = ("rustc", "cargo")
TEST_ATTR_RE = re.compile(r"#\s*\[\s*test\s*\]")
CRATE_LABEL_RE = re.compile(r"^[a-z][a-z0-9_]*$")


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
    spec: str = ""
    mutations: tuple[str, ...] | None = None
    baseline_code: str = ""
    runner: str = ""
    task_kind: str = ""
    crate_label: str = ""
    notes: str = ""
    broken_code: str = ""

    @property
    def use_cargo(self) -> bool:
        """Return True when this seed must compile through the Cargo template."""
        return self.uses_ringbuf or self.runner == "cargo"


@dataclass(frozen=True)
class RejectedSeed:
    """A seed rejected during loading, with a concrete reason."""

    id: str | None
    line: int
    reason: str
    detail: str
    diagnostics: tuple[dict[str, Any], ...] = ()
    diagnostic_text: str = ""
    file: str = ""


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
                    "file": item.file,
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


def _optional_text(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _SchemaError(f"{key} must be a string when present")
    return value


class _SchemaError(ValueError):
    """Raised for a well-formed JSON object that fails seed-schema rules."""


def _parse_optional_fields(obj: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate all optional seed fields, raising on bad values."""
    fields: dict[str, Any] = {}

    fields["spec"] = _optional_text(obj, "spec")
    fields["notes"] = _optional_text(obj, "notes")
    fields["task_kind"] = _optional_text(obj, "task_kind")

    baseline = obj.get("baseline_code")
    if baseline is None:
        fields["baseline_code"] = ""
    elif not isinstance(baseline, str) or not baseline.strip():
        raise _SchemaError("baseline_code must be a non-empty string when present")
    else:
        fields["baseline_code"] = baseline

    broken = obj.get("broken_code")
    if broken is None:
        fields["broken_code"] = ""
    elif not isinstance(broken, str) or not broken.strip():
        raise _SchemaError("broken_code must be a non-empty string when present")
    else:
        fields["broken_code"] = broken

    runner = obj.get("runner")
    if runner is None:
        fields["runner"] = ""
    elif runner not in VALID_RUNNERS:
        raise _SchemaError(
            f"runner must be one of {', '.join(VALID_RUNNERS)}; got {runner!r}"
        )
    else:
        fields["runner"] = str(runner)

    crate_label = obj.get("crate_label")
    if crate_label is None:
        fields["crate_label"] = ""
    elif not isinstance(crate_label, str) or not CRATE_LABEL_RE.fullmatch(crate_label):
        raise _SchemaError(
            f"crate_label must match {CRATE_LABEL_RE.pattern}; got {crate_label!r}"
        )
    else:
        fields["crate_label"] = crate_label

    mutations = obj.get("mutations")
    if mutations is None:
        fields["mutations"] = None
    else:
        if (
            not isinstance(mutations, list)
            or not mutations
            or not all(isinstance(item, str) for item in mutations)
        ):
            raise _SchemaError(
                "mutations must be a non-empty list of operator names when present"
            )
        invalid = validate_operator_names(mutations)
        if invalid is not None:
            raise _SchemaError(invalid)
        fields["mutations"] = tuple(dict.fromkeys(mutations))

    return fields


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

    try:
        optional = _parse_optional_fields(obj)
    except _SchemaError as exc:
        return None, RejectedSeed(seed_id, line, "invalid_schema", str(exc))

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
        compile_result = compile_candidate(
            code,
            edition,
            uses_ringbuf,
            force_cargo=optional["runner"] == "cargo",
        )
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
        spec=optional["spec"],
        mutations=optional["mutations"],
        baseline_code=optional["baseline_code"],
        runner=optional["runner"],
        task_kind=optional["task_kind"],
        crate_label=optional["crate_label"],
        notes=optional["notes"],
        broken_code=optional["broken_code"],
    )
    return seed, None


def load_seed_file(path: Path) -> SeedLoadReport:
    """Load every JSONL seed, recording every rejection explicitly."""
    return load_seed_files([path])


def load_seed_files(paths: list[Path]) -> SeedLoadReport:
    """Load several JSONL seed files with cross-file duplicate-id detection."""
    accepted: list[Seed] = []
    rejected: list[RejectedSeed] = []
    seen_ids: set[str] = set()

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    rejected.append(
                        RejectedSeed(
                            None,
                            line_number,
                            "empty_line",
                            "blank JSONL line",
                            file=str(path),
                        )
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
                            file=str(path),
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
                            file=str(path),
                        )
                    )
                    continue

                seed, rejection = _validate_and_compile(obj, line_number)
                if rejection is not None:
                    with_file = RejectedSeed(
                        rejection.id,
                        rejection.line,
                        rejection.reason,
                        rejection.detail,
                        rejection.diagnostics,
                        rejection.diagnostic_text,
                        str(path),
                    )
                    rejected.append(with_file)
                    continue
                if seed is None:
                    continue
                seen_ids.add(seed.id)
                accepted.append(seed)

    return SeedLoadReport(tuple(accepted), tuple(rejected))
