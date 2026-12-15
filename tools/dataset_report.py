#!/usr/bin/env python3
"""Validate and summarize FreshRust dataset manifests.

Run from any working directory:

    python tools/dataset_report.py
    python tools/dataset_report.py --json

Exit codes:
    0 - manifest is valid
    1 - manifest is missing, unreadable, or invalid
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_MANIFEST = Path("manifests") / "datasets.json"
SCHEMA_VERSION = 1
VALID_STATUSES = frozenset({"planned", "collecting", "verified", "frozen"})
DATASET_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SPLIT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclass(frozen=True)
class SplitSummary:
    """Record count for one dataset split."""

    name: str
    records: int


@dataclass(frozen=True)
class DatasetSummary:
    """Validated metadata for one registered dataset."""

    id: str
    status: str
    card: str
    records: int
    splits: tuple[SplitSummary, ...]


@dataclass(frozen=True)
class Report:
    """Result of loading and validating a manifest."""

    manifest: Path
    data_dir: Path
    schema_version: int | None
    datasets: tuple[DatasetSummary, ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return True when validation found no errors."""
        return not self.errors

    @property
    def total_records(self) -> int:
        """Return the total record count across all datasets."""
        return sum(dataset.records for dataset in self.datasets)

    def records_by_split(self) -> dict[str, int]:
        """Return record totals grouped by split name, sorted by name."""
        totals: dict[str, int] = {}
        for dataset in self.datasets:
            for split in dataset.splits:
                totals[split.name] = totals.get(split.name, 0) + split.records
        return dict(sorted(totals.items()))


def _resolve_within_data_dir(data_dir: Path, relative_path: str) -> Path | None:
    """Resolve a manifest-relative path, rejecting escapes from data_dir."""
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        return None

    candidate = (data_dir / relative).resolve()
    try:
        candidate.relative_to(data_dir)
    except ValueError:
        return None
    return candidate


def _validate_dataset(
    index: int,
    raw_entry: Any,
    data_dir: Path,
    seen_ids: set[str],
    errors: list[str],
) -> DatasetSummary | None:
    """Validate one dataset entry and return its summary when usable."""
    prefix = f"datasets[{index}]"

    if not isinstance(raw_entry, dict):
        errors.append(f"{prefix} must be an object")
        return None

    raw_id = raw_entry.get("id")
    if not isinstance(raw_id, str) or not DATASET_ID_PATTERN.fullmatch(raw_id):
        errors.append(f"{prefix}.id must match {DATASET_ID_PATTERN.pattern}")
        dataset_id: str | None = None
    elif raw_id in seen_ids:
        errors.append(f"{prefix}.id is a duplicate: {raw_id}")
        dataset_id = None
    else:
        seen_ids.add(raw_id)
        dataset_id = raw_id

    raw_card = raw_entry.get("card")
    card_label = ""
    if not isinstance(raw_card, str) or not raw_card.strip():
        errors.append(f"{prefix}.card must be a non-empty string")
    else:
        card_label = raw_card
        card_path = _resolve_within_data_dir(data_dir, raw_card)
        if card_path is None:
            errors.append(
                f"{prefix}.card must stay within the data directory: {raw_card}"
            )
        elif not card_path.is_file():
            errors.append(f"{prefix}.card does not exist: {raw_card}")

    raw_status = raw_entry.get("status")
    if not isinstance(raw_status, str) or raw_status not in VALID_STATUSES:
        allowed = ", ".join(sorted(VALID_STATUSES))
        errors.append(f"{prefix}.status must be one of: {allowed}")
        status_label = "<invalid>"
    else:
        status_label = raw_status

    raw_splits = raw_entry.get("splits")
    splits: list[SplitSummary] = []
    if not isinstance(raw_splits, dict):
        errors.append(f"{prefix}.splits must be an object")
    else:
        for split_name, raw_split in raw_splits.items():
            split_prefix = f"{prefix}.splits.{split_name}"
            if not isinstance(split_name, str) or not SPLIT_NAME_PATTERN.fullmatch(
                split_name
            ):
                errors.append(
                    f"{split_prefix}: split name must match {SPLIT_NAME_PATTERN.pattern}"
                )
                continue
            if not isinstance(raw_split, dict):
                errors.append(f"{split_prefix} must be an object")
                continue
            records = raw_split.get("records")
            if isinstance(records, bool) or not isinstance(records, int) or records < 0:
                errors.append(f"{split_prefix}.records must be a non-negative integer")
                continue
            splits.append(SplitSummary(name=split_name, records=records))

    if dataset_id is None:
        return None

    splits.sort(key=lambda split: split.name)
    return DatasetSummary(
        id=dataset_id,
        status=status_label,
        card=card_label,
        records=sum(split.records for split in splits),
        splits=tuple(splits),
    )


def load_report(manifest_path: Path, data_dir: Path) -> Report:
    """Load and validate a dataset manifest from disk."""
    manifest_path = manifest_path.resolve()
    data_dir = data_dir.resolve()
    errors: list[str] = []
    datasets: list[DatasetSummary] = []
    schema_version: int | None = None

    if not manifest_path.is_file():
        errors.append(f"manifest not found: {manifest_path}")
        return Report(manifest_path, data_dir, None, (), tuple(errors))

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"could not read manifest: {exc}")
        return Report(manifest_path, data_dir, None, (), tuple(errors))

    if not isinstance(raw, dict):
        errors.append("manifest root must be a JSON object")
        return Report(manifest_path, data_dir, None, (), tuple(errors))

    raw_schema = raw.get("schema_version")
    if isinstance(raw_schema, bool) or not isinstance(raw_schema, int):
        errors.append("schema_version must be an integer")
    else:
        schema_version = raw_schema
        if raw_schema != SCHEMA_VERSION:
            errors.append(
                f"unsupported schema_version {raw_schema}; expected {SCHEMA_VERSION}"
            )

    raw_datasets = raw.get("datasets")
    if not isinstance(raw_datasets, list):
        errors.append("datasets must be a JSON array")
        raw_datasets = []

    seen_ids: set[str] = set()
    for index, raw_entry in enumerate(raw_datasets):
        summary = _validate_dataset(index, raw_entry, data_dir, seen_ids, errors)
        if summary is not None:
            datasets.append(summary)

    return Report(
        manifest=manifest_path,
        data_dir=data_dir,
        schema_version=schema_version,
        datasets=tuple(datasets),
        errors=tuple(errors),
    )


def format_human(report: Report) -> str:
    """Render a report for terminal output."""
    schema_label = (
        "unknown" if report.schema_version is None else str(report.schema_version)
    )
    lines = [
        "FreshRust dataset report",
        f"Manifest: {report.manifest}",
        f"Data directory: {report.data_dir}",
        f"Schema version: {schema_label}",
        f"Datasets: {len(report.datasets)}",
        f"Total records: {report.total_records}",
    ]

    by_split = report.records_by_split()
    if by_split:
        split_text = ", ".join(f"{name}={count}" for name, count in by_split.items())
        lines.append(f"Records by split: {split_text}")
    else:
        lines.append("Records by split: (none)")

    lines.append("")
    if report.datasets:
        lines.append("Datasets:")
        for dataset in report.datasets:
            split_text = (
                ", ".join(f"{split.name}={split.records}" for split in dataset.splits)
                or "no splits"
            )
            lines.append(
                f"  - {dataset.id} [{dataset.status}]: {dataset.records} record(s) "
                f"({split_text}); card={dataset.card}"
            )
    else:
        lines.append("No datasets registered yet.")

    lines.append("")
    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        lines.extend(f"  - {error}" for error in report.errors)
    else:
        lines.append("Validation: OK")

    return "\n".join(lines)


def format_json(report: Report) -> str:
    """Render a report as JSON with a trailing newline."""
    payload = {
        "ok": report.ok,
        "manifest": str(report.manifest),
        "data_dir": str(report.data_dir),
        "schema_version": report.schema_version,
        "datasets": [
            {
                "id": dataset.id,
                "status": dataset.status,
                "card": dataset.card,
                "records": dataset.records,
                "splits": {split.name: split.records for split in dataset.splits},
            }
            for dataset in report.datasets
        ],
        "totals": {
            "datasets": len(report.datasets),
            "records": report.total_records,
            "by_split": report.records_by_split(),
        },
        "errors": list(report.errors),
    }
    return json.dumps(payload, indent=2) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="dataset_report.py",
        description="Validate and summarize FreshRust dataset manifests.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Data directory containing cards/ and manifests/ (default: <repo>/data).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest path (default: <data-dir>/manifests/datasets.json).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dataset report CLI and return its exit code."""
    args = build_parser().parse_args(argv)

    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir

    manifest_path = args.manifest
    if manifest_path is None:
        manifest_path = data_dir / DEFAULT_MANIFEST
    else:
        manifest_path = manifest_path.expanduser()
        if not manifest_path.is_absolute():
            manifest_path = Path.cwd() / manifest_path

    report = load_report(manifest_path, data_dir)
    output = format_json(report) if args.json else f"{format_human(report)}\n"
    sys.stdout.write(output)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
