from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from tools.dataset_report import main


def _write_manifest(root: Path, payload: Any) -> Path:
    data_dir = root / "data"
    (data_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (data_dir / "cards").mkdir(parents=True, exist_ok=True)
    (data_dir / "manifests" / "datasets.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return data_dir


def _run_cli(args: list[str]) -> tuple[int, str]:
    output = io.StringIO()
    with redirect_stdout(output):
        code = main(args)
    return code, output.getvalue()


class DatasetReportTests(unittest.TestCase):
    def test_empty_manifest_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = _write_manifest(Path(tmp), {"schema_version": 1, "datasets": []})

            code, output = _run_cli(["--data-dir", str(data_dir)])

            self.assertEqual(code, 0)
            self.assertIn("No datasets registered yet.", output)
            self.assertIn("Validation: OK", output)

    def test_valid_dataset_is_summarized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = _write_manifest(Path(tmp), {})
            card = data_dir / "cards" / "compiler-verified-rust.md"
            card.write_text("# Compiler-verified Rust\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "datasets": [
                    {
                        "id": "compiler-verified-rust",
                        "card": "cards/compiler-verified-rust.md",
                        "status": "verified",
                        "splits": {
                            "validation": {"records": 20},
                            "train": {"records": 100},
                        },
                    }
                ],
            }
            (data_dir / "manifests" / "datasets.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            code, output = _run_cli(["--data-dir", str(data_dir), "--json"])

            self.assertEqual(code, 0)
            payload = json.loads(output)
            self.assertTrue(payload["ok"])
            self.assertEqual(
                payload["totals"],
                {
                    "datasets": 1,
                    "records": 120,
                    "by_split": {"train": 100, "validation": 20},
                },
            )
            self.assertEqual(
                payload["datasets"][0]["splits"],
                {"train": 100, "validation": 20},
            )

    def test_invalid_entries_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = _write_manifest(Path(tmp), {})
            card = data_dir / "cards" / "valid.md"
            card.write_text("# Card\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "datasets": [
                    {
                        "id": "bad-entry",
                        "card": "../outside.md",
                        "status": "unknown",
                        "splits": {"train": {"records": -1}},
                    },
                    {
                        "id": "bad-entry",
                        "card": "cards/valid.md",
                        "status": "planned",
                        "splits": {},
                    },
                ],
            }
            (data_dir / "manifests" / "datasets.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            code, output = _run_cli(["--data-dir", str(data_dir), "--json"])

            self.assertEqual(code, 1)
            payload = json.loads(output)
            self.assertFalse(payload["ok"])
            errors = "\n".join(payload["errors"])
            self.assertIn("must stay within the data directory", errors)
            self.assertIn("status must be one of", errors)
            self.assertIn("records must be a non-negative integer", errors)
            self.assertIn("duplicate", errors)

    def test_missing_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, output = _run_cli(["--data-dir", tmp, "--json"])

            self.assertEqual(code, 1)
            payload = json.loads(output)
            self.assertFalse(payload["ok"])
            self.assertTrue(
                any("manifest not found" in error for error in payload["errors"])
            )


if __name__ == "__main__":
    unittest.main()
