from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.devbank import (
    check_bank,
    extract_rust_code,
    main,
    score_predictions,
)


def _task(**overrides: object) -> dict[str, object]:
    task: dict[str, object] = {
        "id": "DEV-901",
        "category": "B",
        "kind": "generation",
        "mode": "implement",
        "edition": "2024",
        "crate": "std",
        "prompt": "Implement add.",
        "signature": "pub fn add(a: i32, b: i32) -> i32",
        "golden": "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        "hidden_tests": (
            "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(1, 2), 3); }\n"
        ),
    }
    task.update(overrides)
    return task


def _write(path: Path, rows: list[object]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


class DevBankCheckTests(unittest.TestCase):
    def test_valid_bank_passes_and_overlap_is_skipped_without_sealed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            _write(bank, [_task()])

            summary, ok = check_bank(bank, Path(tmp) / "missing-sealed.jsonl")

        self.assertTrue(ok, summary["results"])
        self.assertEqual(summary["tasks"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertFalse(summary["overlap"]["checked"])

    def test_failing_golden_and_schema_errors_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            _write(
                bank,
                [
                    _task(id="DEV-902", golden="pub fn broken() -> i32 { false }\n"),
                    _task(id="DEV-903", category="Z"),
                    _task(id="DEV-904"),
                    _task(id="DEV-904"),
                    _task(id="DEV-910", hidden_tests="use candidate::*;\n"),
                ],
            )

            summary, ok = check_bank(bank, None)

        self.assertFalse(ok)
        self.assertEqual(summary["tasks"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertIn("golden_compile_failed", summary["results"][0]["reasons"])
        self.assertEqual(len(summary["errors"]), 3)

    def test_sealed_overlap_is_detected_programmatically(self) -> None:
        sealed_golden = "pub fn sealed_secret_answer() -> u8 { 42 }\n"
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            sealed = Path(tmp) / "sealed.jsonl"
            _write(
                bank,
                [
                    _task(
                        id="DEV-905",
                        golden=sealed_golden,
                        signature="pub fn sealed_secret_answer() -> u8",
                        prompt="Reproduce the sealed function exactly.",
                    )
                ],
            )
            _write(
                sealed,
                [
                    {
                        "id": "EVAL-X",
                        "prompt": "Reproduce the sealed function exactly.",
                        "signature": "pub fn sealed_secret_answer() -> u8",
                        "golden": sealed_golden,
                        "hidden_tests": "#[test] fn t() {}",
                    }
                ],
            )

            summary, ok = check_bank(bank, sealed)

        self.assertFalse(ok)
        overlap = summary["overlap"]
        self.assertTrue(overlap["checked"])
        self.assertEqual(len(overlap["overlaps"]), 1)
        self.assertEqual(overlap["overlaps"][0]["id"], "DEV-905")


class DevBankScoreTests(unittest.TestCase):
    def test_extract_rust_code_prefers_fenced_block(self) -> None:
        completion = "Here you go:\n```rust\npub fn one() -> u8 { 1 }\n```\ntrailing"
        self.assertEqual(extract_rust_code(completion), "pub fn one() -> u8 { 1 }\n")
        bare = "pub fn one() -> u8 { 1 }"
        self.assertEqual(extract_rust_code(bare), bare + "\n")

    def test_scoring_accepts_correct_and_rejects_broken_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            tests_task = _task(
                id="DEV-906",
                category="H",
                kind="tests",
                mode="tests",
                min_tests=2,
                golden="pub fn double(x: i32) -> i32 { x * 2 }\n",
                hidden_tests=(
                    "use candidate::*;\n#[test]\nfn doubles() "
                    "{ assert_eq!(double(2), 4); }\n"
                ),
            )
            _write(bank, [_task(id="DEV-907"), tests_task])
            predictions = Path(tmp) / "preds.jsonl"
            _write(
                predictions,
                [
                    {
                        "id": "DEV-907",
                        "completion": (
                            "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"
                        ),
                    },
                    {
                        "id": "DEV-906",
                        "completion": (
                            "```rust\nuse candidate::*;\n#[test]\nfn one() "
                            "{ assert_eq!(double(3), 6); }\n#[test]\nfn two() "
                            "{ assert_eq!(double(0), 0); }\n```"
                        ),
                    },
                    {"id": "DEV-999", "completion": "```rust\nfn x() {}\n```"},
                ],
            )

            summary, ok = score_predictions(bank, predictions)

        self.assertTrue(ok)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["failed"], 0)
        by_id = {item["id"]: item for item in summary["results"]}
        self.assertTrue(by_id["DEV-907"]["passed"])
        self.assertTrue(by_id["DEV-906"]["passed"])
        self.assertEqual(by_id["DEV-906"]["tests_passed"], 2)

    def test_scoring_reports_broken_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            _write(bank, [_task(id="DEV-908")])
            predictions = Path(tmp) / "preds.jsonl"
            _write(
                predictions,
                [
                    {
                        "id": "DEV-908",
                        "completion": "```rust\npub fn add(a: i32) -> i32 { false }\n```",
                    }
                ],
            )

            summary, _ = score_predictions(bank, predictions)

        self.assertEqual(summary["passed"], 0)
        self.assertEqual(summary["results"][0]["reason"], "compile_failed")

    def test_cli_check_and_score_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "tasks.jsonl"
            _write(bank, [_task(id="DEV-909")])
            predictions = Path(tmp) / "preds.jsonl"
            _write(
                predictions,
                [
                    {
                        "id": "DEV-909",
                        "completion": (
                            "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"
                        ),
                    }
                ],
            )
            check_code = main(["--tasks", str(bank), "--check"])
            score_code = main(["--tasks", str(bank), "--score", str(predictions)])
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text("{not json}\n", encoding="utf-8")
            bad_code = main(["--tasks", str(bad), "--check"])

        self.assertEqual(check_code, 0)
        self.assertEqual(score_code, 0)
        self.assertEqual(bad_code, 1)


if __name__ == "__main__":
    unittest.main()
