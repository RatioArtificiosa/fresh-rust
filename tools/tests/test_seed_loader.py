from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.engine.seed_loader import load_seed_file


def _seed(**overrides: object) -> dict[str, object]:
    seed: dict[str, object] = {
        "id": "seed-001",
        "source": "unit-test",
        "license": "MIT",
        "edition": "2021",
        "category": "basics",
        "code": "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        "tests": (
            "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n"
        ),
    }
    seed.update(overrides)
    return seed


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


class SeedLoaderTests(unittest.TestCase):
    def test_valid_seed_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            _write_jsonl(path, [_seed()])

            report = load_seed_file(path)

            self.assertEqual(len(report.accepted), 1)
            self.assertEqual(report.rejected, ())
            self.assertEqual(report.accepted[0].edition, "2021")

    def test_invalid_metadata_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            _write_jsonl(
                path,
                [
                    _seed(id="missing-license", license=""),
                    _seed(id="bad-edition", edition="2027"),
                    _seed(id="no-tests", tests="use candidate::*;\n"),
                    _seed(id="bad-crate", crate="tokio"),
                ],
            )

            report = load_seed_file(path)

            self.assertEqual(len(report.accepted), 0)
            reasons = {item.reason for item in report.rejected}
            self.assertEqual(
                reasons,
                {
                    "missing_metadata",
                    "invalid_edition",
                    "no_hidden_tests",
                    "invalid_crate",
                },
            )

    def test_compile_failure_is_reported_with_real_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            _write_jsonl(
                path,
                [_seed(code="pub fn add(a: i32) -> i32 { let _ = a; false }\n")],
            )

            report = load_seed_file(path)

            self.assertEqual(len(report.accepted), 0)
            rejection = report.rejected[0]
            self.assertEqual(rejection.reason, "target_compile_failed")
            self.assertTrue(rejection.diagnostics)
            self.assertIn("E0308", rejection.diagnostic_text)

    def test_duplicate_id_and_bad_json_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            path.write_text(
                json.dumps(_seed(id="dup"))
                + "\n"
                + json.dumps(_seed(id="dup"))
                + "\n"
                + "{not json}\n",
                encoding="utf-8",
            )

            report = load_seed_file(path)

            self.assertEqual(len(report.accepted), 1)
            self.assertEqual(
                [item.reason for item in report.rejected],
                ["duplicate_id", "invalid_json"],
            )

    def test_edition_is_used_per_seed(self) -> None:
        async_code = "pub async fn work() {}\n"
        async_tests = "use candidate::*;\n#[test]\nfn ok() { let _ = work; }\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            _write_jsonl(
                path,
                [
                    _seed(
                        id="ed-2015", edition="2015", code=async_code, tests=async_tests
                    ),
                    _seed(
                        id="ed-2021", edition="2021", code=async_code, tests=async_tests
                    ),
                ],
            )

            report = load_seed_file(path)

            self.assertEqual([seed.id for seed in report.accepted], ["ed-2021"])
            self.assertEqual(
                [(item.id, item.reason) for item in report.rejected],
                [("ed-2015", "target_compile_failed")],
            )


if __name__ == "__main__":
    unittest.main()
