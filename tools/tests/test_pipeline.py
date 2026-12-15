from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.build_dataset import main
from tools.engine.assembler import SYSTEM_PROMPT


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


class PipelineTests(unittest.TestCase):
    def test_cli_builds_chat_rows_and_reports_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = root / "seeds.jsonl"
            eval_tasks = root / "eval.jsonl"
            output = root / "out" / "chat.jsonl"
            card = root / "out" / "card.json"
            report = root / "out" / "report.json"
            _write_jsonl(
                seeds,
                [
                    {
                        "id": "demo-001",
                        "source": "demo",
                        "license": "MIT",
                        "edition": "2021",
                        "category": "collections",
                        "code": (
                            "pub fn demo_weight(values: &[i32]) -> i32 {\n"
                            "    let mut total = 0;\n"
                            "    for value in values { total += value * 2; }\n"
                            "    total + 1\n"
                            "}\n"
                        ),
                        "tests": (
                            "use candidate::*;\n"
                            "#[test]\n"
                            "fn weights() { assert_eq!(demo_weight(&[1, 2]), 7); }\n"
                        ),
                    },
                    {
                        "id": "demo-bad",
                        "source": "demo",
                        "license": "MIT",
                        "edition": "2021",
                        "category": "basics",
                        "code": "pub fn broken() -> i32 { false }\n",
                        "tests": "use candidate::*;\n#[test]\nfn t() {}\n",
                    },
                ],
            )
            _write_jsonl(
                eval_tasks,
                [
                    {
                        "id": "eval-secret",
                        "prompt": "SECRET EVAL PROMPT",
                        "signature": "pub fn secret_eval() -> u8",
                        "golden": "pub fn secret_eval() -> u8 { 9 }\n",
                        "hidden_tests": "#[test] fn secret() {}",
                    }
                ],
            )

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "--seeds",
                        str(seeds),
                        "--output",
                        str(output),
                        "--data-card",
                        str(card),
                        "--report",
                        str(report),
                        "--eval-tasks",
                        str(eval_tasks),
                        "--shuffle-seed",
                        "7",
                    ]
                )

            self.assertEqual(code, 0)
            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(
                    [m["role"] for m in row["messages"]],
                    ["system", "user", "assistant"],
                )
                self.assertEqual(row["messages"][0]["content"], SYSTEM_PROMPT)

            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["seeds"]["accepted"], 1)
            self.assertEqual(summary["seeds"]["rejected"], 1)
            self.assertEqual(summary["assembly"]["pairs"], len(rows))
            self.assertIn("seed:target_compile_failed", summary["rejection_reasons"])

            report_payload = json.loads(report.read_text(encoding="utf-8"))
            card_payload = json.loads(card.read_text(encoding="utf-8"))
            self.assertEqual(report_payload["assembly"]["pairs"], len(rows))
            self.assertEqual(card_payload["system_prompt"], SYSTEM_PROMPT)
            self.assertNotIn("SECRET EVAL PROMPT", json.dumps(report_payload))
            self.assertNotIn("SECRET EVAL PROMPT", json.dumps(card_payload))


if __name__ == "__main__":
    unittest.main()
