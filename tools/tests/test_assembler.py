from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.engine.assembler import (
    SYSTEM_PROMPT,
    assemble,
    build_assistant_message,
    build_data_card,
    build_user_message,
    estimate_tokens,
)
from tools.engine.mutator import MutationPair

LONG_TARGET = """pub fn compute_demo(values: &[i32], factor: i32) -> i32 {
    let mut total = 0;
    for value in values {
        total += value * factor;
    }
    total + 1
}
"""


def _pair(
    pair_id: str = "seed-1::op::00",
    target_code: str = LONG_TARGET,
    mutated_code: str | None = None,
    primary_code: str = "E0308",
    target: str = "E0308",
) -> MutationPair:
    broken = mutated_code or LONG_TARGET.replace("total + 1", "total + false")
    return MutationPair(
        id=pair_id,
        seed_id="seed-1",
        edition="2021",
        category="basics",
        source="unit-test",
        license="MIT",
        operator="op",
        target=target,
        primary_code=primary_code,
        primary_message="mismatched types",
        root_cause="the expression's type does not match the expected type",
        mutated_code=broken,
        target_code=target_code,
        diagnostic_json=({"code": {"code": primary_code}},),
        diagnostic_text=(
            "error[E0308]: mismatched types\n"
            " --> lib.rs:6:13\n"
            "  |\n"
            "6 |     total + false\n"
            "  |             ^^^^^ expected `i32`, found `bool`\n"
        ),
    )


def _eval_task(golden: str, prompt: str = "eval prompt") -> dict[str, str]:
    return {
        "id": "EVAL-SECRET-001",
        "prompt": prompt,
        "signature": "pub fn secret_eval_signature()",
        "golden": golden,
        "hidden_tests": "#[test] fn secret_eval_test() {}",
    }


def _write_eval(path: Path, tasks: list[dict[str, str]]) -> None:
    path.write_text(
        "\n".join(json.dumps(task) for task in tasks) + "\n", encoding="utf-8"
    )


class AssemblerTests(unittest.TestCase):
    def test_system_prompt_is_exact(self) -> None:
        expected = (
            "You are a Rust specialist. Write correct, idiomatic, current Rust "
            "(edition 2024, stable toolchain). Prefer safe Rust and minimal diffs. "
            "State the root cause in one line, give the corrected code, then explain "
            "briefly. Never invent APIs; if code already compiles, say so."
        )
        self.assertEqual(SYSTEM_PROMPT, expected)

    def test_user_and_assistant_formats(self) -> None:
        pair = _pair()
        user = build_user_message(pair)
        assistant = build_assistant_message(pair)

        self.assertIn("Edition: 2021", user)
        self.assertIn("Primary diagnostic code: E0308", user)
        self.assertIn("```text", user)
        self.assertIn("```rust", user)
        self.assertIn("total + false", user)
        self.assertTrue(
            assistant.startswith(
                "Root cause: E0308 — the expression's type does not match the expected type"
            )
        )
        self.assertIn("```rust\n" + LONG_TARGET.strip() + "\n```", assistant)

    def test_exact_and_eval_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            _write_eval(
                eval_path, [_eval_task("pub fn unrelated_eval() -> u8 { 7 }\n")]
            )
            pairs = [_pair(), _pair()]

            result = assemble(pairs, eval_path, 42)

            self.assertEqual(len(result.rows), 1)
            self.assertEqual(result.dropped.get("exact_duplicate"), 1)

    def test_eval_overlap_is_dropped_without_exposing_eval_text(self) -> None:
        secret_code = "pub fn eval_secret_token_xyz() -> u8 { 9 }\n"
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            _write_eval(
                eval_path,
                [_eval_task(secret_code, prompt="EVAL_SECRET_PROMPT_XYZ")],
            )
            pair = _pair(
                target_code=secret_code,
                mutated_code=secret_code.replace("9", "false"),
            )

            result = assemble([pair], eval_path, 42)
            card = build_data_card(result, {})
            serialized = json.dumps(card)

            self.assertEqual(result.rows, ())
            self.assertEqual(result.dropped.get("eval_exact_overlap"), 1)
            self.assertNotIn("EVAL_SECRET_PROMPT_XYZ", serialized)
            self.assertNotIn("EVAL-SECRET-001", serialized)
            self.assertNotIn(secret_code, serialized)

    def test_near_duplicate_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            _write_eval(
                eval_path, [_eval_task("pub fn unrelated_eval() -> u8 { 7 }\n")]
            )
            near_target = LONG_TARGET.replace("total + 1", "total + 2")
            near_mutated = LONG_TARGET.replace("total + 1", "total + true")
            pairs = [
                _pair(pair_id="a"),
                _pair(
                    pair_id="b",
                    target_code=near_target,
                    mutated_code=near_mutated,
                ),
            ]

            result = assemble(pairs, eval_path, 42)

            self.assertEqual(len(result.rows), 1)
            self.assertEqual(result.dropped.get("near_duplicate"), 1)

    def test_shuffle_is_seeded_and_data_card_has_histogram(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            _write_eval(
                eval_path, [_eval_task("pub fn unrelated_eval() -> u8 { 7 }\n")]
            )
            pairs = [
                _pair(
                    pair_id=f"p-{index}",
                    target_code=LONG_TARGET.replace(
                        "total + 1", f"total + {index + 1}"
                    ),
                )
                for index in range(5)
            ]

            first = assemble(pairs, eval_path, 20261215)
            second = assemble(pairs, eval_path, 20261215)
            card = build_data_card(first, {"seed:missing_metadata": 2})

            self.assertEqual(
                [row["messages"][1]["content"] for row in first.rows],
                [row["messages"][1]["content"] for row in second.rows],
            )
            self.assertEqual(card["pair_count"], len(first.rows))
            self.assertEqual(sum(card["token_histogram"].values()), len(first.rows))
            self.assertEqual(card["shuffle_seed"], 20261215)
            self.assertIsNotNone(card["max_row"])
            assert card["max_row"] is not None
            max_row = card["max_row"]
            self.assertEqual(
                max_row["tokens"],
                max(
                    sum(estimate_tokens(m["content"]) for m in row["messages"])
                    for row in first.rows
                ),
            )
            self.assertEqual(card["rejection_reasons"], {"seed:missing_metadata": 2})


if __name__ == "__main__":
    unittest.main()
