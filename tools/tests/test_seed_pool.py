from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.engine.assembler import assemble, build_data_card, build_row
from tools.engine.direct_pairs import (
    agent_pair_from_mutation,
    build_direct_pair,
    build_multi_error_pair,
    build_v2_pair,
)
from tools.engine.mutator import mutate_seed
from tools.engine.pairs import DirectPair
from tools.engine.pipeline import run_pipeline
from tools.engine.seed_loader import Seed, load_seed_file, load_seed_files
from tools.engine.verifier import verify_target

ADD_CODE = "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
ADD_TESTS = "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n"


def _seed(**overrides: object) -> dict[str, object]:
    seed: dict[str, object] = {
        "id": "seed-001",
        "source": "synthetic",
        "license": "MIT",
        "edition": "2024",
        "category": "B",
        "spec": "Return the sum of two i32 values.",
        "code": ADD_CODE,
        "tests": ADD_TESTS,
    }
    seed.update(overrides)
    return seed


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _seed_obj(**overrides: object) -> Seed:
    raw = _seed(**overrides)
    defaults: dict[str, object] = {
        "id": str(raw["id"]),
        "source": str(raw["source"]),
        "license": str(raw["license"]),
        "edition": str(raw["edition"]),
        "category": str(raw["category"]),
        "code": str(raw["code"]),
        "tests": str(raw["tests"]),
        "uses_ringbuf": False,
        "raw": raw,
        "spec": str(raw.get("spec", "")),
        "notes": str(raw.get("notes", "")),
        "task_kind": str(raw.get("task_kind", "")),
        "baseline_code": str(raw.get("baseline_code", "")),
        "runner": str(raw.get("runner", "")),
        "crate_label": str(raw.get("crate_label", "")),
        "broken_code": str(raw.get("broken_code", "")),
    }
    return Seed(**defaults)  # type: ignore[arg-type]


class SeedSchemaV2Tests(unittest.TestCase):
    def test_optional_fields_are_loaded_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seeds.jsonl"
            _write_jsonl(
                path,
                [
                    _seed(
                        id="full",
                        mutations=["int_literal_to_bool", "misspell_method"],
                        notes="adds numbers",
                        task_kind="tests",
                        crate_label="mathlib",
                        runner="rustc",
                        baseline_code=(
                            "pub fn add(a: i32, b: i32) -> i32 { return a + b; }\n"
                        ),
                    ),
                    _seed(id="bad-op", mutations=["not_a_real_operator"]),
                    _seed(id="bad-runner", runner="nightly"),
                    _seed(id="bad-label", crate_label="Not-A-Label"),
                    _seed(id="empty-mutations", mutations=[]),
                ],
            )

            report = load_seed_file(path)

            self.assertEqual([seed.id for seed in report.accepted], ["full"])
            accepted = report.accepted[0]
            self.assertEqual(
                accepted.mutations, ("int_literal_to_bool", "misspell_method")
            )
            self.assertEqual(accepted.crate_label, "mathlib")
            self.assertEqual(accepted.task_kind, "tests")
            self.assertTrue(accepted.baseline_code)
            reasons = [item.reason for item in report.rejected]
            self.assertEqual(reasons, ["invalid_schema"] * 4)

    def test_multi_file_loading_detects_cross_file_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.jsonl"
            second = Path(tmp) / "b.jsonl"
            _write_jsonl(first, [_seed(id="dup-id")])
            _write_jsonl(second, [_seed(id="dup-id"), _seed(id="unique")])

            report = load_seed_files([first, second])

            self.assertEqual(
                [seed.id for seed in report.accepted], ["dup-id", "unique"]
            )
            self.assertEqual(len(report.rejected), 1)
            self.assertEqual(report.rejected[0].reason, "duplicate_id")
            self.assertTrue(report.rejected[0].file.endswith("b.jsonl"))


class MutatorScannerTests(unittest.TestCase):
    def test_mask_preserves_offsets_and_handles_rust_lexemes(self) -> None:
        from tools.engine.mutator import _mask_non_code

        code = (
            "fn f<'a>(x: &'a str) -> char {\n"
            '    let _raw = r#"std::x .y() 9"#;\n'
            "    let _ch = '\\n';\n"
            "    let _c = 'z';\n"
            "    // std::z\n"
            "    /* outer /* std::nested */ still comment */\n"
            "    let _ = std::mem::size_of::<u8>();\n"
            "    'q'\n"
            "}\n"
        )
        masked, strings = _mask_non_code(code)

        self.assertEqual(len(masked), len(code))
        self.assertEqual(code.count("\n"), masked.count("\n"))
        self.assertIn("std::mem::size_of", masked)
        self.assertNotIn("std::x", masked)
        self.assertNotIn("std::z", masked)
        self.assertNotIn("std::nested", masked)
        self.assertIn("'a", masked)  # lifetimes remain code
        self.assertEqual(len(strings), 1)
        start, end = strings[0]
        self.assertTrue(code[start:end].startswith('r#"'))

    def test_comments_and_strings_are_not_mutated_as_code(self) -> None:
        code = (
            "// uses std::collections and .map( in a comment\n"
            "pub fn greet() -> &'static str {\n"
            "    /* std::vec::Vec and .iter() and 42 in a block comment */\n"
            '    "std::path .len() 123"\n'
            "}\n"
        )
        seed = Seed(
            id="scanner",
            source="synthetic",
            license="MIT",
            edition="2024",
            category="A",
            code=code,
            tests="use candidate::*;\n#[test]\nfn greets() { assert!(!greet().is_empty()); }\n",
            uses_ringbuf=False,
            raw={},
            mutations=("int_literal_to_bool", "break_path", "misspell_method"),
        )

        report = mutate_seed(seed)

        self.assertEqual(report.attempted, 0)
        self.assertEqual(report.pairs, ())

    def test_string_literal_operator_uses_whole_string_token(self) -> None:
        code = (
            'pub fn label() -> &\'static str {\n    "hello"\n}\n'
            'pub fn count() -> usize { "hello".len() }\n'
        )
        seed = Seed(
            id="strings",
            source="synthetic",
            license="MIT",
            edition="2024",
            category="A",
            code=code,
            tests='use candidate::*;\n#[test]\nfn labels() { assert_eq!(label(), "hello"); }\n',
            uses_ringbuf=False,
            raw={},
            mutations=("string_literal_to_int",),
        )

        report = mutate_seed(seed)

        self.assertTrue(report.pairs)
        for pair in report.pairs:
            self.assertEqual(pair.operator, "string_literal_to_int")
            self.assertEqual(pair.primary_code, "E0308")
            self.assertIn("\n    0\n", pair.mutated_code)
            self.assertNotIn('\n    "hello"\n', pair.mutated_code)

    def test_operator_allowlist_filters_candidates(self) -> None:
        code = "pub fn value() -> i32 { let n = 4_i32; n }\n"
        tests = "use candidate::*;\n#[test]\nfn values() { assert_eq!(value(), 4); }\n"
        full = Seed(
            id="full",
            source="synthetic",
            license="MIT",
            edition="2024",
            category="A",
            code=code,
            tests=tests,
            uses_ringbuf=False,
            raw={},
        )
        only_bool = Seed(
            id="only-bool",
            source="synthetic",
            license="MIT",
            edition="2024",
            category="A",
            code=code,
            tests=tests,
            uses_ringbuf=False,
            raw={},
            mutations=("int_literal_to_bool",),
        )

        full_report = mutate_seed(full)
        filtered_report = mutate_seed(only_bool)

        self.assertGreater(len(full_report.pairs), 1)
        self.assertEqual(
            {pair.operator for pair in filtered_report.pairs},
            {"int_literal_to_bool"},
        )
        self.assertEqual(
            filtered_report.attempted,
            sum(1 for c in _candidates(full) if c.operator == "int_literal_to_bool"),
        )


def _candidates(seed: Seed):  # local wrapper so the test can count expected attempts
    from tools.engine.mutator import generate_candidates

    return generate_candidates(seed)


class VerifierV2Tests(unittest.TestCase):
    def test_baseline_code_must_compile_and_pass_tests(self) -> None:
        good = _seed_obj(
            baseline_code="pub fn add(a: i32, b: i32) -> i32 { return a + b; }\n"
        )
        bad_compile = _seed_obj(baseline_code="pub fn add(a: i32) -> i32 { a }\n")
        bad_behavior = _seed_obj(
            baseline_code="pub fn add(a: i32, b: i32) -> i32 { a + b + 1 }\n"
        )

        good_result = verify_target(good)
        compile_result = verify_target(bad_compile)
        behavior_result = verify_target(bad_behavior)

        self.assertTrue(good_result.ok, good_result.reasons)
        self.assertFalse(compile_result.ok)
        self.assertIn("baseline_hidden_tests_not_run", compile_result.reasons)
        self.assertFalse(behavior_result.ok)
        self.assertIn("baseline_hidden_tests_failed", behavior_result.reasons)

    def test_cargo_runner_verifies_doctests(self) -> None:
        code = (
            "//! Adds numbers.\n"
            "/// Adds two values.\n"
            "///\n"
            "/// ```\n"
            "/// use candidate::add;\n"
            "/// assert_eq!(add(1, 2), 3);\n"
            "/// ```\n"
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        )
        seed = _seed_obj(code=code, runner="cargo")

        result = verify_target(seed)

        self.assertTrue(result.ok, result.reasons)
        self.assertEqual(result.compile_method, "cargo_ringbuf_template")
        self.assertGreaterEqual(result.tests_passed, 2)


class DirectPairTests(unittest.TestCase):
    def test_generation_pair_contains_spec_and_golden(self) -> None:
        seed = _seed_obj()
        pair = build_direct_pair(seed)

        self.assertIsInstance(pair, DirectPair)
        self.assertEqual(pair.kind, "generation")
        self.assertIn("Return the sum of two i32 values.", pair.user_message)
        self.assertIn("Edition: 2024", pair.user_message)
        self.assertIn("```rust", pair.assistant_message)
        self.assertIn(ADD_CODE.strip(), pair.assistant_message)

    def test_refactor_pair_shows_baseline_and_golden(self) -> None:
        seed = _seed_obj(
            category="E",
            baseline_code="pub fn add(a: i32, b: i32) -> i32 { return a + b; }\n",
            notes="Removed the redundant return.",
        )
        pair = build_direct_pair(seed)

        self.assertEqual(pair.kind, "refactor")
        self.assertIn("return a + b;", pair.user_message)
        self.assertIn("Removed the redundant return.", pair.assistant_message)
        self.assertEqual(pair.mutated_code, str(seed.baseline_code))

    def test_honesty_pair_starts_with_this_compiles(self) -> None:
        seed = _seed_obj(
            category="G",
            spec="error[E0308]: mismatched types: expected i32, found i32",
            notes="both parameters and the return type are i32",
        )
        pair = build_direct_pair(seed)

        self.assertEqual(pair.kind, "honesty")
        self.assertIn("This Rust code fails to compile.", pair.user_message)
        self.assertIn("Compiler output:", pair.user_message)
        self.assertTrue(pair.assistant_message.startswith("This compiles — "))
        self.assertIn("No changes are required", pair.assistant_message)

    def test_honesty_requires_notes(self) -> None:
        seed = _seed_obj(category="G", spec="error[E0308]: mismatched types")
        with self.assertRaises(ValueError):
            build_direct_pair(seed)

    def test_tests_pair_rewrites_crate_label(self) -> None:
        seed = _seed_obj(
            category="H",
            task_kind="tests",
            crate_label="mathlib",
            tests="use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n",
        )
        pair = build_direct_pair(seed)

        self.assertEqual(pair.kind, "tests")
        self.assertIn("The crate is named `mathlib`", pair.user_message)
        self.assertIn("use mathlib::*;", pair.assistant_message)
        self.assertNotIn("candidate::", pair.assistant_message)

    def test_missing_spec_is_rejected(self) -> None:
        seed = _seed_obj(spec="")
        with self.assertRaises(ValueError):
            build_direct_pair(seed)

    def test_agent_pair_uses_transcript_shape(self) -> None:
        code = "pub fn value() -> i32 { 4_i32 }\n"
        tests = "use candidate::*;\n#[test]\nfn values() { assert_eq!(value(), 4); }\n"
        seed = _seed_obj(
            category="F",
            code=code,
            tests=tests,
            spec="Write a function that returns 4.",
            mutations=("int_literal_to_bool",),
        )
        report = mutate_seed(seed)
        self.assertTrue(report.pairs)
        pair = agent_pair_from_mutation(report.pairs[0], seed)

        self.assertEqual(pair.kind, "agent_repair")
        self.assertIn("Agent transcript:", pair.user_message)
        self.assertIn("Write a function that returns 4.", pair.user_message)
        self.assertIn("Compiler output:", pair.user_message)
        self.assertTrue(pair.assistant_message.startswith("Root cause: E0308"))


class AssemblerDirectPairTests(unittest.TestCase):
    def test_direct_pair_row_and_distribution(self) -> None:
        seed = _seed_obj()
        pair = build_direct_pair(seed)
        row = build_row(pair)

        self.assertEqual(
            [message["role"] for message in row["messages"]],
            ["system", "user", "assistant"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            _write_jsonl(
                eval_path,
                [
                    {
                        "id": "EVAL-1",
                        "prompt": "unrelated",
                        "signature": "pub fn unrelated()",
                        "golden": "pub fn unrelated() -> u8 { 1 }\n",
                        "hidden_tests": "#[test] fn t() {}",
                    }
                ],
            )
            result = assemble([pair], eval_path, 3)
            card = build_data_card(result, {})

        self.assertEqual(len(result.rows), 1)
        self.assertEqual(card["distribution"]["category"], {"B": 1})
        self.assertEqual(card["distribution"]["target"], {"generation": 1})
        self.assertEqual(card["max_row"]["category"], "B")


class PipelineDispatchTests(unittest.TestCase):
    def test_direct_and_mutation_categories_produce_expected_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = root / "seeds.jsonl"
            eval_tasks = root / "eval.jsonl"
            _write_jsonl(
                seeds,
                [
                    _seed(id="gen-1", category="B"),
                    _seed(
                        id="agent-1",
                        category="F",
                        code="pub fn value() -> i32 { 4_i32 }\n",
                        tests=(
                            "use candidate::*;\n#[test]\n"
                            "fn values() { assert_eq!(value(), 4); }\n"
                        ),
                        spec="Write a function that returns 4.",
                        mutations=["int_literal_to_bool"],
                    ),
                    _seed(id="gen-missing-spec", category="B", spec=""),
                ],
            )
            _write_jsonl(
                eval_tasks,
                [
                    {
                        "id": "EVAL-1",
                        "prompt": "unrelated",
                        "signature": "pub fn unrelated()",
                        "golden": "pub fn unrelated() -> u8 { 1 }\n",
                        "hidden_tests": "#[test] fn t() {}",
                    }
                ],
            )

            result = run_pipeline(seeds, eval_tasks, 5)

        self.assertEqual(len(result.assembly.rows), 2)
        self.assertEqual(result.summary["direct_pairs"]["accepted"], 2)
        self.assertIn("direct:missing_spec", result.rejection_reasons)
        kinds = result.summary["distribution"]["target"]
        self.assertEqual(kinds, {"agent_repair": 1, "generation": 1})


class MultiErrorTests(unittest.TestCase):
    GOOD = "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
    TESTS = "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n"
    BROKEN_MULTI = (
        "pub fn add(a: i32, b: i32) -> i32 {\n"
        "    let sum: i32 = a + false;\n"
        '    sum + "0"\n'
        "}\n"
    )

    def _multi_seed(self, broken: str, **overrides: object) -> Seed:
        return _seed_obj(
            category="A",
            task_kind="multi_error",
            broken_code=broken,
            spec="Return the sum of two i32 values.",
            notes="Fixed both type mismatches.",
            **overrides,
        )

    def test_multi_error_seed_verifies_and_renders_pair(self) -> None:
        seed = self._multi_seed(self.BROKEN_MULTI)
        result = verify_target(seed)

        self.assertTrue(result.ok, result.reasons)
        self.assertIn("cannot add", result.broken_diagnostic_text)
        pair = build_multi_error_pair(seed, result.broken_diagnostic_text)

        self.assertEqual(pair.kind, "multi_error")
        self.assertIn("fails to compile with multiple errors", pair.user_message)
        self.assertIn("a + false", pair.user_message)
        self.assertIn("cannot add", pair.user_message)
        self.assertIn("Fixed both type mismatches.", pair.assistant_message)

    def test_single_error_and_compiling_broken_code_are_rejected(self) -> None:
        single = verify_target(
            self._multi_seed("pub fn add(a: i32, b: i32) -> i32 { a + false }\n")
        )
        compiles = verify_target(self._multi_seed(self.GOOD))

        self.assertFalse(single.ok)
        self.assertIn("broken_code_not_multi_error", single.reasons)
        self.assertFalse(compiles.ok)
        self.assertIn("broken_code_compiles", compiles.reasons)

    def test_pipeline_routes_multi_error_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = root / "seeds.jsonl"
            eval_tasks = root / "eval.jsonl"
            _write_jsonl(
                seeds,
                [
                    _seed(
                        id="multi-1",
                        category="A",
                        task_kind="multi_error",
                        broken_code=self.BROKEN_MULTI,
                        spec="Return the sum of two i32 values.",
                        notes="Fixed both type mismatches.",
                    )
                ],
            )
            _write_jsonl(
                eval_tasks,
                [
                    {
                        "id": "EVAL-1",
                        "prompt": "unrelated",
                        "signature": "pub fn unrelated()",
                        "golden": "pub fn unrelated() -> u8 { 1 }\n",
                        "hidden_tests": "#[test] fn t() {}",
                    }
                ],
            )

            result = run_pipeline(seeds, eval_tasks, 5)

        self.assertEqual(len(result.assembly.rows), 1)
        self.assertEqual(result.summary["distribution"]["target"], {"multi_error": 1})


class V2PairTests(unittest.TestCase):
    def test_v2_kind_renders_generation_pair(self) -> None:
        seed = _seed_obj(
            category="C",
            task_kind="v2_pin_drop",
            spec="Implement a pinned counter future with drop semantics.",
            notes="Uses Cell and PhantomPinned without unsafe code.",
        )
        pair = build_v2_pair(seed)

        self.assertEqual(pair.kind, "v2_pin_drop")
        self.assertIn("Specification:", pair.user_message)
        self.assertIn("no unsafe code", pair.user_message)
        self.assertIn("Uses Cell and PhantomPinned", pair.assistant_message)
        self.assertEqual(pair.target_code, str(seed.code))

    def test_v2_ringbuf_kind_uses_ringbuf_prompt(self) -> None:
        seed = _seed_obj(
            category="D",
            task_kind="v2_ringbuf_compose",
            spec="Compose ringbuf with a cancellation guard.",
            notes="Composes RingBuf with a drop guard.",
        )
        pair = build_v2_pair(seed)

        self.assertEqual(pair.kind, "v2_ringbuf_compose")
        self.assertTrue(pair.user_message.startswith("Use the `ringbuf` crate"))
        self.assertIn("ringbuf::RingBuf", pair.user_message)
        self.assertIn("Composes RingBuf with a drop guard.", pair.assistant_message)

    def test_v2_rejects_unknown_kind_and_missing_spec(self) -> None:
        with self.assertRaises(ValueError):
            build_v2_pair(_seed_obj(category="C", task_kind="not_v2"))
        with self.assertRaises(ValueError):
            build_v2_pair(_seed_obj(category="C", task_kind="v2_pin_drop", spec=""))


if __name__ == "__main__":
    unittest.main()
