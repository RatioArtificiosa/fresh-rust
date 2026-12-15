from __future__ import annotations

import unittest

from tools.engine.seed_loader import Seed
from tools.engine.verifier import (
    deleted_api_items,
    verify_mutation_integrity,
    verify_target,
)


def _seed(
    code: str = "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
    tests: str = (
        "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n"
    ),
    *,
    edition: str = "2021",
    uses_ringbuf: bool = False,
) -> Seed:
    return Seed(
        id="verify-test",
        source="unit-test",
        license="MIT",
        edition=edition,
        category="basics",
        code=code,
        tests=tests,
        uses_ringbuf=uses_ringbuf,
        raw={},
    )


class VerifierTests(unittest.TestCase):
    def test_target_verifies(self) -> None:
        result = verify_target(_seed())

        self.assertTrue(result.ok)
        self.assertEqual(result.tests_passed, 1)
        self.assertEqual(result.tests_failed, 0)

    def test_rejects_inner_allow_and_unfinished_macros(self) -> None:
        allow = verify_target(
            _seed(
                code="#![allow(dead_code)]\npub fn add(a: i32, b: i32) -> i32 { a + b }\n"
            )
        )
        todo = verify_target(
            _seed(code="pub fn add(a: i32, b: i32) -> i32 { todo!() }\n")
        )
        unimplemented = verify_target(
            _seed(code="pub fn add(a: i32, b: i32) -> i32 { unimplemented!() }\n")
        )

        self.assertFalse(allow.ok)
        self.assertIn("target:inner_allow_attribute", allow.reasons)
        self.assertFalse(todo.ok)
        self.assertIn("target:todo_or_unimplemented_macro", todo.reasons)
        self.assertFalse(unimplemented.ok)
        self.assertIn("target:todo_or_unimplemented_macro", unimplemented.reasons)

    def test_rejects_failing_and_missing_hidden_tests(self) -> None:
        failing = verify_target(
            _seed(
                tests=(
                    "use candidate::*;\n"
                    "#[test]\n"
                    "fn wrong() { assert_eq!(add(2, 3), 6); }\n"
                )
            )
        )
        missing = verify_target(_seed(tests="use candidate::*;\n"))

        self.assertFalse(failing.ok)
        self.assertIn("hidden_tests_failed", failing.reasons)
        self.assertFalse(missing.ok)
        self.assertIn("hidden_tests_not_run", missing.reasons)
        self.assertIn("no_tests_executed", missing.reasons)

    def test_rejects_api_deletion(self) -> None:
        target = (
            "pub fn keep(a: i32) -> i32 { a }\npub fn remove(a: i32) -> i32 { a }\n"
        )
        mutated = "pub fn keep(a: i32) -> i32 { a }\n"

        self.assertEqual(deleted_api_items(target, mutated), {"fn:remove"})
        reasons = verify_mutation_integrity(_seed(code=target), mutated)
        self.assertIn("api_deleted:fn:remove", reasons)

    def test_rejects_forbidden_mutation_construct(self) -> None:
        target = "pub fn keep(a: i32) -> i32 { a }\n"
        mutated = "#![allow(dead_code)]\npub fn keep(a: i32) -> i32 { a }\n"

        reasons = verify_mutation_integrity(_seed(code=target), mutated)

        self.assertIn("mutation:inner_allow_attribute", reasons)

    def test_ringbuf_target_verifies_through_cargo_template(self) -> None:
        code = (
            "use ringbuf::RingBuf;\n"
            "pub fn roundtrip(value: u8) -> Option<u8> {\n"
            "    let mut buffer: RingBuf<u8, 2> = RingBuf::new();\n"
            "    buffer.push(value).ok()?;\n"
            "    buffer.pop()\n"
            "}\n"
        )
        tests = (
            "use candidate::*;\n"
            "#[test]\n"
            "fn roundtrips() { assert_eq!(roundtrip(9), Some(9)); }\n"
        )
        result = verify_target(_seed(code=code, tests=tests, uses_ringbuf=True))

        self.assertTrue(result.ok)
        self.assertEqual(result.compile_method, "cargo_ringbuf_template")
        self.assertEqual(result.tests_passed, 1)


if __name__ == "__main__":
    unittest.main()
