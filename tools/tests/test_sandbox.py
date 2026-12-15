from __future__ import annotations

import unittest

from tools.engine.sandbox import (
    CURATED_DENY_LINTS,
    compile_candidate,
    primary_diagnostic,
    run_hidden_tests,
)

GOOD_CODE = "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
GOOD_TESTS = "use candidate::*;\n#[test]\nfn adds() { assert_eq!(add(2, 3), 5); }\n"


class SandboxTests(unittest.TestCase):
    def test_rustc_direct_compile_and_lints(self) -> None:
        result = compile_candidate(GOOD_CODE, "2021")

        self.assertTrue(result.success)
        self.assertEqual(result.method, "rustc_direct")
        self.assertIn("warnings", CURATED_DENY_LINTS)

        warning_code = "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        warning_result = compile_candidate(
            warning_code + "fn unused_helper() {}\n", "2021"
        )
        self.assertFalse(warning_result.success)

    def test_edition_is_per_pair(self) -> None:
        async_code = "pub async fn work() {}\n"
        old_edition = compile_candidate(async_code, "2015")
        new_edition = compile_candidate(async_code, "2021")

        self.assertFalse(old_edition.success)
        self.assertTrue(new_edition.success)

    def test_compile_error_has_real_diagnostic_json_and_text(self) -> None:
        result = compile_candidate(
            'pub fn add(a: i32, b: i32) -> i32 { let _ = (a, b); "wrong" }\n', "2021"
        )

        self.assertFalse(result.success)
        primary = primary_diagnostic(result)
        self.assertIsNotNone(primary)
        assert primary is not None
        self.assertEqual(primary.code, "E0308")
        self.assertTrue(primary.raw)
        self.assertIn("mismatched types", result.diagnostic_text)

    def test_hidden_tests_run(self) -> None:
        result = run_hidden_tests(GOOD_CODE, GOOD_TESTS, "2021")

        self.assertTrue(result.ok)
        self.assertEqual(result.passed, 1)
        self.assertEqual(result.failed, 0)

    def test_no_tests_is_not_success(self) -> None:
        result = run_hidden_tests(GOOD_CODE, "use candidate::*;\n", "2021")

        self.assertFalse(result.ok)
        self.assertEqual(result.passed, 0)

    def test_ringbuf_cargo_template(self) -> None:
        code = (
            "use ringbuf::RingBuf;\n"
            "pub fn one() -> u8 {\n"
            "    let mut buffer: RingBuf<u8, 1> = RingBuf::new();\n"
            "    buffer.push(1).unwrap();\n"
            "    buffer.pop().unwrap()\n"
            "}\n"
        )
        tests = (
            "use candidate::*;\n#[test]\nfn uses_ringbuf() { assert_eq!(one(), 1); }\n"
        )
        compile_result = compile_candidate(code, "2021", uses_ringbuf=True)
        test_result = run_hidden_tests(code, tests, "2021", uses_ringbuf=True)

        self.assertTrue(compile_result.success)
        self.assertEqual(compile_result.method, "cargo_ringbuf_template")
        self.assertTrue(test_result.ok)
        self.assertEqual(test_result.method, "cargo_ringbuf_template")


if __name__ == "__main__":
    unittest.main()
