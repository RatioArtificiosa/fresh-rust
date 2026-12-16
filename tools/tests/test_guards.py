from __future__ import annotations

import unittest

from tools.engine.guards import guard_clean, guard_violations
from tools.engine.verifier import forbidden_constructs


class GuardTests(unittest.TestCase):
    def test_rejects_inner_and_outer_allow(self) -> None:
        self.assertEqual(
            guard_violations("#![allow(dead_code)]\npub fn f() {}\n"),
            ("inner_allow_attribute",),
        )
        self.assertEqual(
            guard_violations("#[allow(dead_code)]\npub fn f() {}\n"),
            ("outer_allow_attribute",),
        )
        self.assertEqual(
            guard_violations("# [ allow ( dead_code ) ]\npub fn f() {}\n"),
            ("outer_allow_attribute",),
        )
        self.assertEqual(
            guard_violations("#![allow(unused)]\n#[allow(dead_code)]\npub fn f() {}\n"),
            ("inner_allow_attribute", "outer_allow_attribute"),
        )

    def test_expect_is_permitted(self) -> None:
        code = "#[expect(dead_code)]\nfn helper() {}\npub fn f() {}\n"

        self.assertTrue(guard_clean(code))
        self.assertEqual(guard_violations(code), ())
        self.assertEqual(forbidden_constructs(code), [])

    def test_masked_strings_comments_and_chars_do_not_false_positive(self) -> None:
        code = (
            "// #[allow(dead_code)]\n"
            "/* #![allow(unused)] #[allow(unused)] */\n"
            "pub fn f() -> &'static str {\n"
            '    let _raw = r#"#[allow(dead_code)]"#;\n'
            '    let _normal = "#![allow(unused)]";\n'
            '    let _byte = b"#[allow(unused)]";\n'
            "    let _char = '#';\n"
            '    "#[allow(dead_code)]"\n'
            "}\n"
        )

        self.assertTrue(guard_clean(code))
        self.assertEqual(guard_violations(code), ())

    def test_todo_and_unimplemented_checked_on_masked_source(self) -> None:
        self.assertIn(
            "todo_or_unimplemented_macro",
            guard_violations("pub fn f() { todo!() }\n"),
        )
        self.assertIn(
            "todo_or_unimplemented_macro",
            guard_violations("pub fn f() { unimplemented!() }\n"),
        )
        self.assertTrue(guard_clean('pub fn f() -> &\'static str { "todo!()" }\n'))

    def test_verifier_rejects_outer_allow(self) -> None:
        reasons = forbidden_constructs("#[allow(dead_code)]\npub fn f() {}\n")

        self.assertIn("outer_allow_attribute", reasons)


if __name__ == "__main__":
    unittest.main()
