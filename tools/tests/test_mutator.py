from __future__ import annotations

import unittest

from tools.engine.mutator import TARGET_CODES, mutate_seed
from tools.engine.seed_loader import Seed

SEED_CODE = """pub fn demo_total(offset: i32) -> i32 {
    let mut map = std::collections::HashMap::new();
    map.insert("base", 2_i32);
    let values = vec![1_i32, 3_i32];
    let sum: i32 = values.iter().copied().sum();
    sum + offset + *map.get("base").unwrap_or(&0_i32)
}
"""
SEED_TESTS = """use candidate::*;
#[test]
fn totals() {
    assert_eq!(demo_total(4), 10);
}
"""


def _seed(edition: str = "2021") -> Seed:
    return Seed(
        id="mutator-test",
        source="unit-test",
        license="MIT",
        edition=edition,
        category="collections",
        code=SEED_CODE,
        tests=SEED_TESTS,
        uses_ringbuf=False,
        raw={},
    )


class MutatorTests(unittest.TestCase):
    def test_covers_all_requested_targets(self) -> None:
        report = mutate_seed(_seed())

        targets = {pair.target for pair in report.pairs}
        self.assertTrue(
            set(TARGET_CODES).issubset(targets), sorted(set(TARGET_CODES) - targets)
        )

    def test_every_pair_matches_its_target_and_has_real_diagnostics(self) -> None:
        report = mutate_seed(_seed())

        self.assertTrue(report.pairs)
        for pair in report.pairs:
            if pair.target == "async_send":
                self.assertEqual(pair.primary_code, "async_send")
            elif pair.target == "E0502/E0499":
                self.assertIn(pair.primary_code, {"E0502", "E0499"})
            elif pair.target == "E0597/E0515/E0106":
                self.assertIn(pair.primary_code, {"E0597", "E0515", "E0106"})
            else:
                self.assertEqual(pair.primary_code, pair.target)
            self.assertTrue(pair.diagnostic_json)
            self.assertIn("error", pair.diagnostic_text.lower())
            self.assertNotIn("\n", pair.root_cause)

    def test_mutations_are_deterministic(self) -> None:
        first = mutate_seed(_seed())
        second = mutate_seed(_seed())

        self.assertEqual(
            [(pair.id, pair.primary_code, pair.mutated_code) for pair in first.pairs],
            [(pair.id, pair.primary_code, pair.mutated_code) for pair in second.pairs],
        )

    def test_async_send_is_skipped_for_edition_2015(self) -> None:
        report = mutate_seed(_seed(edition="2015"))

        self.assertNotIn("async_send", {pair.target for pair in report.pairs})


if __name__ == "__main__":
    unittest.main()
