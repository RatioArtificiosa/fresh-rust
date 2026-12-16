from __future__ import annotations

import math
import unittest

from eval.stats import mcnemar_test, wilson_interval


class StatsTests(unittest.TestCase):
    def test_wilson_interval_known_values(self) -> None:
        half = wilson_interval(50, 100)
        self.assertAlmostEqual(half.rate, 0.5)
        self.assertAlmostEqual(half.low, 0.4038, places=3)
        self.assertAlmostEqual(half.high, 0.5962, places=3)

        none = wilson_interval(0, 10)
        self.assertEqual(none.rate, 0.0)
        self.assertEqual(none.low, 0.0)
        self.assertAlmostEqual(none.high, 0.2775, places=3)

        all_pass = wilson_interval(10, 10)
        self.assertEqual(all_pass.rate, 1.0)
        self.assertAlmostEqual(all_pass.low, 0.7225, places=3)
        self.assertAlmostEqual(all_pass.high, 1.0)

        empty = wilson_interval(0, 0)
        self.assertEqual((empty.low, empty.high), (0.0, 1.0))

    def test_wilson_rejects_invalid_counts(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)
        with self.assertRaises(ValueError):
            wilson_interval(-1, 2)

    def test_mcnemar_no_discordant_pairs(self) -> None:
        result = mcnemar_test([True, False, True], [True, False, True])

        self.assertEqual(result.discordant, 0)
        self.assertEqual(result.method, "exact_binomial")
        self.assertEqual(result.p_value, 1.0)

    def test_mcnemar_exact_binomial_small_sample(self) -> None:
        base = [True] * 1 + [False] * 4
        adapter = [False] * 1 + [True] * 4
        result = mcnemar_test(base, adapter)

        self.assertEqual(result.base_pass_adapter_fail, 1)
        self.assertEqual(result.base_fail_adapter_pass, 4)
        self.assertEqual(result.discordant, 5)
        self.assertEqual(result.method, "exact_binomial")
        self.assertAlmostEqual(result.p_value, 0.375)

    def test_mcnemar_switches_to_chi_square_at_25_discordant(self) -> None:
        base = [True] * 10 + [False] * 15
        adapter = [False] * 10 + [True] * 15
        result = mcnemar_test(base, adapter)

        self.assertEqual(result.discordant, 25)
        self.assertEqual(result.method, "chi_square_continuity_corrected")
        expected_stat = ((15 - 10 - 1) ** 2) / 25
        self.assertAlmostEqual(result.statistic, expected_stat)
        self.assertAlmostEqual(
            result.p_value, math.erfc(math.sqrt(expected_stat / 2.0))
        )

    def test_mcnemar_rejects_unpaired_lengths(self) -> None:
        with self.assertRaises(ValueError):
            mcnemar_test([True], [True, False])


if __name__ == "__main__":
    unittest.main()
