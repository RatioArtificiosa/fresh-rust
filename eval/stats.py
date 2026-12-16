"""Statistical helpers for FreshRust evaluation reporting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

WILSON_Z_95 = 1.959963984540054
MCNEMAR_EXACT_THRESHOLD = 25


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score interval for a binomial proportion."""

    successes: int
    trials: int
    rate: float
    low: float
    high: float


@dataclass(frozen=True)
class McNemarResult:
    """McNemar test of paired binary outcomes."""

    base_pass_adapter_fail: int
    base_fail_adapter_pass: int
    discordant: int
    method: str
    statistic: float
    p_value: float


def wilson_interval(
    successes: int,
    trials: int,
    *,
    z: float = WILSON_Z_95,
) -> WilsonInterval:
    """Return the Wilson score interval for successes/trials at confidence z."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"invalid counts: successes={successes}, trials={trials}")
    if trials == 0:
        return WilsonInterval(successes=0, trials=0, rate=0.0, low=0.0, high=1.0)
    rate = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (rate + z2 / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt((rate * (1.0 - rate) + z2 / (4.0 * trials)) / trials)
        / denominator
    )
    return WilsonInterval(
        successes=successes,
        trials=trials,
        rate=rate,
        low=max(0.0, center - margin),
        high=min(1.0, center + margin),
    )


def _binomial_pmf(n: int, k: int) -> float:
    return math.comb(n, k) / (2**n)


def mcnemar_test(
    base_outcomes: Sequence[bool],
    adapter_outcomes: Sequence[bool],
) -> McNemarResult:
    """Run McNemar's test on paired per-task base/adapter outcomes.

    Exact two-sided binomial when discordant pairs < 25, otherwise the
    continuity-corrected chi-square approximation with 1 degree of freedom.
    """
    if len(base_outcomes) != len(adapter_outcomes):
        raise ValueError(
            "paired outcomes must have equal length: "
            f"{len(base_outcomes)} != {len(adapter_outcomes)}"
        )
    base_pass_adapter_fail = 0
    base_fail_adapter_pass = 0
    for base_ok, adapter_ok in zip(base_outcomes, adapter_outcomes):
        base_bool = bool(base_ok)
        adapter_bool = bool(adapter_ok)
        if base_bool and not adapter_bool:
            base_pass_adapter_fail += 1
        elif not base_bool and adapter_bool:
            base_fail_adapter_pass += 1
    discordant = base_pass_adapter_fail + base_fail_adapter_pass
    if discordant == 0:
        return McNemarResult(
            base_pass_adapter_fail=0,
            base_fail_adapter_pass=0,
            discordant=0,
            method="exact_binomial",
            statistic=0.0,
            p_value=1.0,
        )
    if discordant < MCNEMAR_EXACT_THRESHOLD:
        smaller = min(base_pass_adapter_fail, base_fail_adapter_pass)
        tail = sum(_binomial_pmf(discordant, k) for k in range(smaller + 1))
        p_value = min(1.0, 2.0 * tail)
        statistic = float(min(base_pass_adapter_fail, base_fail_adapter_pass))
        return McNemarResult(
            base_pass_adapter_fail=base_pass_adapter_fail,
            base_fail_adapter_pass=base_fail_adapter_pass,
            discordant=discordant,
            method="exact_binomial",
            statistic=statistic,
            p_value=p_value,
        )
    difference = abs(base_pass_adapter_fail - base_fail_adapter_pass)
    chi_square = ((difference - 1.0) ** 2) / discordant
    p_value = math.erfc(math.sqrt(chi_square / 2.0))
    return McNemarResult(
        base_pass_adapter_fail=base_pass_adapter_fail,
        base_fail_adapter_pass=base_fail_adapter_pass,
        discordant=discordant,
        method="chi_square_continuity_corrected",
        statistic=chi_square,
        p_value=p_value,
    )
