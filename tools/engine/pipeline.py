"""End-to-end compiler-verified data engine pipeline."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.engine.assembler import AssemblyResult, PairLike, assemble, build_data_card
from tools.engine.direct_pairs import (
    AGENT_CATEGORY,
    DIRECT_CATEGORIES,
    V2_TASK_KINDS,
    agent_pair_from_mutation,
    build_direct_pair,
    build_multi_error_pair,
    build_v2_pair,
)
from tools.engine.mutator import MutationReport, mutate_seed
from tools.engine.pairs import DirectPair
from tools.engine.seed_loader import SeedLoadReport, load_seed_file, load_seed_files
from tools.engine.verifier import VerificationResult, verify_target


@dataclass(frozen=True)
class PipelineResult:
    seed_report: SeedLoadReport
    verified_seed_ids: tuple[str, ...]
    target_rejections: tuple[tuple[str, VerificationResult], ...]
    mutation_reports: tuple[MutationReport, ...]
    assembly: AssemblyResult
    rejection_reasons: dict[str, int]
    summary: dict[str, Any]
    data_card: dict[str, Any]


def _load_seeds(seeds: Path | Sequence[Path]) -> SeedLoadReport:
    if isinstance(seeds, (str, Path)):
        return load_seed_file(Path(seeds))
    return load_seed_files([Path(item) for item in seeds])


def run_pipeline(
    seeds_path: Path | Sequence[Path],
    eval_tasks_path: Path,
    shuffle_seed: int,
) -> PipelineResult:
    seed_report = _load_seeds(seeds_path)
    verified_ids: list[str] = []
    target_rejections: list[tuple[str, VerificationResult]] = []
    mutation_reports: list[MutationReport] = []
    all_pairs: list[PairLike] = []
    direct_rejections: list[tuple[str, str]] = []
    rejection_reasons: Counter[str] = Counter()
    mutation_accepted = 0
    direct_accepted = 0

    for rejection in seed_report.rejected:
        rejection_reasons[f"seed:{rejection.reason}"] += 1

    for seed in seed_report.accepted:
        verification = verify_target(seed)
        if not verification.ok:
            target_rejections.append((seed.id, verification))
            for reason in verification.reasons:
                rejection_reasons[reason] += 1
            continue
        verified_ids.append(seed.id)

        if seed.task_kind == "multi_error" and seed.broken_code:
            try:
                multi_pair = build_multi_error_pair(
                    seed, verification.broken_diagnostic_text
                )
            except ValueError as exc:
                reason = f"direct:{exc}"
                direct_rejections.append((seed.id, str(exc)))
                rejection_reasons[reason] += 1
                continue
            all_pairs.append(multi_pair)
            direct_accepted += 1
            continue

        if seed.task_kind in V2_TASK_KINDS:
            try:
                v2_pair = build_v2_pair(seed)
            except ValueError as exc:
                reason = f"direct:{exc}"
                direct_rejections.append((seed.id, str(exc)))
                rejection_reasons[reason] += 1
                continue
            all_pairs.append(v2_pair)
            direct_accepted += 1
            continue

        if seed.category in DIRECT_CATEGORIES:
            try:
                direct_pair: DirectPair = build_direct_pair(seed)
            except ValueError as exc:
                reason = f"direct:{exc}"
                direct_rejections.append((seed.id, str(exc)))
                rejection_reasons[reason] += 1
                continue
            all_pairs.append(direct_pair)
            direct_accepted += 1
            continue

        report = mutate_seed(seed)
        mutation_reports.append(report)
        mutation_accepted += len(report.pairs)
        for rejection in report.rejections:
            rejection_reasons[f"mutation:{rejection.reason}"] += 1
        if seed.category == AGENT_CATEGORY:
            for mutation_pair in report.pairs:
                all_pairs.append(agent_pair_from_mutation(mutation_pair, seed))
                direct_accepted += 1
        else:
            all_pairs.extend(report.pairs)

    assembly = assemble(all_pairs, eval_tasks_path, shuffle_seed)
    for reason, count in assembly.dropped.items():
        rejection_reasons[f"dedup:{reason}"] += count

    mutation_totals: Counter[str] = Counter()
    mutation_code_counts: Counter[str] = Counter()
    mutation_target_counts: Counter[str] = Counter()
    mutation_attempted = 0
    for report in mutation_reports:
        mutation_attempted += report.attempted
        mutation_totals.update(item.reason for item in report.rejections)
        mutation_code_counts.update(pair.primary_code for pair in report.pairs)
        mutation_target_counts.update(pair.target for pair in report.pairs)

    summary = {
        "seeds": seed_report.to_dict(),
        "verified_targets": len(verified_ids),
        "target_rejections": [
            {
                "seed_id": seed_id,
                "reasons": list(result.reasons),
                "tests_passed": result.tests_passed,
                "tests_failed": result.tests_failed,
            }
            for seed_id, result in target_rejections
        ],
        "direct_pairs": {
            "accepted": direct_accepted,
            "rejections": [
                {"seed_id": seed_id, "reason": reason}
                for seed_id, reason in direct_rejections
            ],
        },
        "mutations": {
            "attempted": mutation_attempted,
            "accepted": mutation_accepted,
            "rejected": sum(mutation_totals.values()),
            "rejection_reasons": dict(sorted(mutation_totals.items())),
            "by_primary_code": dict(sorted(mutation_code_counts.items())),
            "by_target": dict(sorted(mutation_target_counts.items())),
        },
        "assembly": {
            "pairs": len(assembly.rows),
            "eval_task_count": assembly.eval_task_count,
            "dropped": assembly.dropped,
            "shuffle_seed": assembly.shuffle_seed,
        },
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "distribution": assembly.distribution,
        "token_histogram": assembly.token_histogram,
        "max_row": assembly.max_row,
    }
    data_card = build_data_card(assembly, dict(rejection_reasons))
    return PipelineResult(
        seed_report=seed_report,
        verified_seed_ids=tuple(verified_ids),
        target_rejections=tuple(target_rejections),
        mutation_reports=tuple(mutation_reports),
        assembly=assembly,
        rejection_reasons=dict(sorted(rejection_reasons.items())),
        summary=summary,
        data_card=data_card,
    )


def write_outputs(
    result: PipelineResult,
    output_path: Path,
    data_card_path: Path,
    report_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_card_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in result.assembly.rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    data_card_path.write_text(
        json.dumps(result.data_card, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report = {
        **result.summary,
        "data_card": str(data_card_path),
        "output": str(output_path),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
