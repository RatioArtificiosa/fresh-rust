"""End-to-end compiler-verified data engine pipeline."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.engine.assembler import AssemblyResult, assemble, build_data_card
from tools.engine.mutator import MutationPair, MutationReport, mutate_seed
from tools.engine.seed_loader import SeedLoadReport, load_seed_file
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


def run_pipeline(
    seeds_path: Path,
    eval_tasks_path: Path,
    shuffle_seed: int,
) -> PipelineResult:
    seed_report = load_seed_file(seeds_path)
    verified_ids: list[str] = []
    target_rejections: list[tuple[str, VerificationResult]] = []
    mutation_reports: list[MutationReport] = []
    pairs: list[MutationPair] = []
    rejection_reasons: Counter[str] = Counter()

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
        report = mutate_seed(seed)
        mutation_reports.append(report)
        pairs.extend(report.pairs)
        for rejection in report.rejections:
            rejection_reasons[f"mutation:{rejection.reason}"] += 1

    assembly = assemble(pairs, eval_tasks_path, shuffle_seed)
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
        "mutations": {
            "attempted": mutation_attempted,
            "accepted": len(pairs),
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
