#!/usr/bin/env python3
"""Merge verified seed additions with v1 rows to build the v2 training dataset.

Additions may be chat JSONL rows (optionally paired with meta JSONL) or seed
JSONL files verified by the data engine. Exact/near dedup runs against v1 and
within additions; all surviving additions are checked against all six sealed
sets with the assembler overlap checks. Removed counts are reported only; no
sealed text is printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engine import assembler
from tools.engine.pipeline import run_pipeline
from tools.final_dedup_audit import (
    SEALED_SETS,
    load_sealed_signatures,
    row_codes,
    row_hash,
)

DEFAULT_V1_DIR = REPO_ROOT / ".tmp" / "checkpoints" / "final"
DEFAULT_OUTPUT_DIR = REPO_ROOT / ".tmp" / "checkpoints" / "v2"
DEFAULT_SHUFFLE_SEED = 20261216
V1_ROWS = 1960
CATEGORY_RE = re.compile(r"^Category:\s*(.+)$", re.MULTILINE)
EDITION_RE = re.compile(r"^Edition:\s*(\d{4})\s*$", re.MULTILINE)
PRIMARY_CODE_RE = re.compile(r"^Primary diagnostic code:\s*(\S+)\s*$", re.MULTILINE)
ERROR_CODE_RE = re.compile(r"error\[([A-Z]\d+)\]")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def dedup_text_for_row(row: dict[str, Any]) -> str:
    mutated, target, has_block = row_codes(row)
    if has_block:
        return f"{mutated}\n{target}"
    messages = row.get("messages", [])
    return "\n".join(str(message.get("content", "")) for message in messages)


def derive_meta(row: dict[str, Any], index: int) -> dict[str, Any]:
    messages = row.get("messages", [])
    user = next(
        (str(m.get("content", "")) for m in messages if m.get("role") == "user"),
        "",
    )
    category_match = CATEGORY_RE.search(user)
    edition_match = EDITION_RE.search(user)
    primary_match = PRIMARY_CODE_RE.search(user)
    error_match = ERROR_CODE_RE.search(user)
    primary_code = (
        primary_match.group(1)
        if primary_match
        else (error_match.group(1) if error_match else "none")
    )
    pair_id = f"addition-{index:05d}"
    return {
        "row_index": index,
        "pair_id": pair_id,
        "seed_id": pair_id,
        "category": category_match.group(1).strip() if category_match else "unknown",
        "target": "unknown",
        "operator": "unknown",
        "primary_code": primary_code,
        "edition": edition_match.group(1) if edition_match else "2024",
        "source": "synthetic",
        "license": "MIT",
    }


def normalize_meta(
    meta: dict[str, Any] | None,
    row: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    derived = derive_meta(row, index)
    if not isinstance(meta, dict):
        return derived
    result = dict(derived)
    for key in derived:
        if key in meta and meta[key] not in (None, ""):
            result[key] = meta[key]
    result["row_index"] = index
    return result


def load_chat_additions(
    paths: list[Path],
    meta_paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    metas: list[dict[str, Any]] = []
    if meta_paths:
        for path in meta_paths:
            metas.extend(read_jsonl(path))
        if len(metas) != len(rows):
            raise SystemExit(
                f"additions meta count {len(metas)} != additions chat count {len(rows)}"
            )
    return rows, [
        normalize_meta(metas[i] if i < len(metas) else None, row, i)
        for i, row in enumerate(rows)
    ]


def load_seed_additions(
    paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="freshrust-v2-seed-") as tmp:
        empty_eval = Path(tmp) / "empty_eval.jsonl"
        empty_eval.write_text("", encoding="utf-8")
        result = run_pipeline(paths, empty_eval, 0)
    rows = list(result.assembly.rows)
    metas: list[dict[str, Any]] = []
    for index, (row, pair) in enumerate(zip(rows, result.assembly.kept_pairs)):
        metas.append(
            {
                "row_index": index,
                "pair_id": pair.id,
                "seed_id": pair.seed_id,
                "category": pair.category,
                "target": pair.target,
                "operator": pair.operator,
                "primary_code": pair.primary_code,
                "edition": pair.edition,
                "source": pair.source,
                "license": pair.license,
            }
        )
    pipeline_summary = {
        "seeds_accepted": len(result.seed_report.accepted),
        "seeds_rejected": len(result.seed_report.rejected),
        "seed_rejection_reasons": dict(
            sorted(Counter(item.reason for item in result.seed_report.rejected).items())
        ),
        "verified_targets": len(result.verified_seed_ids),
        "pairs": len(rows),
        "dropped": result.assembly.dropped,
        "rejection_reasons": result.rejection_reasons,
    }
    return rows, metas, pipeline_summary


def classify_addition_files(
    paths: list[Path],
    meta_paths: list[Path],
) -> tuple[list[Path], list[Path], list[Path]]:
    chat_paths: list[Path] = []
    seed_paths: list[Path] = []
    for path in paths:
        records = read_jsonl(path)
        if not records:
            continue
        first = records[0]
        if isinstance(first, dict) and "messages" in first:
            chat_paths.append(path)
        elif isinstance(first, dict) and "id" in first and "code" in first:
            seed_paths.append(path)
        else:
            raise SystemExit(f"unrecognized additions format: {path}")
    return chat_paths, seed_paths, meta_paths


def build_card(
    rows: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    *,
    v1_card: dict[str, Any],
    chat_hash: str,
    meta_hash: str,
    shuffle_seed: int,
    v2_report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    histogram = {label: 0 for label, _, _ in assembler.TOKEN_BUCKETS}
    max_index = 0
    max_tokens = -1
    for index, row in enumerate(rows):
        tokens = sum(
            assembler.estimate_tokens(str(message.get("content", "")))
            for message in row.get("messages", [])
        )
        for label, low, high in assembler.TOKEN_BUCKETS:
            if tokens >= low and (high is None or tokens <= high):
                histogram[label] += 1
                break
        if tokens > max_tokens:
            max_tokens = tokens
            max_index = index
    distributions: dict[str, dict[str, int]] = {}
    for field in (
        "category",
        "edition",
        "license",
        "source",
        "primary_code",
        "target",
        "operator",
    ):
        distributions[field] = dict(
            sorted(Counter(str(item.get(field, "unknown")) for item in meta).items())
        )
    max_meta = meta[max_index] if meta else {}
    max_row = {
        "row_index": max_index,
        "tokens": max_tokens,
        "pair_id": max_meta.get("pair_id"),
        "seed_id": max_meta.get("seed_id"),
        "edition": max_meta.get("edition"),
        "category": max_meta.get("category"),
        "primary_code": max_meta.get("primary_code"),
        "target": max_meta.get("target"),
    }
    card = dict(v1_card)
    card.update(
        {
            "version": f"v2:{chat_hash[:16]}",
            "chat_sha256": chat_hash,
            "meta_sha256": meta_hash,
            "pair_count": len(rows),
            "shuffle_seed": shuffle_seed,
            "token_histogram": histogram,
            "max_row": max_row,
            "distribution": distributions,
        }
    )
    eval_dedup = dict(card.get("eval_dedup", {}))
    eval_dedup["v2_merge"] = v2_report
    card["eval_dedup"] = eval_dedup
    rejection = dict(card.get("rejection_reasons", {}))
    for reason, count in v2_report["removed_counts"].items():
        rejection[f"v2:{reason}"] = count
    card["rejection_reasons"] = dict(sorted(rejection.items()))
    report = {
        "version": card["version"],
        "pair_count": len(rows),
        "chat_sha256": chat_hash,
        "meta_sha256": meta_hash,
        "shuffle_seed": shuffle_seed,
        "token_histogram": histogram,
        "max_row": max_row,
        "distribution": distributions,
        "source_counts": distributions.get("source", {}),
        "raft_rows": distributions.get("source", {}).get("raft-v1", 0),
        "v2_merge": v2_report,
    }
    return card, report


def render_card_markdown(card: dict[str, Any], report: dict[str, Any]) -> str:
    lines = [
        "# Dataset card: freshrust-compiler-verified-repairs",
        "",
        "## Identity",
        "",
        f"- **Dataset id:** `{card['dataset']}`",
        f"- **Version:** `{card.get('version', '')}`",
        f'- **Format:** chat JSONL (`{{"messages": [system, user, assistant]}}`), shuffled with seed `{card.get("shuffle_seed")}`',
        "- **Toolchain:** Rust `1.100.1`, edition `2024` for every pair",
        f"- **Record count:** {card['pair_count']} verified pairs",
        "",
        "## Source and provenance",
        "",
        "- v1 base: 1,960 compiler-verified pairs from the frozen v1 build.",
        "- v2 additions: compiler-verified pairs merged from the seed session additions.",
        "- All examples are original, hand-authored seeds written for FreshRust; provenance label `synthetic`, license `MIT`.",
        "",
        "## Deduplication and contamination checks (v2 merge)",
        "",
    ]
    v2 = report["v2_merge"]
    lines.append(f"- v1 rows: {v2['v1_rows']}")
    lines.append(f"- additions loaded: {v2['additions_loaded']}")
    lines.append("- removed counts:")
    for reason, count in sorted(v2["removed_counts"].items()):
        lines.append(f"  - `{reason}`: {count}")
    lines.append("- sealed-set checks (counts only):")
    for name, data in v2["sealed"].items():
        lines.append(
            f"  - {name}: checked {data['checked']}, removed {data['removed']}, reasons {data['reasons']}"
        )
    lines.extend(
        [
            "",
            "## Distribution",
            "",
            "| Field | Counts |",
            "| --- | --- |",
        ]
    )
    for field, counts in report["distribution"].items():
        lines.append(
            f"| {field} | " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + " |"
        )
    lines.extend(
        [
            "",
            "## Token statistics",
            "",
            "Regex lexical-token estimate (not a model tokenizer):",
            "",
            "| Bucket | Rows |",
            "| --- | --- |",
        ]
    )
    for label, count in report["token_histogram"].items():
        lines.append(f"| {label} | {count} |")
    max_row = report["max_row"]
    lines.extend(
        [
            "",
            f"Max row: {max_row['tokens']} tokens (row index {max_row['row_index']}).",
            "",
            "## Hashes",
            "",
            f"- `chat.jsonl` sha256: `{report['chat_sha256']}`",
            f"- `meta.jsonl` sha256: `{report['meta_sha256']}`",
            "",
            "## Known limitations",
            "",
            "- Token counts are lexical estimates, not the training tokenizer's counts.",
            "- Sealed evaluation files are never printed or committed; overlap checks are programmatic.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge additions into the v2 dataset")
    parser.add_argument("--v1-dir", type=Path, default=DEFAULT_V1_DIR)
    parser.add_argument("--additions", type=Path, nargs="+", required=True)
    parser.add_argument("--additions-meta", type=Path, nargs="*", default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    parser.add_argument(
        "--update-tracked",
        action="store_true",
        help="Rewrite data/cards and data/manifests with the v2 dataset metadata.",
    )
    args = parser.parse_args(argv)

    v1_rows = read_jsonl(args.v1_dir / "chat.jsonl")
    v1_meta = read_jsonl(args.v1_dir / "meta.jsonl")
    if len(v1_rows) != V1_ROWS or len(v1_meta) != V1_ROWS:
        raise SystemExit(
            f"v1 row/meta count mismatch: rows={len(v1_rows)} meta={len(v1_meta)} expected={V1_ROWS}"
        )
    v1_card_path = args.v1_dir / "card.json"
    v1_card = (
        json.loads(v1_card_path.read_text(encoding="utf-8"))
        if v1_card_path.exists()
        else {
            "dataset": "freshrust-compiler-verified-repairs",
            "format": "chat-jsonl",
            "system_prompt": assembler.SYSTEM_PROMPT,
        }
    )

    chat_paths, seed_paths, meta_paths = classify_addition_files(
        args.additions, args.additions_meta
    )
    addition_rows: list[dict[str, Any]] = []
    addition_meta: list[dict[str, Any]] = []
    pipeline_summary: dict[str, Any] | None = None
    if chat_paths:
        rows, meta = load_chat_additions(chat_paths, meta_paths)
        addition_rows.extend(rows)
        addition_meta.extend(meta)
    if seed_paths:
        rows, meta, pipeline_summary = load_seed_additions(seed_paths)
        offset = len(addition_rows)
        for item in meta:
            item["row_index"] = offset + int(item["row_index"])
        addition_rows.extend(rows)
        addition_meta.extend(meta)
    if not addition_rows:
        raise SystemExit("no addition rows found")

    v1_exact = {assembler._sha(dedup_text_for_row(row)) for row in v1_rows}
    v1_full = {row_hash(row) for row in v1_rows}
    v1_shingles = [assembler._shingle_set(dedup_text_for_row(row)) for row in v1_rows]
    add_exact: set[str] = set()
    add_full: set[str] = set()
    add_shingles: list[frozenset[str]] = []
    removed_counts: Counter[str] = Counter()

    sealed_signatures: dict[str, assembler.EvalSignatures] = {}
    for name, path, expected in SEALED_SETS:
        if not path.exists():
            raise SystemExit(f"missing sealed set {name}: {path}")
        signature, loaded = load_sealed_signatures(path)
        if loaded != expected:
            raise SystemExit(
                f"sealed set {name} has {loaded} tasks; expected {expected}"
            )
        sealed_signatures[name] = signature
    sealed_counts = {
        name: {"checked": 0, "removed": 0, "reasons": Counter()}
        for name in sealed_signatures
    }

    accepted_rows: list[dict[str, Any]] = []
    accepted_meta: list[dict[str, Any]] = []
    for index, (row, meta) in enumerate(zip(addition_rows, addition_meta)):
        text = dedup_text_for_row(row)
        dedup_hash = assembler._sha(text)
        full_hash = row_hash(row)
        shingles = assembler._shingle_set(text)
        if dedup_hash in v1_exact or full_hash in v1_full:
            removed_counts["exact_duplicate_v1"] += 1
            continue
        if any(
            assembler._jaccard(shingles, previous) >= assembler.NEAR_DUP_THRESHOLD
            for previous in v1_shingles
        ):
            removed_counts["near_duplicate_v1"] += 1
            continue
        if dedup_hash in add_exact or full_hash in add_full:
            removed_counts["exact_duplicate_additions"] += 1
            continue
        if any(
            assembler._jaccard(shingles, previous) >= assembler.NEAR_DUP_THRESHOLD
            for previous in add_shingles
        ):
            removed_counts["near_duplicate_additions"] += 1
            continue

        mutated, target, _has_block = row_codes(row)
        pair = SimpleNamespace(target_code=target, mutated_code=mutated)
        overlap_reasons: dict[str, str] = {}
        for name, signature in sealed_signatures.items():
            sealed_counts[name]["checked"] += 1
            overlap = assembler._overlaps_eval(pair, signature)
            if overlap is not None:
                sealed_counts[name]["removed"] += 1
                sealed_counts[name]["reasons"][overlap] += 1
                overlap_reasons[name] = overlap
        if overlap_reasons:
            removed_counts["sealed_overlap_unique"] += 1
            continue

        accepted_rows.append(row)
        accepted_meta.append(normalize_meta(meta, row, len(accepted_meta)))
        add_exact.add(dedup_hash)
        add_full.add(full_hash)
        add_shingles.append(shingles)

    combined_rows = list(v1_rows) + accepted_rows
    combined_meta = list(v1_meta) + accepted_meta
    combined = list(zip(combined_rows, combined_meta, strict=True))
    random.Random(args.shuffle_seed).shuffle(combined)
    final_rows = [row for row, _ in combined]
    final_meta: list[dict[str, Any]] = []
    for index, (_row, meta) in enumerate(combined):
        item = dict(meta)
        item["row_index"] = index
        final_meta.append(item)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    chat_path = output_dir / "chat.jsonl"
    meta_path = output_dir / "meta.jsonl"
    write_jsonl(chat_path, final_rows)
    write_jsonl(meta_path, final_meta)
    chat_hash = sha256_bytes(chat_path.read_bytes())
    meta_hash = sha256_bytes(meta_path.read_bytes())

    v2_report = {
        "v1_rows": len(v1_rows),
        "additions_loaded": len(addition_rows),
        "additions_accepted": len(accepted_rows),
        "final_rows": len(final_rows),
        "shuffle_seed": args.shuffle_seed,
        "removed_counts": dict(sorted(removed_counts.items())),
        "sealed": {
            name: {
                "checked": data["checked"],
                "removed": data["removed"],
                "reasons": dict(sorted(data["reasons"].items())),
            }
            for name, data in sealed_counts.items()
        },
        "pipeline_summary": pipeline_summary,
    }
    card, report = build_card(
        final_rows,
        final_meta,
        v1_card=v1_card,
        chat_hash=chat_hash,
        meta_hash=meta_hash,
        shuffle_seed=args.shuffle_seed,
        v2_report=v2_report,
    )
    (output_dir / "card.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "dedup_report.json").write_text(
        json.dumps(v2_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    if args.update_tracked:
        tracked_card = (
            REPO_ROOT
            / "data"
            / "cards"
            / "freshrust-compiler-verified-repairs.card.json"
        )
        tracked_card.write_text(
            json.dumps(card, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        tracked_md = (
            REPO_ROOT / "data" / "cards" / "freshrust-compiler-verified-repairs.md"
        )
        tracked_md.write_text(
            render_card_markdown(card, report),
            encoding="utf-8",
            newline="\n",
        )
        manifest_path = REPO_ROOT / "data" / "manifests" / "datasets.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for dataset in manifest.get("datasets", []):
            if dataset.get("id") == "freshrust-compiler-verified-repairs":
                train = dataset.setdefault("splits", {}).setdefault("train", {})
                train["records"] = len(final_rows)
                train["source_counts"] = report["source_counts"]
                train["raft_rows"] = report["raft_rows"]
                dataset["version"] = card.get("version")
                dataset["chat_sha256"] = chat_hash
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    validation_output = output_dir / "sft_format_validation.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "validate_sft_format.py"),
            "--dataset",
            str(chat_path),
            "--meta",
            str(meta_path),
            "--card",
            str(output_dir / "card.json"),
            "--skip-smoke",
            "--output",
            str(validation_output),
        ],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(
            "SFT format validation failed:\n"
            + completed.stdout
            + "\n"
            + completed.stderr
        )

    summary = {
        "output_dir": str(output_dir),
        "chat_sha256": chat_hash,
        "meta_sha256": meta_hash,
        "pair_count": len(final_rows),
        "shuffle_seed": args.shuffle_seed,
        "removed_counts": v2_report["removed_counts"],
        "sealed": v2_report["sealed"],
        "validation_errors": json.loads(
            validation_output.read_text(encoding="utf-8")
        ).get("error_count"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
