# Dataset card: freshrust-compiler-verified-repairs

## Identity

- **Dataset id:** `freshrust-compiler-verified-repairs`
- **Version:** `final:352016ad358db452`
- **Format:** chat JSONL (`{"messages": [system, user, assistant]}`), shuffled with seed `20261215`
- **Toolchain:** Rust `1.100.1`, edition `2024` for every pair
- **Record count:** 1,960 verified pairs

## Source and provenance

- All examples are original, hand-authored seeds (`data/seeds/*.jsonl`) written
  for FreshRust. No code was copied from external crates, websites, or model
  memory.
- Provenance label on every seed and pair: `synthetic` (all seeds).
- License on every seed and pair: `MIT` (same as the repository).
- Seed pool: 1,625 seeds across categories A-H, all compiler-verified.

## Collection and filtering method

1. Seeds are hand-authored in category batches with a spec comment, code,
   hidden tests, supported mutation operators, and provenance/license metadata.
2. `tools/engine/seed_loader.py` validates metadata and compiles every seed in
   an offline throwaway sandbox with the pinned toolchain.
3. `tools/engine/verifier.py` compiles the target, runs hidden tests, checks
   optional `baseline_code` (must also compile and pass), and for multi-error
   seeds compiles `broken_code` (must fail with at least two error diagnostics).
   Forbidden constructs (`#![allow]`, `todo!()`, `unimplemented!()`, `unsafe`,
   API deletion) are rejected.
4. Category A and F seeds are mutated deterministically by
   `tools/engine/mutator.py`; a mutation is kept only when rustc rejects it with
   the target diagnostic code and the real diagnostic JSON/text is stored.
5. Categories B-H are rendered directly by `tools/engine/direct_pairs.py` after
   verification.
6. `tools/engine/assembler.py` applies exact and near-duplicate dedup (4-token
   shingle Jaccard >= 0.85) and programmatic sealed-eval overlap checks
   (normalized golden hash and Jaccard >= 0.80 against the sealed tasks file),
   then shuffles with the recorded seed.

## Verification results (final build)

- Seeds accepted: 1,625 / 1,625; rejected: 0.
- Verified targets: 1,625; target rejections: 0.
- Mutation attempts: 947; accepted: 835; rejected: 112
  (110 `wrong_error_code`, 2 `no_coded_diagnostic`; all recorded, none silent).
- Direct pairs accepted: 1,526; direct rejections: 0.
- Assembly: 1,960 verified pairs after dedup (247 near-duplicates and 7 sealed
  exact-overlap pairs dropped at build time; final six-set audit removed 1
  additional Eval-Hard exact-overlap pair).

## Distribution

| Category | Pairs | Share | Notes |
| --- | --- | --- | --- |
| A error diagnosis/fix | 622 | 31.7% | 459 mutation pairs (E0308 220, E0599 58, E0433 52, E0277 75, other 54) + 163 multi-error repair pairs |
| B generation from spec | 310 | 15.8% | 1 pair per seed |
| C modern Rust | 390 | 19.9% | let-chains, LazyLock, `#[expect]`, async closures, `core::error::Error`, never type, const generics, macro hygiene (50), Pin/async cancellation (50) |
| D ringbuf / fresh API | 156 | 8.0% | ringbuf + async/Pin/cancellation stacks (70), ringbuf API maintenance, documented std APIs |
| E idiomatic refactor | 97 | 4.9% | includes async/Pin and macro-hygiene refactors |
| F agent-shaped repair | 249 | 12.7% | 120 agent multi-error pairs + 129 agent repair pairs (mutation-driven) |
| G adversarial/honesty | 78 | 4.0% | valid code presented as broken; assistant replies "This compiles — …" |
| H tests/docs | 58 | 3.0% | 34 integration-test tasks, 24 documentation tasks with verified doctests |

Curriculum weighting toward measured blind spots:

- Pin/async cancellation (4/12): stacked through C (50), D (70 ringbuf+async/Pin),
  E (~35), F (~90 agent multi-error), G (26), H (~28), and A multi-error seeds.
- Multi-error repair (4/12): 163 A multi-error pairs + 120 F agent multi-error
  pairs = 283 pairs (14.4% of the dataset).
- Macro hygiene (6/10): C (50), E (~20), F (~35), G (26), H (~14), A (~12).

Primary diagnostic codes (all pairs): `E0308` 220, `E0599` 58, `E0433` 52,
`E0277` 75, `E0502/E0499` 14, `E0597/E0515/E0106` 10, `E0382` 7, `E0425` 6,
`E0507` 5, `E0596` 5, `async_send` 7, `none` (direct pairs) 1,501.

Editions: 2024 = 1,960. Sources: synthetic = 1,960. Licenses: MIT = 1,960.

## Deduplication and contamination checks

- Exact dedup: normalized SHA-256 of pair text.
- Near dedup: 4-token shingle Jaccard >= 0.85 (247 dropped).
- Sealed eval overlap at seed-build time: programmatic normalized golden hash and
  Jaccard >= 0.80 against Eval-Core via the assembler (7 dropped).
- Final six-set assembler audit before training: Core 140, Hard 60, Extreme 60,
  Titan 100, Abyss 100, Oblivion 60. 1,961 rows checked; 1 exact-overlap row
  removed from Eval-Hard; smoke subset 50 rows checked, 0 removed. Final row
  count: 1,960. No sealed text was printed or written into tracked files.
- The non-sealed dev/task bank (`data/devbank/tasks.jsonl`, 24 tasks) is checked
  for overlap against the sealed tasks file programmatically and is not used for
  training.

## Token statistics

Regex lexical-token estimate (not a model tokenizer):

| Bucket | Rows |
| --- | --- |
| 0-128 | 0 |
| 129-256 | 205 |
| 257-512 | 1,194 |
| 513-1024 | 528 |
| 1025-2048 | 33 |
| 2049-4096 | 0 |
| 4097+ | 0 |

Max row: 1,687 tokens (row index 1893). Smoke subset (50 pairs, sha256
`647c7096b11f57ca31b888175a9dc5631d3ac130a542f9b0587593855e8fefc1`): max row 1,039 tokens, zero rows
above the 4,096 recipe limit.

## Hashes

- `chat.jsonl` sha256: `352016ad358db4523578c5e5fa32615c623514593440c9a0c815ea58b925db94`
- Machine data card sha256: `faad9bf21e3984bd89c1f3036f350160e657dcfddd4c07792fbd91774f1d1aa6`
- Report sha256: `ad6f600dcbf58b4f1a0fd21c9fc0a4ba01508e2ce38584a6167d5d7c198a7118`

## Known limitations

- Token counts are lexical estimates, not the training tokenizer's counts.
- Final dedup was rerun against all six sealed sets before training (1 row removed).
- Mutation seeds are frequency-weighted toward E0308/E0433/E0599/E0277; other
  diagnostic classes appear at maintenance share.
- Generation/tests/docs pairs have one hidden test suite each; behavioral
  coverage is bounded by that suite.
