# Data

This directory tracks dataset cards, manifests, the hand-authored seed pool,
and the small non-sealed dev/task bank. Generated chat datasets, raw dumps,
and shards are intentionally excluded by `.gitignore`.

## Layout

- `cards/<dataset-id>.md` - dataset card for each registered dataset.
- `manifests/datasets.json` - manifest index read by `tools/dataset_report.py`.
- `seeds/*.jsonl` - hand-authored, original Rust seed definitions (tracked
  source inputs, one JSONL file per category).
- `devbank/tasks.jsonl` - small non-sealed task bank for checkpoint checks,
  validated and scored with `python tools/devbank.py`.

Generated training rows are written outside tracked data (for example
`data/raw/chat.jsonl`), which stays gitignored.

## Seed schema

Every seed JSONL line is one JSON object. Required fields:

- `id`: unique string identifier.
- `source`: provenance label (`synthetic` or `in-window`).
- `license`: license identifier (all current seeds are `MIT`).
- `edition`: one of `2015`, `2018`, `2021`, `2024` (the pool uses `2024`).
- `category`: task category `A` through `H`:
  - `A` error diagnosis/fix (mutation-driven compiler-error repair pairs)
  - `B` generation from specification
  - `C` modern Rust features
  - `D` `ringbuf` crate API use
  - `E` idiomatic refactor (with `baseline_code`)
  - `F` agent-shaped repair (mutation-driven transcript pairs)
  - `G` adversarial/honesty (valid code presented as broken)
  - `H` tests or docs (`task_kind`: `tests` or `docs`)
- `code`: the target/golden Rust source; must compile cleanly under the
  curated deny lints.
- `tests`: hidden `#[test]` functions that pass against `code`.

Optional fields:

- `spec`: task specification shown in the prompt (required for B–H).
- `mutations`: non-empty list of mutation operator names supported by this
  seed (used by categories A and F; see `tools/engine/operators.py`).
- `baseline_code`: compiling pre-refactor/undocumented code shown in the
  prompt (required for E, H-docs, and C modernization seeds that start from
  existing code). Hidden tests must also pass against it.
- `broken_code`: code that must fail to compile with at least two error
  diagnostics; used by `task_kind: "multi_error"` seeds (categories A and F)
  whose pair shows the broken code and the real compiler output.
- `runner`: `rustc` or `cargo`; `cargo` runs doctests as part of hidden-test
  verification (used by H-docs seeds).
- `task_kind`: `tests` or `docs` for category H; `multi_error` for
  multi-error repair seeds (categories A and F); v2 generation kinds
  `v2_macro_impl`, `v2_fresh_async_const`, `v2_pin_drop`,
  `v2_coherence_math`, and `v2_ringbuf_compose` (rendered by
  `build_v2_pair`; the ringbuf kind uses the ringbuf crate prompt).
- `crate_label`: displayed crate name for integration-test seeds (the sandbox
  compiles the library as `candidate`; the pair renders the label).
- `notes`: one-line explanation used in assistant messages (required for G).

## Manifest schema

`schema_version` is `1`. `datasets` is an array of objects:

```json
{
  "id": "compiler-verified-rust",
  "card": "cards/compiler-verified-rust.md",
  "status": "planned",
  "splits": {
    "train": { "records": 0 },
    "validation": { "records": 0 }
  }
}
```

- `id`: lowercase identifier matching `[a-z0-9][a-z0-9._-]*`; unique.
- `card`: path relative to `data/`; must stay inside `data/` and exist.
- `status`: one of `planned`, `collecting`, `verified`, `frozen`.
- `splits`: object mapping split names to objects with a non-negative integer
  `records`. Extra split metadata is allowed.

Run `python tools/dataset_report.py` to validate and summarize the manifest.

## Data rules

- Training data must be compiler-verified on the pinned Rust toolchain.
- Do not commit generated chat datasets, raw dumps, model outputs, or sealed
  evaluation data.
- Record provenance and license terms in each dataset card.
