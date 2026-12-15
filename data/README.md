# Data

This directory tracks dataset cards and manifests. Raw data dumps, shards, and
generated examples are intentionally excluded by `.gitignore`.

## Layout

- `cards/<dataset-id>.md` - dataset card for each registered dataset.
- `manifests/datasets.json` - manifest index read by `tools/dataset_report.py`.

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
- Do not commit raw dumps, model outputs, or sealed evaluation data.
- Record provenance and license terms in each dataset card.
