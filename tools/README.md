# Tools

Windows-safe Python entry points. The scripts use only the Python standard
library and can be run from any working directory.

## Dataset report

```powershell
python tools/dataset_report.py
python tools/dataset_report.py --json
python tools/dataset_report.py --data-dir path\to\data
```

Validates `data/manifests/datasets.json` and prints dataset and record totals.
Exits `0` when valid and `1` when validation fails.

## Evaluation

```powershell
python tools/eval.py --check
python tools/eval.py --check --json
python tools/eval.py --check --sealed-dir path\to\sealed
```

Runs evaluation preflight checks. Scoring commands are added with the sealed
harness.

## Compiler-verified data engine

```powershell
python tools/build_dataset.py --seeds path\to\seeds.jsonl --output out\chat.jsonl
```

The engine lives in `tools/engine/`:

- `seed_loader.py` - validates `source`, `license`, `edition`, and `category`
  metadata, compiles each seed with its own edition, and records every
  rejection.
- `mutator.py` - applies deterministic mutations targeting `E0308`, `E0433`,
  `E0599`, `E0277`, `E0382`, `E0502/E0499`, `E0425`,
  `E0597/E0515/E0106`, `E0596`, `E0507`, and async `Send`. A mutation is kept
  only when rustc rejects it with the target diagnostic; real JSON and rendered
  diagnostics are stored with the pair.
- `verifier.py` - rejects `#![allow]`, `todo!()`, `unimplemented!()`, API
  deletion, and hidden tests that do not run.
- `assembler.py` - writes `{"messages": [...]}` chat JSONL with the fixed
  system prompt, exact and near dedup, sealed-eval overlap checks, a recorded
  shuffle seed, and a data card with token histogram and max row.

Verification uses the pinned `1.100.1` toolchain in throwaway offline
sandboxes. The curated `-D` lints are `warnings`, `unused`, `unused_must_use`,
`unreachable_code`, and `deprecated`; `unsafe_code` is forbidden. Standard
seeds compile with `rustc` directly using the per-seed edition. Programs that
use `ringbuf::` compile through a fixed Cargo template whose only dependency is
the path dependency on `crate/`.

## Tests

```powershell
python -m unittest discover -s tools/tests -t . -v
```
