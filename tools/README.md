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

## Dev/task bank

```powershell
python tools/devbank.py --check
python tools/devbank.py --check --json
python tools/devbank.py --list
python tools/devbank.py --score predictions.jsonl
```

The dev bank (`data/devbank/tasks.jsonl`) is a small, non-sealed task set for
checkpoint checks. `--check` compiles every golden, runs its hidden tests, and
programmatically checks overlap against the sealed tasks file when present
(the sealed contents are never printed). `--score` reads a predictions JSONL
with `{"id": ..., "completion": ...}` records, extracts the first fenced Rust
block (or the raw completion), and verifies it in the sandbox. Tasks with
`"mode": "tests"` run the predicted tests against the task's golden library
code; all other tasks compile the prediction and run the task's hidden tests.

## Compiler-verified data engine

```powershell
python tools/build_dataset.py --seeds path\to\seeds.jsonl --output out\chat.jsonl
python tools/build_dataset.py --seeds-dir data\seeds --output data\raw\chat.jsonl
```

The engine lives in `tools/engine/`:

- `seed_loader.py` - validates `source`, `license`, `edition`, `category`, and
  optional v2 fields (`spec`, `mutations`, `baseline_code`, `broken_code`,
  `runner`, `task_kind`, `crate_label`, `notes`), compiles each seed with its
  own edition, and records every rejection. `--seeds-dir` loads all `*.jsonl`
  files in sorted order with cross-file duplicate-id detection.
- `operators.py` - registry of mutation operators and their target diagnostic
  groups.
- `mutator.py` - applies deterministic mutations targeting `E0308`, `E0433`,
  `E0599`, `E0277`, `E0382`, `E0502/E0499`, `E0425`,
  `E0597/E0515/E0106`, `E0596`, `E0507`, and async `Send`. Candidate
  detection masks comments, strings, and char literals so only code tokens are
  mutated, and each seed may restrict its supported operators via
  `mutations`. A mutation is kept only when rustc rejects it with the target
  diagnostic; real JSON and rendered diagnostics are stored with the pair.
- `verifier.py` - rejects `#![allow]`, `todo!()`, `unimplemented!()`, API
  deletion, and hidden tests that do not run. Seeds with `baseline_code` must
  also compile and pass the hidden tests from that baseline. Seeds with
  `broken_code` must fail to compile with at least two error diagnostics
  (multi-error repair seeds).
- `direct_pairs.py` - renders verified pairs for categories B-H: generation
  from spec, modern Rust, `ringbuf` API use, idiomatic refactor, agent-shaped
  repair transcripts (category F mutations and multi-error seeds), honesty
  ("This compiles — …"), tests/docs, and multi-error repair with the real
  compiler diagnostics. v2 task kinds (`v2_macro_impl`,
  `v2_fresh_async_const`, `v2_pin_drop`, `v2_coherence_math`,
  `v2_ringbuf_compose`) route through `build_v2_pair`; `v2_ringbuf_compose`
  uses the ringbuf crate prompt, and category A `multi_error` seeds include
  the specification with their broken code and real diagnostics.
- `assembler.py` - writes `{"messages": [...]}` chat JSONL with the fixed
  system prompt, exact and near dedup, sealed-eval overlap checks, a recorded
  shuffle seed, and a data card with token histogram and max row.
- `pipeline.py` - orchestrates seed loading, verification, category dispatch,
  assembly, and report/card output.

Verification uses the pinned `1.100.1` toolchain in throwaway offline
sandboxes. The curated `-D` lints are `warnings`, `unused`, `unused_must_use`,
`unreachable_code`, and `deprecated`; `unsafe_code` is forbidden. Standard
seeds compile with `rustc` directly using the per-seed edition. Programs that
use `ringbuf::` (or seeds with `"runner": "cargo"`, which also runs doctests)
compile through a fixed Cargo template whose only dependency is the path
dependency on `crate/`.

## Tests

```powershell
python -m unittest discover -s tools/tests -t . -v
```
