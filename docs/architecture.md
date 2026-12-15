# Architecture

> Status: scaffold. Components marked "planned" are not implemented yet.

## System context

FreshRust produces a Rust-specialist LoRA adapter for GLM 5.3 Flash. Training
examples come only from compiler-verified Rust programs; evaluation uses a
sealed held-out set that is never committed.

## Components

| Component | Location | Current state |
| --- | --- | --- |
| Ring-buffer crate | `crate/` | `ringbuf`: `no_std`, const-generic, fixed-capacity FIFO buffer, tested with Rust 1.100.1, edition 2024 |
| Data engine | `tools/engine/` | Implemented: seed loader, deterministic mutator, verifier, assembler, tests |
| Dataset report | `tools/dataset_report.py` | Implemented manifest validation and summary |
| Evaluation harness | `eval/` and `tools/eval.py` | Preflight implemented; scoring planned |
| Data metadata | `data/` | Manifest index and dataset-card conventions in place |
| Sealed evaluation set | `eval/sealed/` | Gitignored; not present in the repository |

## Data flow (planned)

1. Candidate Rust programs are generated or collected.
2. A sandbox compiles and runs each candidate with the pinned toolchain, a
   fixed `Cargo.toml`, an allowlisted dependency set, resource limits, and
   `#![forbid(unsafe_code)]` by default.
3. Only compiler-verified examples enter the training data pipeline.
4. Dataset cards and manifests record provenance, counts, and checksums.
5. The LoRA adapter is trained and evaluated against the sealed held-out set.
6. Reported metrics link to reproducible commands and artifacts.

## Invariants

- The Rust toolchain is pinned to `1.100.1` in `rust-toolchain.toml`; code uses
  edition 2024.
- Model-generated code is treated as untrusted and runs only in the sandbox.
- Sealed evaluation data stays under `eval/sealed/` and out of git.
- Raw data dumps stay out of git; only cards and manifests are tracked.
- API keys and tokens are read from environment variables and never committed.
- Tooling runs on Windows without `make`.
