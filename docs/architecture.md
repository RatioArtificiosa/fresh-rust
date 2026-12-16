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

## Threat model

Candidate Rust code, including model-generated code, is untrusted. Every
compile and test runs in a fresh throwaway directory with offline Cargo
(`CARGO_NET_OFFLINE=true`), a fixed `Cargo.toml` and dependency allowlist, and
`#![forbid(unsafe_code)]`; source and hidden-test inputs have size caps, and
compile/test subprocesses have wall-clock timeouts. Sandbox subprocesses receive
only an allowlisted environment (Windows system variables, `PATH`, `TEMP`/`TMP`,
`USERPROFILE`, `RUSTUP_HOME`, `CARGO_HOME`, processor metadata) plus
`RUSTUP_TOOLCHAIN=<pinned>` and `CARGO_NET_OFFLINE=true`; the parent environment
is never copied, so `FIREWORKS_API_KEY` and other secrets are never passed to
sandboxed builds or test binaries. Residual risk: there is no OS-level isolation
(such as a container, VM, or restricted user account) on Windows; the sandbox
relies on the Rust compiler, Cargo flags, resource limits, and environment
scrubbing rather than kernel isolation.

## Invariants

- The Rust toolchain is pinned to `1.100.1` in `rust-toolchain.toml`; code uses
  edition 2024.
- Model-generated code is treated as untrusted and runs only in the sandbox.
- Sealed evaluation data stays under `eval/sealed/` and out of git.
- Raw data dumps stay out of git; only cards and manifests are tracked.
- API keys and tokens are read from environment variables and never committed.
- Tooling runs on Windows without `make`.
