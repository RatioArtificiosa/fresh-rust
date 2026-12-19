# FreshRust

FreshRust is a Rust-specialist LoRA (low-rank adaptation) adapter for GLM 5.3
Flash, built during the Fireworks Nexus buildathon (December 14-20, 2026). The
adapter is trained only on compiler-verified Rust data and evaluated on a
sealed, held-out evaluation set.

> Status: version 1 trained and measured. On the sealed, held out evaluation set, FreshRust v1 solved 431 of 520 tasks, up from 393 of 520 for the guarded GLM 5.3 Flash baseline. On the hardest set it solved 44 of 60, up from 20 of 60. A version 2 trained on additional compiler verified seed examples is in training; its numbers will be added only if it beats v1 on the identical sealed evaluation.

## Goals

- Produce Rust code that compiles with the pinned toolchain: Rust 1.100.1,
  edition 2024.
- Train only on examples that have passed compiler verification in a sandbox.
- Keep the held-out evaluation set sealed and excluded from git.
- Make every reported number reproducible from a command in this repository.

## Repository layout

| Path | Purpose |
| --- | --- |
| `crate/` | `ringbuf`, the `no_std`, const-generic, fixed-capacity ring-buffer crate used as a build and verification target |
| `tools/` | Windows-safe Python entry points and the compiler-verified data engine |
| `eval/` | Evaluation harness; `eval/sealed/` is gitignored and must never be committed |
| `data/` | Dataset cards and manifests only; raw data dumps are gitignored |
| `docs/` | Architecture, data, and evaluation documentation |

## Quick start

The project uses Python's standard library for tooling and does not require
`make`.

```powershell
python tools/dataset_report.py
python tools/eval.py --check
cargo test --manifest-path crate/Cargo.toml
```

The pinned Rust toolchain is declared in `rust-toolchain.toml` and is installed
by rustup on first use.

## Data and evaluation integrity

- Model-generated code is untrusted. It is compiled and executed only in a
  sandbox with no network access, a fixed `Cargo.toml`, an allowlisted set of
  dependencies, resource limits, and `#![forbid(unsafe_code)]` by default.
- Sealed evaluation data lives under `eval/sealed/` and is excluded by
  `.gitignore`. Do not commit it, copy it into prompts, or use it for training.
- Secrets are read from environment variables. Do not commit `.env` files or
  keys.

## Prior work

None. FreshRust was built during the Fireworks Nexus buildathon, December 14 to 20, 2026. It is not a fork and did not start from a starter project. The base model is GLM 5.3 Flash on Fireworks, and the adapter was trained with LoRA supervised fine tuning on the Fireworks free tier.

## AI-assistance disclosure

FreshRust was built with AI assistance under my direction. Grok Build coding agent sessions powered through Fireworks Nexus wrote and checked the data generation, training, and evaluation code, and an AI assistant helped with planning and review. Every training example had to pass the Rust 1.100.1 compiler, clippy, and tests before it counted. The sealed evaluation sets were baselined before training and were never used as training data.

## License

FreshRust is released under the [MIT License](LICENSE). Third-party datasets,
models, and tools remain subject to their own licenses and terms.
