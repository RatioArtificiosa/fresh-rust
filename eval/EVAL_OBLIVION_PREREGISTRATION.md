# Eval-Oblivion pre-registration

Recorded on 2026-12-15 before the Eval-Oblivion baseline run.

## Sealed set

- Location: `eval/sealed-oblivion/` (gitignored; never pushed).
- Size: 60 tasks.
- Committed artifact: `eval/SEALED_OBLIVION_SET.sha256` (aggregate manifest
  hash only).
- Whole-set difficulty target: base model pass rate below 50%.

## Design principle (pre-registered)

Every task stacks at least three interacting constraints and at least one of
{Pin/async cancellation, multi-error repair, macro hygiene}; categories 2 and
3 stack at least two. Every specification is multi-step, where later
requirements constrain earlier design choices; hidden tests probe edge
sequences and interruption points, never happy path only; no task is solvable
by a memorized template alone. All goldens are feasible in safe Rust: Pin
projection only via Unpin fields, Pin::get_mut/as_mut, or Pin<Box<dyn Future>>
storage — never require unsafe projection. Solutions are a single `src/lib.rs`
(modules inside it allowed).

## Dependency scaffold

- Fixed Cargo.toml/dependency allowlist per task: `std` plus the local
  repository path crate `ringbuf` and, for docs-only tasks, the local invented
  `oblivion_api` crate. No external or crates.io dependencies.
- Each docs-only task prompt carries the `oblivion_api` API docs excerpt; only
  documented methods exist.
- Solutions are a single `src/lib.rs` against that scaffold.

## Pre-registered categories

| Tier | Category | Tasks |
| --- | --- | ---: |
| 1 | Cancellation-safe async state machines | 20 |
| 2 | Multi-error repair, stacked | 20 |
| 3 | Macro-generated async/trait impls | 10 |
| 4 | Fresh-API + async + const stacked | 10 |

## Category constraints

- Category 1 pins required wake behavior in every prompt where hidden tests
  assert exact wake counts. Hidden tests poll manually with a counting waker,
  cancel/drop at every poll stage, and assert exact state, outputs, and wake
  counts. Each task also includes a broken attempt with real captured
  diagnostics (multi-error repair constraint) alongside ringbuf/const/lifetime
  constraints.
- Category 2 broken attempts contain 5–6 interacting coded rustc errors
  spanning at least three of {async/Pin, lifetimes, macros, traits,
  const-generics}, with real captured diagnostics included and a potentially
  misleading first diagnostic. Repaired code must pass behavioral sequence
  tests.
- Category 3 uses macro_rules TT munchers generating Future and trait impls for
  generic/concrete types, hygiene traps with caller-scope names, fragment
  specifiers, and `$crate` correctness, paired with async/Pin polling.
- Category 4 uses `oblivion_api::Reservation` (docs-only, transactional
  invariants and rollback), cancellation-safe async composition over
  `RingBuf<u8, N>` const-generic capacities, stable const mechanisms only,
  long hidden operation sequences, rollback checks, and cancellation at every
  stage. Each task also includes a broken attempt with real diagnostics.

## Acceptance rules

1. Every retained task pins an exact public signature, has hidden tests, and
   has a golden solution that compiles and passes in a throwaway offline
   sandbox on `1.100.1`, edition 2024, fixed dependency allowlist, curated deny
   lints, and 30-second timeout.
2. Every retained task has a deliberately broken mutation whose hidden tests
   fail. Tasks failing golden or mutation checks are dropped before sealing.
3. Goldens and mutations contain no `#![allow]`, `todo!()`, or
   `unimplemented!()`; `unsafe_code` is forbidden.
4. Every compiler-verified task is retained. Tasks are never selected,
   replaced, edited, or removed based on any model's outcomes.
5. Difficulty decisions are whole-set only.
6. Decontamination runs from the eval side only against Eval-Core, Eval-Hard,
   Eval-Extreme, Eval-Titan, Eval-Abyss, the training seed dataset, and the
   devbank using exact and near-duplicate checks on prompt, signature, and
   golden code. Overlapping tasks are removed before sealing and the removed
   count is recorded. The seed session never sees Eval-Oblivion.
7. Baseline model is `accounts/fireworks/models/glm-5p3-flash` with
   `temperature=0`, `max_tokens=8192`, `reasoning_effort=high`, and `top_p=1`,
   using the same system prompt and code extraction rule as Eval-Abyss.
8. No training begins until the user confirms all baselines.
9. Commits use explicit paths only; `git add -A` is never used, and no commit
   is made while the seed session is mid-commit.
