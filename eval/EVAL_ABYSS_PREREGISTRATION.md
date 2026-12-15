# Eval-Abyss pre-registration

Recorded on 2026-12-15 before the Eval-Abyss baseline run.

## Sealed set

- Location: `eval/sealed-abyss/` (gitignored; never pushed).
- Size: 100 tasks.
- Committed artifact: `eval/SEALED_ABYSS_SET.sha256` (aggregate manifest
  hash only).
- Target: base model pass rate below 50% as a whole-set difficulty decision.

## Pre-registered categories

| Tier | Category | Tasks |
| --- | --- | ---: |
| 1 | Const-generic mathematics | 16 |
| 2 | Fresh-API state machines | 16 |
| 3 | Lifetime/variance/drop-check | 12 |
| 4 | Pin/async cancellation | 12 |
| 5 | Trait coherence | 10 |
| 6 | Macro hygiene | 10 |
| 7 | Multi-error repair | 12 |
| 8 | Modern Rust 1.98-1.100 | 12 |

## Category constraints

- Category 1 uses stable Rust mechanisms only: const assertions, const fn
  evaluation, associated/fixed-size arrays, and stable const-generic forms.
  Generic const expressions in type position are excluded.
- Category 2 uses the local invented `abyss_api` crate with docs-only excerpts
  and deliberately non-std semantics, long operation sequences, error recovery,
  wraparound, transactional rollback, and versioned invalidation behavior.
- Category 3 uses precise capturing `use<...>`, HRTB, GATs, covariance, and
  drop-check behavior.
- Category 4 uses cancellation-safe futures, safe Pin projection, and
  ringbuf+async backpressure/drop behavior.
- Category 5 uses orphan-rule-legal local traits, non-overlapping wrapper impls,
  blanket impls, and associated-type equality constraints.
- Category 6 uses TT munchers, fragment specifiers, `$crate`, and macro_rules
  generating inherent/trait impls for concrete and generic types.
- Category 7 broken attempts contain at least four coded rustc errors and real
  captured diagnostics, with a potentially misleading first diagnostic.
- Category 8 probe-compile results on pinned Rust `1.100.1`: `Result<T, !>`
  compiled; allocator-aware `Vec::new_in` and `Box::new_in` compiled with
  `Global`/`System` allocator types; `core::mem::DropGuard::new(value, closure)`
  compiled; `str::trim_prefix` and `str::trim_suffix` compiled;
  `Vec::from_fn` compiled; `bool::toggle` compiled. None were dropped.

## Acceptance rules

1. Every retained task pins an exact public signature, has hidden tests, and
   has a golden solution that compiles and passes in a throwaway offline
   sandbox on `1.100.1` with `unsafe_code` forbidden, curated deny lints, a
   fixed Cargo.toml/dependency allowlist, and a 30 second timeout.
2. Every retained task has a deliberately broken mutation whose hidden tests
   fail. Tasks failing golden or mutation checks are dropped before sealing.
3. Goldens and mutations must not contain `#![allow]`, `todo!()`, or
   `unimplemented!()`.
4. Every task has at least two interacting constraints from different domains;
   hidden tests probe edge sequences rather than only happy paths.
5. Every compiler-verified task is retained. Tasks are never replaced, edited,
   or removed based on base-model outcomes.
6. Difficulty decisions are whole-set only. Per-category outcomes are diagnostic
   and never used to curate the sealed set.
7. Decontamination runs from the eval side only against Eval-Core, Eval-Hard,
   Eval-Extreme, Eval-Titan, the training seed dataset, and the devbank using
   exact and near-duplicate checks on prompt, signature, and golden code.
   Overlapping tasks are removed before sealing and counts removed are recorded.
   The seed session never sees Eval-Abyss.
8. The baseline model is `accounts/fireworks/models/glm-5p3-flash` with
   `temperature=0`, `max_tokens=8192`, `reasoning_effort=high`, and `top_p=1`.
9. No training begins until the user confirms all baselines.
10. Commits use explicit paths only; `git add -A` is never used, and no commit
    is made while the seed session is mid-commit.
