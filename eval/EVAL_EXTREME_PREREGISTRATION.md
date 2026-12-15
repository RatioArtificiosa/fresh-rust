# Eval-Extreme pre-registration

Recorded on 2026-12-15 before the Eval-Extreme baseline run.

## Sealed set

- Location: `eval/sealed-extreme/` (gitignored; never pushed).
- Size: 60 tasks.
- Committed artifact: `eval/SEALED_EXTREME_SET.sha256` (aggregate manifest
  hash only).

## Pre-registered categories

| Tier | Category | Tasks |
| --- | --- | ---: |
| 1 | Pin/projection and self-referential async | 8 |
| 2 | GATs/HRTB trait puzzles | 9 |
| 3 | const-eval/const-generics advanced | 9 |
| 4 | macro hygiene/declarative macro repair | 8 |
| 5 | unsafe-code soundness refactor to safe | 8 |
| 6 | iterator/lifetime variance puzzles | 9 |
| 7 | ringbuf advanced composition | 9 |

## Acceptance rules

1. Every retained task pins an exact public signature in its prompt and has
   hidden tests plus a golden solution that compiles and passes in a throwaway
   offline sandbox on the pinned `1.100.1` toolchain with `unsafe_code`
   forbidden, curated deny lints, a fixed Cargo.toml/dependency allowlist, and
   a 30 second timeout.
2. Every retained task has a deliberately broken mutation whose hidden tests
   fail. Tasks failing golden or mutation checks are dropped before sealing.
3. Every compiler-verified task is retained. Individual tasks are never
   replaced, edited, or removed because the base model passed or failed them.
4. Difficulty decisions are whole-set only. Per-task outcomes are diagnostic
   and never used to curate the sealed set.
5. Decontamination runs from the eval side only against Eval-Core, Eval-Hard,
   the training seed dataset, and the devbank using exact and near-duplicate
   checks on prompt, signature, and golden code. Overlapping tasks are removed
   before sealing and counts removed are recorded. The seed session never sees
   Eval-Extreme.
6. The baseline model is `accounts/fireworks/models/glm-5p3-flash` with
   `temperature=0`, `max_tokens=8192`, and `reasoning_effort=high`, matching
   the Eval-Core and Eval-Hard baseline settings.
7. No training begins until the user confirms all baselines.
