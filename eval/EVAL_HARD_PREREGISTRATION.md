# Eval-Hard pre-registration

Recorded on 2026-12-15 before the final Eval-Hard baseline run. A partial
baseline run was stopped and its results directory was cleared before the
final run so the reported baseline follows this pre-registration.

## Sealed set

- Location: `eval/sealed-hard/` (gitignored; never pushed).
- Size: 60 tasks.
- Committed artifact: `eval/SEALED_HARD_SET.sha256` (aggregate manifest hash
  only).

## Pre-registered categories

| Tier | Category | Tasks |
| --- | --- | ---: |
| 1 | intricate borrow/lifetime repair | 10 |
| 2 | async Send/lifetime | 8 |
| 3 | trait bounds/coherence | 9 |
| 4 | const-generics + ringbuf advanced | 9 |
| 5 | edition-2024/modern-Rust | 8 |
| 6 | Cargo/multi-file feature repair | 8 |
| 7 | adversarial misleading diagnostics | 8 |

## Acceptance rules

1. Every retained task must have an exact public signature in its prompt,
   hidden tests, and a golden solution that compiles and passes the hidden
   tests in a throwaway offline sandbox on the pinned `1.100.1` toolchain with
   `unsafe_code` forbidden, curated deny lints, a fixed Cargo.toml/dependency
   allowlist, and a 30 second timeout.
2. Every retained task must have a deliberately broken mutation whose hidden
   tests fail. A task with no passing golden or no failing mutation is dropped
   before sealing.
3. Every compiler-verified task is retained. Individual tasks are never
   replaced, edited, or removed because the base model passed or failed them.
4. Difficulty decisions are whole-set only. Per-task pass/fail outcomes are
   reported for diagnosis and are not used to curate the sealed set.
5. Decontamination runs from the eval side only against the training seed
   dataset and Eval-Core using exact and near-duplicate checks on prompt,
   signature, and golden code. Overlapping tasks are removed before sealing,
   and counts removed are recorded. The seed session never sees Eval-Hard.
6. The baseline model is `accounts/fireworks/models/glm-5p3-flash` with
   `temperature=0`, `max_tokens=8192`, and `reasoning_effort=high`, matching
   the Eval-Core baseline settings.
7. No training begins until both Eval-Core and Eval-Hard baselines are
   confirmed by the user.
