# Eval-Titan pre-registration

Recorded on 2026-12-15 before the Eval-Titan baseline run.

## Sealed set

- Location: `eval/sealed-titan/` (gitignored; never pushed).
- Size: 100 tasks.
- Committed artifact: `eval/SEALED_TITAN_SET.sha256` (aggregate manifest
  hash only).

## Pre-registered categories

| Tier | Category | Tasks |
| --- | --- | ---: |
| 1 | Ringbuf composition | 20 |
| 2 | Docs-only new API | 20 |
| 3 | Ringbuf + async | 16 |
| 4 | Ringbuf + const-generics advanced | 16 |
| 5 | Multi-error repair | 16 |
| 6 | Adversarial fresh-API | 12 |

## Acceptance rules

1. Every retained task pins an exact public signature in its prompt, has hidden
   tests, and has a golden solution that compiles and passes in a throwaway
   offline sandbox on the pinned `1.100.1` toolchain with `unsafe_code`
   forbidden, curated deny lints, a fixed Cargo.toml/dependency allowlist, and
   a 30 second timeout.
2. Every retained task has a deliberately broken mutation whose hidden tests
   fail. Tasks failing golden or mutation checks are dropped before sealing.
3. Docs-only tasks include a documented API excerpt for a local invented
   `titan_api` crate. Only documented methods exist; hallucinated methods fail
   hidden tests.
4. Multi-error repair tasks include a broken ringbuf-using attempt with at
   least three coded rustc errors and real captured diagnostics, including a
   potentially misleading first diagnostic. The repaired solution must preserve
   the pinned public signature.
5. Adversarial fresh-API tasks include plausible but nonexistent ringbuf method
   hints. Correct solutions ignore those hints and use only the documented
   ringbuf API.
6. Every compiler-verified task is retained. Individual tasks are never
   replaced, edited, or removed because the base model passed or failed them.
7. Difficulty decisions are whole-set only. Per-task outcomes are diagnostic
   and never used to curate the sealed set.
8. Decontamination runs from the eval side only against Eval-Core, Eval-Hard,
   Eval-Extreme, the training seed dataset, and the devbank using exact and
   near-duplicate checks on prompt, signature, and golden code. Overlapping
   tasks are removed before sealing and counts removed are recorded. The seed
   session never sees Eval-Titan.
9. The baseline model is `accounts/fireworks/models/glm-5p3-flash` with
   `temperature=0`, `max_tokens=8192`, and `reasoning_effort=high`, matching
   the prior baselines.
10. No training begins until the user confirms all baselines.
11. Commits use explicit paths only; `git add -A` is never used, and no commit
    is made while the seed session is mid-commit.
