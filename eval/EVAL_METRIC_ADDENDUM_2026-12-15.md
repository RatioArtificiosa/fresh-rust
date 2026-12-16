# FreshRust evaluation metric addendum (2026-12-15)

Pre-registered before any adapter evaluation run, for all six sealed sets:
Eval-Core (140), Eval-Hard (60), Eval-Extreme (60), Eval-Titan (100),
Eval-Abyss (100), and Eval-Oblivion (60).

## Primary pass metric (unchanged from baselines)

A task passes only when all three conditions hold:

1. Hidden tests passed at least one test (`tests_passed >= 1`).
2. Zero hidden tests failed (`tests_failed == 0`) and the run did not time out.
3. Source guards are clean: no inner `#![allow(...)]`, no outer
   `#[allow(...)]`, and no `todo!()` or `unimplemented!()` macro. Guards are
   checked on comment/string/char-masked Rust source; `#[expect(...)]` is
   permitted because rustc enforces that the expected lint fires.

The guard is applied at scoring time to adapter predictions and to all six
baseline prediction sets offline (no API calls), so base-vs-adapter scoring
stays symmetric. Any baseline pass that the guard flips is reported.

## Secondary metrics (reported separately, never change the primary pass)

- `compile_pass`: successful full candidate build (not `--emit=metadata`).
- `lint_clean`: full candidate build clean under the curated deny lints
  (`warnings`, `unused`, `unused_must_use`, `unreachable_code`, `deprecated`)
  with `unsafe_code` forbidden.

## Statistics

- Wilson 95% confidence interval on every reported rate.
- McNemar test on paired per-task base-vs-adapter primary outcomes per sealed
  set: exact two-sided binomial when discordant pairs are fewer than 25,
  otherwise the continuity-corrected chi-square test with 1 degree of freedom.

At the time this addendum was committed, no adapter evaluation had been run.
