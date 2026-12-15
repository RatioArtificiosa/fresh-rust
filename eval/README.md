# Evaluation harness

`eval/` contains the sealed held-out evaluation harness. `tools/eval.py` is the
Windows-safe entry point.

## Sealed set

- Put sealed data under `eval/sealed/`. The directory is gitignored by
  `.gitignore`; never commit its contents.
- Do not use sealed examples for training, prompt engineering, or manual
  inspection beyond the evaluation protocol.
- Preflight checks verify that the directory exists, contains at least one
  non-placeholder file, and is ignored by git.

## Current scaffold

Run:

```powershell
python tools/eval.py --check
python tools/eval.py --check --json
```

The scaffold validates preflight conditions. Scoring and metric reporting are
added when the sealed set and model adapter are wired in; no evaluation numbers
exist yet.
