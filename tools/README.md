# Tools

Windows-safe Python entry points. The scripts use only the Python standard
library and can be run from any working directory.

## Dataset report

```powershell
python tools/dataset_report.py
python tools/dataset_report.py --json
python tools/dataset_report.py --data-dir path\to\data
```

Validates `data/manifests/datasets.json` and prints dataset and record totals.
Exits `0` when valid and `1` when validation fails.

## Evaluation

```powershell
python tools/eval.py --check
python tools/eval.py --check --json
python tools/eval.py --check --sealed-dir path\to\sealed
```

Runs evaluation preflight checks. Scoring commands are added with the sealed
harness.

## Tests

```powershell
python -m unittest discover -s tools/tests -t . -v
```
