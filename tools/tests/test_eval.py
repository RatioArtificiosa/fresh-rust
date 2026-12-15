from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.eval import main


def _run_cli(args: list[str]) -> tuple[int, str]:
    output = io.StringIO()
    with redirect_stdout(output):
        code = main(args)
    return code, output.getvalue()


class EvalEntryPointTests(unittest.TestCase):
    def test_preflight_passes_with_sealed_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sealed = Path(tmp) / "sealed"
            sealed.mkdir()
            (sealed / "manifest.json").write_text("{}", encoding="utf-8")

            code, output = _run_cli(["--check", "--sealed-dir", str(sealed), "--json"])

            self.assertEqual(code, 0)
            payload = json.loads(output)
            self.assertTrue(payload["ok"])
            checks = {check["name"]: check for check in payload["checks"]}
            self.assertTrue(checks["python"]["ok"])
            self.assertTrue(checks["sealed_dir"]["ok"])
            self.assertTrue(checks["sealed_contents"]["ok"])
            self.assertTrue(checks["sealed_ignored"]["ok"])

    def test_preflight_fails_when_sealed_dir_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"

            code, output = _run_cli(["--check", "--sealed-dir", str(missing)])

            self.assertEqual(code, 1)
            self.assertIn("Preflight: NOT READY", output)
            self.assertIn("[FAIL] sealed_dir", output)

    def test_placeholder_only_dir_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sealed = Path(tmp) / "sealed"
            sealed.mkdir()
            (sealed / ".gitkeep").write_text("", encoding="utf-8")

            code, output = _run_cli(["--check", "--sealed-dir", str(sealed), "--json"])

            self.assertEqual(code, 1)
            payload = json.loads(output)
            self.assertFalse(payload["ok"])
            checks = {check["name"]: check for check in payload["checks"]}
            self.assertTrue(checks["sealed_dir"]["ok"])
            self.assertFalse(checks["sealed_contents"]["ok"])


if __name__ == "__main__":
    unittest.main()
