"""Regression checks for the evidence checker's failure boundaries."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SKILL = Path(__file__).resolve().parents[1]
CHECKER = SKILL / "scripts/check_evidence.py"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        self.root = self.workspace / "project"
        self.root.mkdir()
        self.ledger = self.workspace / "checks.json"
        (self.root / "result.csv").write_text("group,distance,value\na,50,0.643\na,100,\n", encoding="utf-8")
        self.check = {
            "id": "claim-1",
            "table": "result.csv",
            "where": {"group": "a", "distance": "50"},
            "column": "value",
            "expected": 0.64,
            "abs_tol": 0.003,
        }

    def assert_checker(self, ledger, root, code, message):
        result = subprocess.run(
            [sys.executable, str(CHECKER), str(ledger), "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, code, output)
        self.assertIn(message, output)

    def check_case(self, code, message, **overrides):
        self.ledger.write_text(json.dumps([self.check | overrides]), encoding="utf-8")
        self.assert_checker(self.ledger, self.root, code, message)

    def test_installed_example(self):
        fixture = SKILL / "assets/evidence-example"
        self.assert_checker(fixture / "checks.json", fixture, 0, "3/3 checks passed.")

    def test_inclusive_tolerance_and_mismatch(self):
        self.check_case(0, "PASS claim-1")
        self.check_case(1, "found '0.643'", abs_tol=0.002)

    def test_ambiguous_missing_and_invalid_selectors(self):
        self.check_case(1, "found 2", where={"group": "a"})
        self.check_case(1, "found 0", where={"group": "b"})
        self.check_case(1, "Missing CSV columns: unknown", where={"unknown": "a"})

    def test_duplicate_json_key(self):
        raw = json.dumps([self.check]).replace('"group": "a"', '"group": "b", "group": "a"')
        self.ledger.write_text(raw, encoding="utf-8")
        self.assert_checker(self.ledger, self.root, 2, "Duplicate JSON key: 'group'")

    def test_rejects_path_outside_project(self):
        (self.workspace / "outside.csv").write_text("group,distance,value\na,50,0.643\n", encoding="utf-8")
        self.check_case(1, "inside the project root", table="../outside.csv")

    def test_missing_table_and_nonfinite_value(self):
        self.check_case(1, "must be an existing file", table="missing.csv")
        (self.root / "result.csv").write_text("group,distance,value\na,50,NaN\n", encoding="utf-8")
        self.check_case(1, "Expected a finite number")

    def test_rejects_invalid_row_shape(self):
        (self.root / "result.csv").write_text("group,distance,value\na,50\n", encoding="utf-8")
        self.check_case(1, "wrong number of fields")
