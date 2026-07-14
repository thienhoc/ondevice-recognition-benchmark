import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SmokeTest(unittest.TestCase):
    def test_fixture_runs_and_reports_gate(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "score" / "score.py"),
                str(ROOT / "score" / "sample_predictions.json"),
                str(ROOT / "score" / "sample_ground_truth.csv"),
                "--gates",
                str(ROOT / "gates" / "acceptance_gates.json"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("GATE TỔNG", result.stdout)
        self.assertIn("hallucination", result.stdout.lower())

    def test_schema_and_gates_are_valid_json(self):
        for path in (ROOT / "schema" / "recognition_output.schema.json", ROOT / "gates" / "acceptance_gates.json"):
            with path.open(encoding="utf-8") as handle:
                self.assertIsInstance(json.load(handle), dict)


if __name__ == "__main__":
    unittest.main()
