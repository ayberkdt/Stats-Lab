"""Quick-mode run of one row of the measurement benchmark (M18, consensus).

The benchmark itself (``benchmarks/measurement.py``) is not a test; this
module only checks that the harness runs one cheap row end to end, records the
fields work package 17 requires, and refuses unknown rows. The numbers it
compares are the oracle values of ``FX-06-PT-CONSENSUS`` read from the
fixture catalogue, within the resolution of the stored digits (half a unit in
the last stored digit).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import measurement  # noqa: E402

REQUIRED = {
    "row",
    "case",
    "fixture",
    "method",
    "n",
    "quantity",
    "estimate",
    "oracle",
    "abs_error",
    "rel_error",
    "mcse",
    "evaluations",
    "wall_time_s",
    "status",
}


class MeasurementBenchmarkQuickTests(unittest.TestCase):
    """One quick row, end to end."""

    def test_fx_06_pt_consensus_row_m18_quick(self) -> None:
        """FX-06-PT-CONSENSUS: row M18 reproduces tau^2 and mu in quick mode."""
        records, row_time = measurement.run_rows("quick", ["M18"])
        self.assertEqual(set(row_time), {"M18"})
        self.assertTrue(records)
        for record in records:
            self.assertEqual(record["status"], "ok", record)
            self.assertTrue(REQUIRED <= set(record), REQUIRED - set(record))
            self.assertEqual(record["row"], "M18")
            self.assertEqual(record["fixture"], "FX-06-PT-CONSENSUS")
            self.assertIsNone(record["mcse"])  # deterministic: no MCSE
            self.assertIsNone(record["seed"])
            # Half a unit in the last stored digit of the oracle.
            limit = record["oracle_resolution_rel"] * abs(record["oracle"])
            self.assertLessEqual(record["abs_error"], limit + 1e-15, record)
        cases = {r["case"] for r in records}
        self.assertEqual(cases, {"consensus-dl", "consensus-pm", "consensus-reml"})

    def test_summary_carries_budget_and_cost(self) -> None:
        """The summary records n, seed count, cost, wall time and the ceiling."""
        records, row_time = measurement.run_rows("quick", ["M18"])
        summary = measurement.summarize(records, row_time, "quick")
        self.assertEqual(len(summary), 3)
        for item in summary:
            self.assertEqual(item["status"], "ok")
            self.assertEqual(item["seeds"], 1)
            self.assertFalse(item["stochastic"])
            self.assertEqual(item["n"], 6)
            self.assertEqual(item["evaluations"], 1)
            self.assertGreaterEqual(item["wall_time_s_per_run"], 0.0)
            self.assertEqual(
                item["row_wall_budget_s"], measurement.ROW_WALL_BUDGET_S["quick"]["M18"]
            )
            self.assertIs(item["within_budget"], True)

    def test_command_line_writes_json(self) -> None:
        """``run_cli`` writes the meta block, summary and records."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m18.json"
            status = measurement.run_cli(quick=True, only="M18", json_path=str(target))
            self.assertEqual(status, 0)
            payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["meta"]["mode"], "quick")
        self.assertEqual(payload["meta"]["budgets"], measurement.BUDGETS["quick"])
        self.assertIn("speed_claims", payload["meta"])
        self.assertEqual(len(payload["meta"]["fixtures_sha256"]), 64)
        self.assertEqual(len(payload["summary"]), 3)

    def test_unknown_row_and_mode_are_refused(self) -> None:
        """Unknown identifiers raise instead of running nothing."""
        with self.assertRaises(ValueError):
            measurement.run_rows("quick", ["M99"])
        with self.assertRaises(ValueError):
            measurement.run_rows("overnight")

    def test_budgets_are_declared_for_every_row_and_mode(self) -> None:
        """Quick and full sizes and per-row ceilings exist before any run."""
        self.assertEqual(set(measurement.BUDGETS), {"quick", "full"})
        for mode in ("quick", "full"):
            self.assertEqual(
                set(measurement.ROW_WALL_BUDGET_S[mode]), set(measurement.row_ids())
            )
        self.assertLess(
            measurement.BUDGETS["quick"]["seeds"], measurement.BUDGETS["full"]["seeds"]
        )


if __name__ == "__main__":
    unittest.main()
