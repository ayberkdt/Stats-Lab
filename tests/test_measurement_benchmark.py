"""Quick-mode runs of the measurement benchmark rows (Table 17.1).

The benchmark itself (``benchmarks/measurement.py``) is not a test; this
module checks that the harness runs row M18 (consensus) end to end, records
the fields work package 17 requires, and refuses unknown rows, and that every
other row added for work package 17 (M02, M03, M05, M07, M09, M11, M12, M17,
M19 to M23) runs in quick mode and reproduces its oracle. The numbers it
compares are the oracle values of the fixture catalogue
(``FX-06-PT-CONSENSUS`` for M18 and the fixtures named in each case for the
other rows), within the resolution of the stored digits (half a unit in the
last stored digit) for deterministic cases and within a few Monte Carlo
standard errors for the seeded stochastic cases.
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


NEW_ROWS = (
    "M02",
    "M03",
    "M05",
    "M07",
    "M09",
    "M11",
    "M12",
    "M17",
    "M19",
    "M20",
    "M21",
    "M22",
    "M23",
)
#: Fixture IDs each new row must score (the test fails if one is dropped).
ROW_FIXTURES = {
    "M02": {"FX-03-JCGM102-POLAR", "FX-03-JCGM102-ADDITIVE"},
    "M03": {"FX-03-IMPLICIT", "FX-03-JCGM101-MASS"},
    "M05": {"FX-06-GRR-BALANCED"},
    "M07": {"FX-08-ANOVA-POWER", "FX-08-GROUP-SEQ"},
    "M09": {"FX-10-DFT", "FX-10-PSD-WHITE"},
    "M11": {"FX-11-COV-INTERSECTION", "FX-02-SHARED-REF"},
    "M12": {"FX-14-JCGM106"},
    "M17": {"FX-05-LOD-NORMAL", "FX-05-LOD-POISSON"},
    "M19": {"FX-06-ICC-SF1979", "FX-06-KAPPA"},
    "M20": {"FX-02-ORDINAL-FLIP", "FX-02-UNIT-COV"},
    "M21": {"FX-09-INTERP-COV", "FX-09-PAIRWISE-NONPSD"},
    "M22": {"FX-13-ATTENUATION", "FX-13-NOT-EQUIVALENT"},
    "M23": {"FX-14-CAL-VS-REPEATS", "FX-15-DRIFT-OOT"},
}
#: Absolute slack on top of the oracle resolution for exact (analytic) oracles.
EXACT_SLACK = 1e-12
STOCHASTIC_CASES = {
    "polar-monte-carlo",
    "mass-monte-carlo",
    "naive-peeking-simulation",
    "psd-white",
    "achieved-alpha-beta",
    "interpolation-simulation",
}


class MeasurementBenchmarkNewRowsTests(unittest.TestCase):
    """Rows M02 to M23 added for work package 17, run once in quick mode."""

    records: list[dict[str, object]]
    row_time: dict[str, float]

    @classmethod
    def setUpClass(cls) -> None:
        """Run the new rows once in quick mode (shared by the tests below)."""
        cls.records, cls.row_time = measurement.run_rows("quick", list(NEW_ROWS))

    def test_every_new_row_runs_and_scores_its_fixtures(self) -> None:
        """Each new row runs without failure and scores the fixtures it names."""
        self.assertEqual(set(self.row_time), set(NEW_ROWS))
        for row in NEW_ROWS:
            rows = [r for r in self.records if r["row"] == row]
            self.assertTrue(rows, row)
            for record in rows:
                self.assertEqual(record["status"], "ok", record)
                self.assertTrue(REQUIRED <= set(record), REQUIRED - set(record))
            self.assertEqual({r["fixture"] for r in rows}, ROW_FIXTURES[row], row)

    def test_deterministic_cases_agree_with_the_stored_oracle(self) -> None:
        """Deterministic quantities differ from the oracle by its resolution only.

        The oracle resolution is half a unit in the last stored digit; analytic
        oracles carry resolution 0 and must agree to ``EXACT_SLACK``.
        """
        count = 0
        for record in self.records:
            if record["case"] in STOCHASTIC_CASES:
                continue
            count += 1
            limit = record["oracle_resolution_rel"] * abs(record["oracle"])
            self.assertLessEqual(
                record["abs_error"], limit + EXACT_SLACK, (record["case"], record)
            )
            self.assertIsNone(record["seed"])
            self.assertIsNone(record["mcse"])
        self.assertGreater(count, 150)

    def test_stochastic_cases_are_within_four_mcse(self) -> None:
        """Seeded stochastic quantities lie within 4 MCSE of the oracle.

        The seeds are fixed (1 to 5), so the outcome is reproducible; the bound
        is a consistency check of the harness, not a coverage claim.
        """
        scored = [r for r in self.records if r["case"] in STOCHASTIC_CASES]
        self.assertEqual({r["case"] for r in scored}, STOCHASTIC_CASES)
        for record in scored:
            self.assertGreater(record["mcse"], 0.0)
            self.assertIsNotNone(record["seed"])
            floor = record["oracle_resolution_rel"] * abs(record["oracle"])
            self.assertLessEqual(
                record["abs_error"],
                4.0 * record["mcse"] + floor,
                (record["case"], record["quantity"], record["seed"]),
            )

    def test_trap_cases_report_the_documented_failure(self) -> None:
        """The traps of the fixtures show in the numbers, not only in the notes."""
        found = {
            (r["case"], r["quantity"]): r["estimate"]
            for r in self.records
            if r["case"] not in STOCHASTIC_CASES
        }
        # FX-05-LOD-POISSON: the normal rule at mean 4 exceeds the nominal 0.05.
        self.assertGreater(
            found[("poisson-critical-count", "alpha_normal_rule_mean4")], 0.05
        )
        # FX-09-PAIRWISE-NONPSD: pairwise deletion is not positive semidefinite.
        self.assertEqual(found[("pairwise-non-psd", "positive_semidefinite")], 0.0)
        # FX-06-GRR-BALANCED: the raw negative interaction component is kept.
        self.assertLess(found[("grr-balanced", "component_interaction")], 0.0)
        # FX-02-ORDINAL-FLIP: relabelling reverses the mean order.
        self.assertGreater(
            found[("ordinal-flip", "mean_A")], found[("ordinal-flip", "mean_B")]
        )
        self.assertLess(
            found[("ordinal-flip", "mean_A_mapped")],
            found[("ordinal-flip", "mean_B_mapped")],
        )
        # FX-03-JCGM102-POLAR: first order gives u(theta) = 10 rad near the origin.
        self.assertAlmostEqual(found[("polar-gum", "x1=0.001,r=0.u_theta")], 10.0, 6)
        # FX-13-NOT-EQUIVALENT: not different, yet not equivalent.
        self.assertEqual(found[("not-equivalent", "equivalent")], 0.0)

    def test_summary_budgets_and_cost_of_new_rows(self) -> None:
        """The summary carries budget, cost and ceiling for every new case."""
        summary = measurement.summarize(self.records, self.row_time, "quick")
        expected = sum(1 for case in measurement.CASES if case.row in NEW_ROWS)
        self.assertEqual(len(summary), expected)
        for item in summary:
            self.assertEqual(item["status"], "ok", item)
            self.assertGreaterEqual(item["evaluations"], 1)
            self.assertIn(item["row"], NEW_ROWS)
            self.assertEqual(
                item["row_wall_budget_s"],
                measurement.ROW_WALL_BUDGET_S["quick"][item["row"]],
            )
            self.assertEqual(item["stochastic"], item["case"] in STOCHASTIC_CASES)
            self.assertEqual(item["median_mcse"] is not None, item["stochastic"])

    def test_row_catalogue_lists_every_declared_row(self) -> None:
        """``row_ids`` lists the old and new rows in numeric order."""
        ids = measurement.row_ids()
        self.assertEqual(list(ids), sorted(ids))
        self.assertLessEqual(
            set(NEW_ROWS) | {"M01", "M04", "M08", "M10", "M14", "M18"}, set(ids)
        )


if __name__ == "__main__":
    unittest.main()
