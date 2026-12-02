"""Quick-mode runs of the measurement benchmark rows (Table 17.1).

The benchmark itself (``benchmarks/measurement.py``) is not a test; this
module checks that the harness runs row M18 (consensus) end to end, records
the fields work package 17 requires, and refuses unknown rows, and that every
other row added for work package 17 (M02, M03, M05, M07, M09, M11, M12, M17,
M19 to M23) runs in quick mode and reproduces its oracle. The rows M06 (design of
experiments), M15 (observed data with stored digests) and M16 (the thermal, IMU
and structural laboratories with holdouts) are checked in a second class; their
negative cases (names ending in ``-negative``) are required to show the
documented failure, not to agree with the oracle. The numbers it
compares are the oracle values of the fixture catalogue
(``FX-06-PT-CONSENSUS`` for M18 and the fixtures named in each case for the
other rows), within the resolution of the stored digits (half a unit in the
last stored digit) for deterministic cases and within a few Monte Carlo
standard errors for the seeded stochastic cases.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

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
        self.assertLessEqual(set(LAB_ROWS), set(ids))
        self.assertIn("M13", ids)  # runs when the pinned sample is supplied


LAB_ROWS = ("M06", "M15", "M16")
#: Fixture IDs each of the rows M06, M15 and M16 must score.
LAB_ROW_FIXTURES = {
    "M06": {
        "FX-07-NIST-EDDY",
        "FX-07-FRAC-2-4-1",
        "FX-07-PB12",
        "FX-07-DSD-6",
        "FX-07-CCD-BBD",
        "FX-07-LENTH",
    },
    "M15": {"FX-05-STRD-NORRIS", "FX-05-STRD-PONTIUS", "FX-06-NIST-NESTED"},
    "M16": {
        "FX-10-ALLAN-WHITE",
        "FX-10-SP1065-SUITES",
        "FX-02-SHARED-REF",
        "FX-16-LAB25-BASELINES",
        "FX-16-LAB-BASELINES",
    },
}
LAB_STOCHASTIC = {
    "imu-allan-white",
    "imu-gyro-held-out-filter",
    "imu-white-only-filter-negative",
    "thermal-held-out-replicates",
    "thermal-no-sensor-model-negative",
    "thermal-independent-fit-negative",
    "modal-baseline-monte-carlo",
    "modal-updating-held-out-mass",
    "modal-ignored-sensor-mass-negative",
    "pure-error-simulation",
}
LAB_SEED_KEY = {
    "imu-gyro-held-out-filter": "lab_seeds",
    "imu-white-only-filter-negative": "lab_seeds",
    "thermal-held-out-replicates": "lab_seeds",
    "thermal-no-sensor-model-negative": "lab_seeds",
    "thermal-independent-fit-negative": "lab_seeds",
    "modal-updating-held-out-mass": "modal_seeds",
    "modal-ignored-sensor-mass-negative": "modal_seeds",
}


def _is_negative(record: dict[str, object]) -> bool:
    """Return whether a record belongs to a case that must show a failure."""
    return str(record["case"]).endswith("-negative")


class MeasurementBenchmarkLabRowsTests(unittest.TestCase):
    """Rows M06, M15 and M16, run once in quick mode."""

    records: list[dict[str, object]]
    row_time: dict[str, float]

    @classmethod
    def setUpClass(cls) -> None:
        """Run the three rows once in quick mode (shared by the tests below)."""
        cls.records, cls.row_time = measurement.run_rows("quick", list(LAB_ROWS))

    def _found(self, case: str, quantity: str) -> float:
        """Return the estimate of one quantity of a deterministic case."""
        (value,) = [
            float(r["estimate"])  # type: ignore[arg-type]
            for r in self.records
            if r["case"] == case and r["quantity"] == quantity
        ]
        return value

    def test_every_row_runs_and_scores_its_fixtures(self) -> None:
        """Rows M06, M15 and M16 run without failure and score their fixtures."""
        self.assertEqual(set(self.row_time), set(LAB_ROWS))
        for row in LAB_ROWS:
            rows = [r for r in self.records if r["row"] == row]
            self.assertTrue(rows, row)
            for record in rows:
                self.assertEqual(record["status"], "ok", record)
                self.assertTrue(REQUIRED <= set(record), REQUIRED - set(record))
            self.assertEqual({r["fixture"] for r in rows}, LAB_ROW_FIXTURES[row], row)

    def test_deterministic_positive_cases_agree_with_the_oracle(self) -> None:
        """Within the stored resolution.

        Fixtures: the FX-07 DOE set, FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS and
        FX-06-NIST-NESTED.
        """
        count = 0
        for record in self.records:
            if _is_negative(record) or record["case"] in LAB_STOCHASTIC:
                continue
            count += 1
            limit = record["oracle_resolution_rel"] * abs(record["oracle"])
            self.assertLessEqual(
                record["abs_error"], limit + EXACT_SLACK, (record["case"], record)
            )
            self.assertIsNone(record["seed"])
        self.assertGreater(count, 100)

    def test_deterministic_negative_cases_show_their_failure(self) -> None:
        """Each deterministic negative case misses the oracle beyond its resolution."""
        names = {
            r["case"]
            for r in self.records
            if _is_negative(r) and r["case"] not in LAB_STOCHASTIC
        }
        self.assertEqual(len(names), 10)
        for name in names:
            worst = max(
                r["abs_error"] - r["oracle_resolution_rel"] * abs(r["oracle"])
                for r in self.records
                if r["case"] == name
            )
            self.assertGreater(worst, 1e-3, name)

    def test_stochastic_positive_cases_are_within_four_mcse(self) -> None:
        """Seeded laboratory quantities lie within 4 MCSE of their reference.

        The seeds are fixed (1 to 5, or the laboratory seeds), so the outcome is
        reproducible; the bound is a consistency check, not a coverage claim.
        """
        scored = [
            r
            for r in self.records
            if r["case"] in LAB_STOCHASTIC and not _is_negative(r) and r["mcse"]
        ]
        self.assertEqual(
            {r["case"] for r in scored},
            {n for n in LAB_STOCHASTIC if not n.endswith("negative")},
        )
        for record in scored:
            floor = record["oracle_resolution_rel"] * abs(record["oracle"])
            self.assertLessEqual(
                record["abs_error"],
                4.0 * record["mcse"] + floor,
                (record["case"], record["quantity"], record["seed"]),
            )

    def test_stochastic_negative_cases_exceed_two_mcse(self) -> None:
        """The documented failures show in the numbers, in at least one seed."""
        for name in sorted(n for n in LAB_STOCHASTIC if n.endswith("negative")):
            zs = [
                abs(float(r["z"]))  # type: ignore[arg-type]
                for r in self.records
                if r["case"] == name and r["z"] is not None
            ]
            self.assertTrue(zs, name)
            self.assertGreater(max(zs), 2.0, name)

    def test_seed_counts_follow_the_declared_budget(self) -> None:
        """Laboratory cases run ``lab_seeds`` or ``modal_seeds`` seeds."""
        budget = measurement.BUDGETS["quick"]
        summary = measurement.summarize(self.records, self.row_time, "quick")
        for item in summary:
            if item["case"] not in LAB_STOCHASTIC:
                self.assertFalse(item["stochastic"], item["case"])
                continue
            key = LAB_SEED_KEY.get(item["case"], "seeds")
            self.assertEqual(item["seeds"], budget[key], item["case"])
            self.assertIsNotNone(item["median_mcse"], item["case"])

    def test_m15_observed_data_digests_and_accuracy(self) -> None:
        """Digests match and the LRE is at least 9.

        Fixtures: FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS, FX-06-NIST-NESTED.
        """
        flags = {
            (r["case"], r["quantity"]): r["estimate"]
            for r in self.records
            if r["row"] == "M15"
        }
        for case in ("norris-observed", "pontius-observed", "pontius-normal-unscaled"):
            self.assertEqual(flags[(case, "digest_matches")], 1.0)
            self.assertEqual(flags[(case, "marked_observed_data")], 1.0)
        self.assertEqual(flags[("nist-nested-resistivity", "digest_matches")], 1.0)
        self.assertEqual(
            flags[("nist-nested-resistivity", "mixed_gauges_refused")], 1.0
        )
        summary = measurement.summarize(self.records, self.row_time, "quick")
        for item in summary:
            if item["row"] == "M15" and item["min_lre"] is not None:
                self.assertGreaterEqual(item["min_lre"], 9.0, item["case"])
        fixtures = measurement.load_fixtures()
        broken = {
            "inputs": {**fixtures["FX-05-STRD-NORRIS"]["inputs"], "sha256": "0" * 64}
        }
        with self.assertRaises(ValueError):
            measurement._check_path_digest(
                broken, measurement.STRD_FOLDER / "Norris.dat"
            )

    def test_negative_cases_carry_the_documented_values(self) -> None:
        """The traps of the fixtures are visible numbers, each with its fixture ID."""
        # FX-07-NIST-EDDY: the coefficient is half the high-minus-low effect.
        self.assertAlmostEqual(
            self._found(
                "eddy-coefficient-as-effect-negative", "coefficient_as_effect[X1]"
            )
            / 3.1025,
            0.5,
            places=12,
        )
        # FX-07-FRAC-2-4-1: C = AB reads an AB interaction of size 2 as C = 4.
        self.assertEqual(
            self._found(
                "fraction-main-effects-only-negative", "effect_C_main_effects_only"
            ),
            4.0,
        )
        # FX-07-PB12: interaction columns correlate 1/3 with main effects.
        self.assertAlmostEqual(
            self._found(
                "plackett-burman-interactions-negative",
                "max_abs_AB_correlation_with_mains",
            ),
            1.0 / 3.0,
            places=12,
        )
        # FX-07-LENTH: fewer than the eight planted effects are found.
        self.assertLess(
            self._found("lenth-dense-effects-negative", "active_count_dense"), 8.0
        )
        # FX-07-CCD-BBD: the face-centred design is not rotatable.
        self.assertGreater(
            self._found("ccd-face-centred-negative", "rotatability_gap_face_centred"),
            0.1,
        )
        self.assertLess(self._found("ccd-bbd-points", "rotatability_gap"), 1e-12)
        # FX-02-SHARED-REF: independence claims 2.5 where the variance is 4.5.
        self.assertAlmostEqual(
            self._found(
                "thermal-independent-covariance-negative", "var_mean_independent"
            ),
            2.5,
            places=12,
        )
        # FX-06-NIST-NESTED: the printed level 1 is 0.974 times the computed one.
        ratio = (
            self._found(
                "nist-nested-printed-level1-negative", "level1_pooled_vs_printed"
            )
            / 0.071
        )
        self.assertAlmostEqual(ratio, 1.0263, delta=5e-4)
        # FX-10-SP1065-SUITES: the set from n_1 has mean 0.4893973.
        self.assertAlmostEqual(
            self._found("imu-sp1065-wrong-set-negative", "generator_mean_from_n1"),
            0.4893973,
            delta=0.5e-7,
        )

    def test_laboratory_cases_report_cost_and_budget(self) -> None:
        """Each case of the three rows carries evaluations, n and the row ceiling."""
        summary = measurement.summarize(self.records, self.row_time, "quick")
        expected = sum(1 for case in measurement.CASES if case.row in LAB_ROWS)
        self.assertEqual(len(summary), expected)
        for item in summary:
            self.assertEqual(item["status"], "ok", item)
            self.assertGreaterEqual(item["evaluations"], 1)
            self.assertGreaterEqual(item["n"], 2)
            self.assertEqual(
                item["row_wall_budget_s"],
                measurement.ROW_WALL_BUDGET_S["quick"][item["row"]],
            )
            self.assertIsInstance(item["within_budget"], bool)

    def test_laboratory_budgets_are_declared_before_any_run(self) -> None:
        """The sizes of the M16 laboratory cases exist in both modes, quick smaller."""
        for key in ("samples", "filter_runs", "replicates", "lab_seeds", "modal_seeds"):
            self.assertLess(
                measurement.BUDGETS["quick"][key], measurement.BUDGETS["full"][key], key
            )
        self.assertEqual(
            measurement.BUDGETS["full"]["samples"], 65_536
        )  # FX-10-ALLAN-WHITE


class CertificateRowTests(unittest.TestCase):
    """Row M13 (digital certificate): runs only with the pinned sample."""

    def test_m13_not_run_without_the_sample(self) -> None:
        """Without PROBSTAT_DCC_SAMPLE the row reports 'not run', not a failure."""
        environment = {
            k: v for k, v in os.environ.items() if k != measurement.DCC_SAMPLE_VARIABLE
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            records, row_time = measurement.run_rows("quick", ["M13"])
        self.assertEqual(set(row_time), {"M13"})
        self.assertEqual([r["status"] for r in records], ["not_run"])
        self.assertIn("not run: sample not supplied", records[0]["error_text"])
        summary = measurement.summarize(records, row_time, "quick")
        self.assertEqual(summary[0]["status"], "not_run")
        self.assertIn("not run: sample not supplied", measurement.format_table(summary))

    def test_m13_wrong_digest_is_a_failure(self) -> None:
        """A file whose SHA-256 differs from the pinned one fails the case."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "other.xml"
            path.write_text("<a/>", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {measurement.DCC_SAMPLE_VARIABLE: str(path)}
            ):
                records, _ = measurement.run_rows("quick", ["M13"])
        self.assertEqual(records[0]["status"], "failed")
        self.assertIn("differs from the pinned one", records[0]["error_text"])

    def test_m13_reads_the_pinned_sample_when_supplied(self) -> None:
        """With the sample supplied every scored quantity equals the printed one."""
        location = os.environ.get(measurement.DCC_SAMPLE_VARIABLE)
        if not location:
            self.skipTest("not run: PROBSTAT_DCC_SAMPLE is not set")
        records, _ = measurement.run_rows("quick", ["M13"])
        digest = measurement.file_digest(Path(location))
        if digest != measurement.DCC_SAMPLE_SHA256:
            self.skipTest("not run: the sample's SHA-256 differs from the pinned one")
        self.assertTrue(records)
        for record in records:
            self.assertEqual(record["status"], "ok", record)
            self.assertEqual(record["abs_error"], 0.0, record)
        self.assertEqual(len({r["quantity"] for r in records}), 12)


if __name__ == "__main__":
    unittest.main()


class PureErrorTests(unittest.TestCase):
    """Pure-error cases of row M06 (FX-07-NIST-EDDY and FX-07-CCD-BBD)."""

    records: list[dict[str, object]]

    @classmethod
    def setUpClass(cls) -> None:
        """Run row M06 once in quick mode."""
        cls.records, _ = measurement.run_rows("quick", ["M06"])

    def _found(self, case: str, quantity: str) -> dict[str, object]:
        """Return the record of one deterministic quantity."""
        (record,) = [
            r for r in self.records if r["case"] == case and r["quantity"] == quantity
        ]
        return record

    def _estimate(self, case: str, quantity: str) -> float:
        """Return the estimate of one deterministic quantity."""
        return float(self._found(case, quantity)["estimate"])  # type: ignore[arg-type]

    def test_fx_07_nist_eddy_replicated_pure_error_and_lack_of_fit(self) -> None:
        """Pure error 2 sum d^2 on 8 df; lack of fit 16 sum c^2 on 4 df.

        The expected values are recomputed here from the constructed offsets
        and from the stored handbook coefficients of FX-07-NIST-EDDY.
        """
        case = "pure-error-replicated-eddy"
        fixture = measurement.load_fixtures()["FX-07-NIST-EDDY"]["outputs"]
        coefficients = fixture["coefficients"]
        sum_d2 = sum(d * d for d in measurement._EDDY_REPLICATE_OFFSETS)
        dropped = sum(
            coefficients[k] ** 2 for k in ("X1*X2", "X1*X3", "X2*X3", "X1*X2*X3")
        )
        expected = {
            "ss_pure_error": 2.0 * sum_d2,
            "df_pure_error": 8.0,
            "ms_pure_error": sum_d2 / 4.0,
            "ss_lack_of_fit": 16.0 * dropped,
            "df_lack_of_fit": 4.0,
            "f_lack_of_fit": 16.0 * dropped / sum_d2,
        }
        for quantity, value in expected.items():
            self.assertAlmostEqual(
                self._estimate(case, quantity),
                value,
                delta=1e-12 * max(1.0, abs(value)),
                msg=quantity,
            )
        # Replication leaves the handbook coefficients unchanged (stored digits).
        for name, value in coefficients.items():
            record = self._found(case, f"coefficient[{name}]")
            limit = float(record["oracle_resolution_rel"]) * abs(value)  # type: ignore[arg-type]
            self.assertLessEqual(float(record["abs_error"]), limit + 1e-12, name)  # type: ignore[arg-type]

    def test_unreplicated_eddy_has_no_pure_error(self) -> None:
        """FX-07-NIST-EDDY: 0 df; the main-effects residual is far too large.

        With 8 orthogonal runs the residual sum of squares of the main-effects
        model is ``8 sum c^2`` over the four dropped coefficients ``c``, on 4
        degrees of freedom: a mean square of ``2 sum c^2``, recomputed here.
        """
        case = "pure-error-unreplicated-negative"
        coefficients = measurement.load_fixtures()["FX-07-NIST-EDDY"]["outputs"][
            "coefficients"
        ]
        dropped = sum(
            coefficients[k] ** 2 for k in ("X1*X2", "X1*X3", "X2*X3", "X1*X2*X3")
        )
        pure = sum(d * d for d in measurement._EDDY_REPLICATE_OFFSETS) / 4.0
        self.assertEqual(self._estimate(case, "df_pure_error_unreplicated"), 0.0)
        self.assertEqual(self._estimate(case, "ss_pure_error_unreplicated"), 0.0)
        residual = self._estimate(case, "ms_residual_as_pure_error")
        self.assertAlmostEqual(residual, 2.0 * dropped, delta=1e-12)
        self.assertGreater(residual / pure, 40.0)

    def test_fx_07_ccd_bbd_centre_runs_carry_the_pure_error(self) -> None:
        """FX-07-CCD-BBD: 8 + 6 + 4 runs, 15 settings, 3 df, sum of squares 0.14."""
        case = "pure-error-ccd-centre-points"
        out = measurement.load_fixtures()["FX-07-CCD-BBD"]["outputs"]
        points = out["ccd_factorial"] + out["ccd_axial"]
        self.assertEqual(self._estimate(case, "runs"), points + 4)
        self.assertEqual(self._estimate(case, "distinct_settings"), points + 1)
        self.assertEqual(self._estimate(case, "df_pure_error"), 3.0)
        self.assertAlmostEqual(
            self._estimate(case, "ss_pure_error"),
            0.3**2 + 0.1**2 + 0.2**2,
            delta=1e-12,
        )
        self.assertEqual(self._estimate(case, "df_lack_of_fit_quadratic"), 5.0)

    def test_pure_error_simulation_is_unbiased_and_chi_square(self) -> None:
        """Seeded mean square within 4 MCSE of sigma^2 = 0.25; share near 0.95."""
        scored = [r for r in self.records if r["case"] == "pure-error-simulation"]
        self.assertEqual(
            {r["quantity"] for r in scored},
            {"mean_ms_pure_error", "share_below_chi2_95"},
        )
        self.assertEqual({r["seed"] for r in scored}, {1, 2, 3, 4, 5})
        for record in scored:
            self.assertLessEqual(
                float(record["abs_error"]),  # type: ignore[arg-type]
                4.0 * float(record["mcse"]),  # type: ignore[arg-type]
                record,
            )
        self.assertEqual(
            {r["oracle"] for r in scored if r["quantity"] == "mean_ms_pure_error"},
            {0.25},
        )

    def test_pure_error_equals_the_pairwise_difference_formula(self) -> None:
        """A group's sum of squares is the sum of squared pair differences over m.

        Brute-force identity (derived here), on random groups of 1 to 4 runs.
        """
        rng = random.Random(11)
        sizes = [1, 2, 2, 3, 4, 1, 3]
        y = [rng.gauss(0.0, 1.0) for _ in range(sum(sizes))]
        groups, start = [], 0
        for size in sizes:
            groups.append(list(range(start, start + size)))
            start += size
        sspe, dfpe = measurement._pure_error(groups, y)
        brute = 0.0
        for members in groups:
            pairs = sum(
                (y[i] - y[j]) ** 2
                for a, i in enumerate(members)
                for j in members[a + 1 :]
            )
            brute += pairs / len(members)
        self.assertAlmostEqual(sspe, brute, delta=1e-12 * brute)
        self.assertEqual(dfpe, sum(sizes) - len(sizes))

    def test_chi_square_3_quantile_inverts_the_density_integral(self) -> None:
        """The bisection quantile integrates back to 0.95 (Simpson on x = t^2)."""
        q = measurement._chi2_3_quantile(0.95)
        top, steps = math.sqrt(q), 4000
        h = top / steps

        def density(t: float) -> float:
            return 2.0 * t * t * math.exp(-t * t / 2.0) / math.sqrt(2.0 * math.pi)

        total = density(0.0) + density(top)
        total += sum((4 if i % 2 else 2) * density(i * h) for i in range(1, steps))
        self.assertAlmostEqual(total * h / 3.0, 0.95, delta=1e-12)
        self.assertAlmostEqual(q, 7.814727903251179, delta=1e-9)


class PeakMemoryTests(unittest.TestCase):
    """Peak-memory recording of each benchmark row (tracemalloc)."""

    def test_report_has_a_non_negative_peak_for_every_row_run(self) -> None:
        """Rows M18 and M06 each carry an integer peak of at least 0 bytes."""
        peak: dict[str, int] = {}
        records, row_time = measurement.run_rows("quick", ["M18", "M06"], peak)
        self.assertEqual(set(peak), set(row_time))
        self.assertEqual(set(peak), {"M06", "M18"})
        for row, value in peak.items():
            self.assertIsInstance(value, int, row)
            self.assertGreaterEqual(value, 0, row)
        summary = measurement.summarize(records, row_time, "quick", peak)
        for item in summary:
            self.assertEqual(item["row_peak_memory_bytes"], peak[item["row"]])
        report = measurement.format_row_report(row_time, peak)
        for row in peak:
            self.assertIn(row, report)
        self.assertIn("peak KiB", report)

    def test_no_peak_is_recorded_unless_requested(self) -> None:
        """Without the dictionary the summary says None and tracing is off."""
        records, row_time = measurement.run_rows("quick", ["M18"])
        summary = measurement.summarize(records, row_time, "quick")
        self.assertTrue(all(i["row_peak_memory_bytes"] is None for i in summary))
        self.assertFalse(tracemalloc.is_tracing())

    def test_peak_follows_the_allocation_of_a_case(self) -> None:
        """A case that holds 2 MB shows at least 2 MB; a trivial one far less."""

        def big(seed: int, sizes: dict[str, int]) -> measurement.Outcome:
            block = bytearray(2_000_000)
            return measurement.Outcome(len(block), 1, "call", [])

        def small(seed: int, sizes: dict[str, int]) -> measurement.Outcome:
            return measurement.Outcome(1, 1, "call", [])

        sizes = measurement.BUDGETS["quick"]
        heavy = measurement.Case("M99", "big", "none", "test", False, big)
        light = measurement.Case("M99", "small", "none", "test", False, small)
        self.assertGreaterEqual(
            measurement.measure_peak_memory(heavy, sizes), 2_000_000
        )
        self.assertLess(measurement.measure_peak_memory(light, sizes), 100_000)
        self.assertFalse(tracemalloc.is_tracing())

    def test_command_line_writes_the_peak_beside_the_runtime(self) -> None:
        """The JSON holds wall time and peak per row; ``memory=False`` skips it."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m18.json"
            self.assertEqual(
                measurement.run_cli(quick=True, only="M18", json_path=str(target)), 0
            )
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertGreaterEqual(payload["rows"]["M18"]["peak_memory_bytes"], 0)
            self.assertGreaterEqual(payload["rows"]["M18"]["wall_time_s"], 0.0)
            self.assertIn("tracemalloc", payload["meta"]["peak_memory"])
            self.assertEqual(
                measurement.run_cli(
                    quick=True, only="M18", json_path=str(target), memory=False
                ),
                0,
            )
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertIsNone(payload["rows"]["M18"]["peak_memory_bytes"])


class FullModeNewerRowsTests(unittest.TestCase):
    """Full-size run of the rows added after the first full run."""

    def test_newer_rows_are_the_rows_missing_from_the_first_full_run(self) -> None:
        """The first full run held M01, M04, M08, M10, M14 and M18."""
        first = {"M01", "M04", "M08", "M10", "M14", "M18"}
        self.assertEqual(
            set(measurement.NEWER_ROWS), set(measurement.row_ids()) - first
        )
        self.assertIn("M06", measurement.NEWER_ROWS)
        self.assertIn("M16", measurement.NEWER_ROWS)

    def test_full_mode_runs_a_single_row(self) -> None:
        """Row M12 in full mode: sizes and ceiling are those of the full budget."""
        peak: dict[str, int] = {}
        records, row_time = measurement.run_rows("full", ["M12"], peak)
        self.assertEqual(set(row_time), {"M12"})
        self.assertTrue(records)
        for record in records:
            self.assertEqual(record["status"], "ok", record)
            self.assertEqual(record["mode"], "full")
            self.assertEqual(record["fixture"], "FX-14-JCGM106")
        summary = measurement.summarize(records, row_time, "full", peak)
        for item in summary:
            self.assertEqual(
                item["row_wall_budget_s"], measurement.ROW_WALL_BUDGET_S["full"]["M12"]
            )
            self.assertGreaterEqual(item["row_peak_memory_bytes"], 0)

    def test_newer_flag_selects_the_newer_rows(self) -> None:
        """``run_cli(newer=True)`` asks for the newer rows (not executed here)."""
        calls: list[tuple[str, list[str]]] = []

        def fake(
            mode: str, only: list[str], peak: dict[str, int] | None = None
        ) -> tuple[list[dict[str, object]], dict[str, float]]:
            calls.append((mode, list(only)))
            return [], {}

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "newer.json"
            with mock.patch.object(measurement, "run_rows", fake):
                status = measurement.run_cli(
                    quick=False, newer=True, json_path=str(target)
                )
        self.assertEqual(status, 0)
        self.assertEqual(calls, [("full", list(measurement.NEWER_ROWS))])

    @unittest.skipUnless(os.environ.get("PROBSTAT_SLOW") == "1", "slow tier")
    def test_full_mode_of_every_newer_row(self) -> None:
        """Every newer row runs at full size (minutes; M13 needs its sample)."""
        peak: dict[str, int] = {}
        records, row_time = measurement.run_rows(
            "full", list(measurement.NEWER_ROWS), peak
        )
        self.assertEqual(set(row_time), set(measurement.NEWER_ROWS))
        self.assertEqual(set(peak), set(measurement.NEWER_ROWS))
        for record in records:
            self.assertIn(record["status"], ("ok", "not_run"), record)
        for value in peak.values():
            self.assertGreaterEqual(value, 0)
