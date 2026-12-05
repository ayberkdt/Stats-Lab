"""Regression tests of the reference calibration laboratory.

The lab (``examples/measurement_reference_calibration_lab.py``) drives an
``ExperimentCampaign`` through a synthetic bench calibration. These tests
import the lab without running ``main`` and check its numbers against the
roadmap fixtures whose IDs are in the test names:

- ``FX-02-SHARED-REF``: shared-reference covariance;
- ``FX-05-YORK-PEARSON``: the York and ordinary lines on Pearson's data;
- ``FX-05-INVERSE``: inverse prediction and its first-order gap;
- ``FX-08-SHARED-FLOOR``: the precision floor of a shared bias;
- ``FX-14-SPECIFIC-RISK``: the specific nonconformity risk;
- ``FX-14-CAL-VS-REPEATS``: one calibration plus two repeats against ten
  repeats, from the campaign's recommendation step;
- ``FX-12-EIG-SHARED-OFFSET``: information saturation.

Stored values are compared within half a unit of their last stored digit,
analytic values with the formula recomputed here at relative 1e-12, and the
Monte Carlo check within a few standard errors at the lab seed, never as an
expected value. Every case is synthetic.

References:
    [REF-JCGM-100-2008], [REF-JCGM-106-2012],
    [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008],
    [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import NormalDist
from types import ModuleType
from typing import Any

from uncertis.workflow import CampaignState, ExperimentCampaign

ROOT = Path(__file__).resolve().parents[1]
LAB_PATH = ROOT / "examples" / "measurement_reference_calibration_lab.py"
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}
RTOL = 1e-12


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-14-CAL-VS-REPEATS"``.

    Returns:
        The fixture dictionary.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return _ALL[fixture_id]


def half_unit(value: float) -> float:
    """Return half a unit in the last digit of a stored decimal.

    Args:
        value: The stored number as parsed from the fixture file.

    Returns:
        ``0.5 * 10**(-decimals)`` from the shortest repr of ``value``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    text = repr(float(value)).lower()
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    if mantissa.endswith(".0"):
        decimals = 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, stored: float, extra: float = 0.0) -> None:
        """Assert ``actual`` equals ``stored`` to half its last digit.

        Args:
            actual: Computed value.
            stored: Value from the fixture.
            extra: Additional absolute allowance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - stored),
            half_unit(stored) + extra,
            msg=f"{actual} vs stored {stored}",
        )


def load_lab() -> ModuleType:
    """Import the lab script as a module without running ``main``.

    Returns:
        The imported module.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    name = "_measurement_reference_calibration_lab_under_test"
    spec = importlib.util.spec_from_file_location(name, LAB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FixtureTests(StoredValueMixin):
    """The closed-form and published-value checks of the lab."""

    @classmethod
    def setUpClass(cls) -> None:
        """Import the lab once."""
        cls.lab = load_lab()

    def test_fx_02_shared_ref_covariance(self) -> None:
        """FX-02-SHARED-REF: covariance, difference, mean and the naive mean."""
        out = fixture("FX-02-SHARED-REF")["outputs"]
        got = self.lab.shared_reference_covariance()
        self.assertEqual(got["covariance"], tuple(tuple(row) for row in out["cov"]))
        self.assertEqual(got["var_difference"], out["var_difference"])
        self.assertEqual(got["var_mean"], out["var_mean"])
        self.assertEqual(
            got["var_mean_if_independent"], out["var_mean_if_independent_assumed"]
        )
        # w^T Sigma w recomputed from var_b = 4 and var_e = 1.
        self.assertEqual(got["var_mean"], 0.25 * (5 + 5 + 2 * 4))

    def test_fx_05_york_pearson_fits(self) -> None:
        """FX-05-YORK-PEARSON: York and OLS lines on Pearson's data."""
        out = fixture("FX-05-YORK-PEARSON")["outputs"]
        case = self.lab.york_pearson_case()
        york, ols = case["york"], case["ols"]
        self.assertStored(york.slope, out["slope"])
        self.assertStored(york.intercept, out["intercept"])
        self.assertStored(york.u_slope, out["u_slope"])
        self.assertStored(york.u_intercept, out["u_intercept"])
        self.assertStored(york.objective, out["chi2_S"])
        self.assertStored(york.reduced_chi_square, out["reduced_chi2"])
        self.assertStored(
            case["scaled_u_slope"], out["u_slope_scaled_by_sqrt_S_over_n_minus_2"]
        )
        self.assertStored(
            case["scaled_u_intercept"],
            out["u_intercept_scaled_by_sqrt_S_over_n_minus_2"],
        )
        self.assertStored(ols.slope, out["ols_slope"])
        self.assertStored(ols.intercept, out["ols_intercept"])
        self.assertTrue(york.converged)

    def test_fx_05_inverse_first_order_and_gap(self) -> None:
        """FX-05-INVERSE: first-order u exactly, Monte Carlo gap near 1 percent."""
        out = fixture("FX-05-INVERSE")["outputs"]
        got = self.lab.inverse_case()
        found, draws = got["prediction"], got["draws"]
        self.assertEqual(found.x, out["x"])
        self.assertStored(found.u_first_order, out["u_x_first_order"])
        for value, expected in zip(found.gradient, out["gradient_z_b_a"], strict=True):
            self.assertAlmostEqual(value, expected, delta=1e-12)
        # The stored full-size Monte Carlo value has its own error (1e6 draws).
        mcse = math.hypot(
            found.u_monte_carlo / math.sqrt(2.0 * (draws - 1)),
            out["u_x_monte_carlo_full_size"] / math.sqrt(2.0 * (10**6 - 1)),
        )
        self.assertLess(abs(found.u_monte_carlo - 0.13824), 4.0 * mcse)
        self.assertLess(
            abs(found.relative_gap - out["first_order_relative_gap_full_size"]),
            4.0 * mcse / out["u_x_first_order"],
        )
        self.assertGreater(found.relative_gap, 0.0)

    def test_fx_08_shared_floor(self) -> None:
        """FX-08-SHARED-FLOOR: 45 readings for u = 0.25; u = 0.20 is infeasible."""
        out = fixture("FX-08-SHARED-FLOOR")["outputs"]
        plans = self.lab.precision_floor()
        self.assertEqual(plans[0.25].n, out["n_for_u_0.25"])
        self.assertTrue(plans[0.25].feasible)
        self.assertIsNone(out["n_for_u_0.20"])
        self.assertFalse(plans[0.20].feasible)
        self.assertIsNone(plans[0.20].n)
        self.assertAlmostEqual(
            plans[0.25].floor_u ** 2, out["var_mean_n_infinite"], delta=1e-12
        )
        achieved = plans[0.25].achieved_u
        assert achieved is not None
        self.assertTrue(
            math.isclose(achieved, math.sqrt(1.0 / 45 + 0.04), rel_tol=RTOL)
        )
        self.assertLessEqual(achieved, 0.25)

    def test_fx_14_specific_risk(self) -> None:
        """FX-14-SPECIFIC-RISK: Phi((L - mean) / sd) is the risk of accepting."""
        out = fixture("FX-14-SPECIFIC-RISK")["outputs"]
        got = self.lab.specific_risk_case()
        risk = got["permissive"].specific_risk
        assert risk is not None
        self.assertStored(risk, out["P_nonconforming"])
        self.assertTrue(
            math.isclose(risk, NormalDist().cdf((500.0 - 505.0) / 5.0), rel_tol=RTOL)
        )
        self.assertEqual(str(got["permissive"].decision), "accept")
        self.assertEqual(str(got["strict"].decision), "inconclusive")
        self.assertIsNone(got["strict"].specific_risk)

    def test_fx_12_eig_shared_offset(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: n = 1, 5, 20 and the limit."""
        out = fixture("FX-12-EIG-SHARED-OFFSET")["outputs"]
        got = self.lab.information_saturation()
        for n, key in ((1, "EIG_n1"), (5, "EIG_n5"), (20, "EIG_n20")):
            self.assertStored(got["gains"][n], out[key])
            formula = 0.5 * math.log(1.0 + 4.0 / (1.0 / n + 0.5))
            self.assertTrue(math.isclose(got["gains"][n], formula, rel_tol=RTOL))
        self.assertStored(got["limit"], out["EIG_limit"])


class CampaignLabTests(StoredValueMixin):
    """The main campaign and its branches, run once."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the main campaign and the three branches once."""
        cls.lab = load_lab()
        cls.main_run = cls.lab.run_reference_campaign()
        cls.campaign = cls.main_run["campaign"]
        cls.confounded = cls.lab.run_confounded_branch()
        cls.failing = cls.lab.run_failing_branch()

    def test_fx_14_cal_vs_repeats_recommendation(self) -> None:
        """FX-14-CAL-VS-REPEATS: net value 0.178972 against 0.167831."""
        out = fixture("FX-14-CAL-VS-REPEATS")["outputs"]
        proposal = self.campaign.result("proposal")[0]
        rows = {r["option"]: r for r in proposal["ranking"]}
        ten, mixed = rows["10 repeats"], rows["1 calibration + 2 repeats"]
        self.assertStored(ten["effective_noise_variance"], out["r_eff_A"])
        self.assertStored(mixed["effective_noise_variance"], out["r_eff_B"])
        self.assertStored(ten["evsi"], out["EVSI_A"])
        self.assertStored(mixed["evsi"], out["EVSI_B"])
        self.assertStored(ten["net_value"], out["net_A"])
        self.assertStored(mixed["net_value"], out["net_B"])
        self.assertAlmostEqual(mixed["net_value"], 0.178972, delta=5e-7)
        self.assertAlmostEqual(ten["net_value"], 0.167831, delta=5e-7)
        self.assertEqual(proposal["recommendation"], "1 calibration + 2 repeats")
        self.assertEqual(proposal["ranking"][0]["option"], "1 calibration + 2 repeats")

    def test_fx_14_cal_vs_repeats_information_gain_agrees(self) -> None:
        """FX-14-CAL-VS-REPEATS: the information gain ranks the options alike."""
        proposal = self.campaign.result("proposal")[0]
        for row in proposal["ranking"]:
            expected = 0.5 * math.log1p(1.0 / row["effective_noise_variance"])
            self.assertTrue(
                math.isclose(row["expected_information_gain"], expected, rel_tol=1e-10)
            )
        gains = [r["expected_information_gain"] for r in proposal["ranking"]]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_fx_08_shared_floor_is_the_campaign_feasibility(self) -> None:
        """FX-08-SHARED-FLOOR: the feasibility stage records 45 and infeasible."""
        rows = self.campaign.result("feasibility")["targets"]
        self.assertEqual(rows[0]["n"], 45)
        self.assertFalse(rows[1]["feasible"])

    def test_main_campaign_counts_and_state(self) -> None:
        """The plan is performed, one record is excluded, one plan was refused."""
        ledger = self.campaign.ledger()
        self.assertEqual(self.campaign.state, CampaignState.CLOSED)
        self.assertEqual(ledger.runs_planned, 51)
        self.assertEqual(ledger.runs_performed, 51)
        self.assertEqual(self.campaign.plan_status("P1"), "performed")
        self.assertLess(ledger.independent_units, ledger.runs_performed)
        self.assertEqual(ledger.blocked_attempts, 1)
        self.assertEqual(ledger.evaluations, 20_000)
        self.assertIn("exceeds the remaining budget", self.main_run["refused"])
        self.assertTrue(math.isclose(ledger.actual_cost, 51 * 0.002, rel_tol=RTOL))
        qc = self.campaign.result("qc")
        self.assertEqual([e["status"] for e in qc["excluded"]], ["saturated"])
        saturated = [
            o for o in self.campaign.observations if o.record.status == "saturated"
        ]
        self.assertEqual(saturated[0].record.indication, 100.0)
        self.assertEqual(saturated[0].extras["instrument_id"], "THERM-07")
        self.assertEqual(saturated[0].extras["reference_id"], "REF-A")
        self.assertTrue(saturated[0].record.timestamp.startswith("2026-03-10T"))

    def test_expired_certificate_is_flagged_not_hidden(self) -> None:
        """The reference certificate expired in 2025; the review and decision say so."""
        qc = self.campaign.result("qc")
        self.assertEqual(qc["certificate"]["state"], "chain incomplete")
        self.assertIn(
            "no applicable certificate", " ".join(qc["certificate"]["problems"])
        )
        self.assertEqual(
            self.campaign.result("conformity")["evidence_status"], "chain incomplete"
        )
        self.assertIn("chain incomplete", self.campaign.to_markdown())

    def test_fits_recover_the_synthetic_gain_within_their_uncertainty(self) -> None:
        """Both fits lie within 4 standard errors of the true gain (fixed seed)."""
        for method in ("ols", "york"):
            fit = self.campaign.fit_by_method(method)["fit"]
            self.assertLess(
                abs(fit["slope"] - self.lab.GAIN), 4.0 * fit["u_slope"], method
            )
        self.assertTrue(self.campaign.fit_by_method("york")["fit"]["converged"])
        self.assertEqual(self.campaign.result("calibrate")["method"], "york")
        self.assertTrue(
            self.campaign.fit.slope
            == self.campaign.fit_by_method("york")["fit"]["slope"]
        )

    def test_inference_validation_and_extrapolation(self) -> None:
        """The item is inferred in range; the held-out level 60 is an extrapolation."""
        inference = self.campaign.result("infer")[0]
        self.assertFalse(inference["extrapolation"])
        self.assertLess(abs(inference["x"] - 44.2), 4.0 * inference["u_combined"])
        self.assertTrue(
            math.isclose(
                inference["u_combined"],
                math.hypot(inference["u_first_order"], self.lab.SHARED_U),
                rel_tol=RTOL,
            )
        )
        checks = {c["reference"]: c for c in self.campaign.result("validate")["checks"]}
        self.assertFalse(checks[35.0]["extrapolation"])
        self.assertTrue(checks[60.0]["extrapolation"])
        self.assertIn("extrapolation", checks[60.0]["warning"])
        self.assertIn("extrapolation", self.campaign.to_markdown())

    def test_tolerance_decision_has_an_inconclusive_outcome(self) -> None:
        """The strict rule leaves the item inconclusive; the report keeps it."""
        decided = self.campaign.result("conformity")
        self.assertEqual(decided["decision"], "inconclusive")
        self.assertIsNone(decided["specific_risk"])
        mean, sd = decided["mean"], decided["standard_deviation"]
        probability = NormalDist(mean, sd).cdf(self.lab.UPPER_LIMIT)
        self.assertTrue(
            math.isclose(decided["conformance_probability"], probability, rel_tol=1e-9)
        )
        self.assertLess(0.05, probability)
        self.assertLess(probability, 0.95)

    def test_confounded_design_is_flagged_and_biases_the_slope(self) -> None:
        """Standard order with drift: flagged, correlation above 0.8, slope biased."""
        plan = self.confounded.plans()[0]
        self.assertFalse(plan["randomized"])
        self.assertTrue(plan["confounded"])
        self.assertGreater(plan["order_level_correlation"], 0.8)
        flags = self.confounded.result("qc")["flags"]
        self.assertTrue(any("confounded with time" in f for f in flags))
        main_plan = self.campaign.plans()[0]
        self.assertTrue(main_plan["randomized"])
        self.assertFalse(main_plan["confounded"])
        self.assertGreater(self.confounded.fit.slope, self.lab.GAIN)
        self.assertEqual(self.confounded.state, CampaignState.DECISION_RECORDED)

    def test_unsuccessful_branch_records_the_refusal_and_the_failure(self) -> None:
        """No fit was made; a refusal, a failed attempt and a closure are kept."""
        kinds = [e.kind for e in self.failing.events]
        self.assertNotIn("calibrate", kinds)
        self.assertIn("blocked", kinds)
        self.assertIn("fail", kinds)
        self.assertEqual(self.failing.state, CampaignState.CLOSED)
        self.assertEqual(self.failing.ledger().failed_attempts, 1)
        self.assertIsNone(self.failing.fit)
        text = self.failing.to_markdown()
        self.assertIn("1 failed attempt", text)
        self.assertIn("calibration unsuccessful", text)

    def test_reclassification_demo_follows_the_rule(self) -> None:
        """Held-out runs need an explicit reclassification and a new validation."""
        demo = self.lab.reclassification_demo(self.main_run["snapshot"])
        self.assertIn("reclassify them first", demo["refusal"])
        self.assertEqual(demo["state_after_reclassify"], "qc reviewed")
        self.assertIn("new validation request", demo["validation_refusal"])
        self.assertGreater(
            demo["n_calibration"], self.campaign.result("calibrate")["n"]
        )

    def test_record_resumes_with_its_hashes(self) -> None:
        """The saved record resumes to the same head, and a changed byte fails."""
        text = self.campaign.to_json()
        resumed = ExperimentCampaign.from_json(text)
        self.assertEqual(resumed.head_sha256, self.campaign.head_sha256)
        self.assertEqual(resumed.to_markdown(), self.campaign.to_markdown())
        data = json.loads(text)
        data["config"]["unit"] = "K"
        with self.assertRaises(Exception) as caught:
            ExperimentCampaign.from_json(json.dumps(data))
        self.assertEqual(type(caught.exception).__name__, "CampaignIntegrityError")

    def test_residual_summary_is_computed_from_the_stored_residuals(self) -> None:
        """The figure's numbers are the stored residuals' mean and spread."""
        summary = self.lab.residual_summary(self.campaign)
        rows = self.campaign.result("calibrate")["residuals"]
        self.assertEqual(summary["n"], len(rows))
        values = [r["residual"] for r in rows]
        mean = math.fsum(values) / len(values)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
        self.assertTrue(math.isclose(summary["sd"], sd, rel_tol=RTOL))
        self.assertEqual(sorted(summary["means"]), ["S1", "S2", "S3"])

    def test_synthetic_data_are_labelled_and_reproducible(self) -> None:
        """The report says the case is synthetic, and a rerun gives the same record."""
        self.assertIn("Synthetic case", self.campaign.to_markdown())
        again = self.lab.run_reference_campaign()["campaign"]
        self.assertEqual(again.to_json(), self.campaign.to_json())


class MainTests(unittest.TestCase):
    """The lab script runs end to end and writes its record and figure."""

    def test_main_prints_and_writes_files(self) -> None:
        """``main`` prints every part and writes the record, report and figure."""
        lab = load_lab()
        with tempfile.TemporaryDirectory() as folder:
            lab.OUTPUT = Path(folder)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                lab.main()
            text = buffer.getvalue()
            for part in ("FX-02-SHARED-REF", "FX-05-INVERSE", "recommendation:"):
                self.assertIn(part, text)
            self.assertTrue(
                (Path(folder) / "reference-calibration-record.json").is_file()
            )
            self.assertTrue(
                (Path(folder) / "reference-calibration-report.md").is_file()
            )
            if "Matplotlib is not installed" not in text:
                figure = Path(folder) / "measurement-reference-calibration.png"
                self.assertTrue(figure.is_file())


if __name__ == "__main__":
    unittest.main()
