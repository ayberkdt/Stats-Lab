"""Tests for traceability chains, drift risk and the laboratory baselines.

Inputs and expected numbers come from the fixtures of the measurement
roadmap (``docs/research/measurement-roadmap/data/fixtures.json``), whose ID
is in each test name. Analytic values are also recomputed here from their
formulas and compared at relative 1e-12; stored or printed values are
compared within half a unit of their last stored digit. Monte Carlo and
bootstrap runs are independent checks within their standard error, with a
fixed seed, never expected values.

References:
    [REF-POSSOLO-2015], [REF-ILAC-G24-2022], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from datetime import date
from pathlib import Path
from statistics import NormalDist
from typing import Any

from uncertis.measurement import (
    CalibrationCertificate,
    CertificateStatus,
    LinearDriftModel,
    TraceabilityGraph,
    TraceabilityNode,
    TraceabilityState,
    TwoDofChain,
    heater_step_response,
    lag_peak,
    node_energy_balance,
    pixel_covariance,
    pixel_mean_uncertainty,
    recalibration_interval,
    tilt_from_gravity,
    tilt_uncertainty,
    weibull_strength_summary,
)

FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-15-DRIFT-OOT"``.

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
    """Assertion against a stored or printed decimal."""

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


def day(offset: int) -> date:
    """Return a date ``offset`` days after 2024-01-01.

    Args:
        offset: Days.

    Returns:
        The date.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return date.fromordinal(date(2024, 1, 1).toordinal() + offset)


def certificate(
    cid: str,
    inst: str,
    ref: str,
    u: float,
    *,
    start: int = 0,
    end: int | None = 364,
    digest: str = "sha256:ab",
    status: CertificateStatus = CertificateStatus.ISSUED,
    low: float = 0.0,
    high: float = 100.0,
) -> CalibrationCertificate:
    """Build a synthetic certificate record for a test.

    Args:
        cid: Certificate ID.
        inst: Calibrated node.
        ref: Reference node.
        u: Standard uncertainty.
        start: Validity start, days after 2024-01-01.
        end: Validity end, or ``None`` for no stated limit.
        digest: Raw digest text.
        status: Certificate status.
        low: Range low end.
        high: Range high end.

    Returns:
        A synthetic certificate.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return CalibrationCertificate(
        cid,
        inst,
        ref,
        "synthetic laboratory",
        day(start),
        day(start),
        None if end is None else day(end),
        "length",
        "mm",
        low,
        high,
        u,
        2.0,
        status,
        digest,
    )


def shared_standard_nodes() -> list[TraceabilityNode]:
    """Return the nodes of FX-15-SHARED-STANDARD.

    Returns:
        National standard, laboratory reference and instruments A and B.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    inp = fixture("FX-15-SHARED-STANDARD")["inputs"]
    return [
        TraceabilityNode("national", inp["u_national"], "mm"),
        TraceabilityNode(
            "lab_ref", inp["u_lab_reference_calibration"], "mm", "national"
        ),
        TraceabilityNode("A", inp["u_instrument_A"], "mm", "lab_ref"),
        TraceabilityNode("B", inp["u_instrument_B"], "mm", "lab_ref"),
    ]


class SharedStandardTests(StoredValueMixin):
    """Calibration chain with one shared standard."""

    def test_fx_15_shared_standard_covariance(self) -> None:
        """FX-15-SHARED-STANDARD: correlation, difference and mean."""
        out = fixture("FX-15-SHARED-STANDARD")["outputs"]
        graph = TraceabilityGraph(shared_standard_nodes())
        sg = graph.source_graph(["A", "B"])
        cov = sg.covariance()
        u_ref2 = 0.01**2 + 0.015**2
        self.assertAlmostEqual(cov[0][0], u_ref2 + 0.02**2, delta=1e-15)
        self.assertAlmostEqual(cov[0][1], u_ref2, delta=1e-15)
        corr = cov[0][1] / math.sqrt(cov[0][0] * cov[1][1])
        self.assertStored(corr, out["corr_AB"])
        diff = math.sqrt(sg.combination_variance({"A": 1.0, "B": -1.0}))
        mean = math.sqrt(sg.combination_variance({"A": 0.5, "B": 0.5}))
        self.assertStored(diff, out["u_difference"])
        self.assertStored(mean, out["u_mean"])
        self.assertStored(math.sqrt(u_ref2), out["u_lab_reference"])
        # analytic recomputation at 1e-12
        self.assertLess(abs(diff - math.hypot(0.02, 0.025)) / diff, 1e-12)
        self.assertLess(
            abs(mean - math.sqrt(u_ref2 + 0.25 * (0.02**2 + 0.025**2))) / mean,
            1e-12,
        )

    def test_fx_15_shared_standard_independent_comparison(self) -> None:
        """FX-15-SHARED-STANDARD: independent treatment misstates both."""
        out = fixture("FX-15-SHARED-STANDARD")["outputs"]
        sg = TraceabilityGraph(shared_standard_nodes()).source_graph(["A", "B"])
        cov = sg.covariance()
        var_a, var_b = cov[0][0], cov[1][1]
        diff_indep = math.sqrt(var_a + var_b)
        mean_indep = 0.5 * math.sqrt(var_a + var_b)
        self.assertStored(diff_indep, out["u_difference_if_independent"])
        self.assertStored(mean_indep, out["u_mean_if_independent"])
        self.assertGreater(diff_indep, math.sqrt(sg.combination_variance([1, -1])))
        self.assertLess(mean_indep, math.sqrt(sg.combination_variance([0.5, 0.5])))

    def test_fx_15_shared_standard_monte_carlo(self) -> None:
        """FX-15-SHARED-STANDARD: simulation of the DAG within 6/sqrt(M)."""
        out = fixture("FX-15-SHARED-STANDARD")["outputs"]
        sg = TraceabilityGraph(shared_standard_nodes()).source_graph(["A", "B"])
        m = 20000
        draws = sg.sample(m, seed=15)
        d = [a - b for a, b in draws]
        sd = math.sqrt(sum(v * v for v in d) / m)
        self.assertLess(abs(sd - out["u_difference"]) / out["u_difference"], 6 / m**0.5)

    def test_shared_node_is_one_latent_source(self) -> None:
        """The shared standards appear once in the exported source graph."""
        sg = TraceabilityGraph(shared_standard_nodes()).source_graph(["A", "B"])
        self.assertEqual(
            sorted(s.source_id for s in sg.sources), ["A", "B", "lab_ref", "national"]
        )
        self.assertEqual(len(sg.latent_instances()), 4)


class GraphRuleTests(unittest.TestCase):
    """Rejections, flags and certificate selection."""

    def test_cycle_is_rejected(self) -> None:
        """A cycle in the chain raises."""
        nodes = [
            TraceabilityNode("a", 0.1, "mm", "b"),
            TraceabilityNode("b", 0.1, "mm", "a"),
        ]
        with self.assertRaisesRegex(ValueError, "cycle"):
            TraceabilityGraph(nodes)

    def test_self_reference_and_duplicates_are_rejected(self) -> None:
        """A node traced to itself or declared twice raises."""
        with self.assertRaisesRegex(ValueError, "itself"):
            TraceabilityNode("a", 0.1, "mm", "a")
        with self.assertRaisesRegex(ValueError, "unique"):
            TraceabilityGraph(
                [TraceabilityNode("a", 0.1, "mm"), TraceabilityNode("a", 0.2, "mm")]
            )

    def test_unit_mismatch_is_rejected(self) -> None:
        """A node and its parent must use the same unit."""
        with self.assertRaisesRegex(ValueError, "unit"):
            TraceabilityGraph(
                [
                    TraceabilityNode("r", 0.1, "mm"),
                    TraceabilityNode("i", 0.1, "K", "r"),
                ]
            )

    def test_missing_upstream_link_is_flagged(self) -> None:
        """A parent that is not a node gives an incomplete chain."""
        graph = TraceabilityGraph(
            [TraceabilityNode("i", 0.1, "mm", "ghost")],
            [certificate("c1", "i", "ghost", 0.1)],
        )
        self.assertEqual(graph.missing_links(), (("i", "ghost"),))
        res = graph.assess("i", day(10))
        self.assertIs(res.state, TraceabilityState.CHAIN_INCOMPLETE)
        self.assertTrue(any("missing upstream" in p for p in res.problems))
        with self.assertRaisesRegex(ValueError, "missing upstream"):
            graph.source_graph(["i"])

    def test_certificate_must_match_the_chain(self) -> None:
        """A certificate naming the wrong reference or unit is rejected."""
        nodes = shared_standard_nodes()
        with self.assertRaisesRegex(ValueError, "not the parent"):
            TraceabilityGraph(nodes, [certificate("c", "A", "national", 0.02)])
        bad_unit = CalibrationCertificate(
            "c",
            "A",
            "lab_ref",
            "synthetic laboratory",
            day(0),
            day(0),
            None,
            "length",
            "K",
            0.0,
            1.0,
            0.02,
            2.0,
        )
        with self.assertRaisesRegex(ValueError, "unit"):
            TraceabilityGraph(nodes, [bad_unit])

    def test_certificate_validation(self) -> None:
        """Unsupported status, k < 1 and date errors are refused."""
        with self.assertRaises(ValueError):
            certificate("c", "A", "lab_ref", 0.02, status="bogus")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "coverage_factor"):
            CalibrationCertificate(
                "c", "A", "r", "x", day(0), day(0), None, "q", "mm",
                0.0, 1.0, 0.1, 0.5,
            )  # fmt: skip
        with self.assertRaisesRegex(ValueError, "valid_until"):
            certificate("c", "A", "r", 0.1, start=10, end=5)

    def test_historical_certificate_is_selected_by_date_and_range(self) -> None:
        """Earlier certificates stay; the one in force at the date is chosen."""
        nodes = shared_standard_nodes()
        certs = [
            certificate("old", "A", "lab_ref", 0.02, start=0, end=364),
            certificate("new", "A", "lab_ref", 0.02, start=365, end=729),
            certificate("narrow", "A", "lab_ref", 0.02, start=366, end=729, high=10.0),
            certificate(
                "gone", "A", "lab_ref", 0.02, status=CertificateStatus.WITHDRAWN
            ),
        ]
        graph = TraceabilityGraph(nodes, certs)
        pick = graph.select_certificate
        self.assertEqual(pick("A", day(100)).certificate_id, "old")  # type: ignore[union-attr]
        self.assertEqual(pick("A", day(400), 50.0).certificate_id, "new")  # type: ignore[union-attr]
        self.assertEqual(pick("A", day(400), 5.0).certificate_id, "narrow")  # type: ignore[union-attr]
        self.assertIsNone(pick("A", day(800)))
        self.assertEqual(len(graph.certificates), 4)

    def test_assessment_states(self) -> None:
        """Expired, undigested and complete evidence give three states."""
        nodes = shared_standard_nodes()
        full = [
            certificate("c_ref", "lab_ref", "national", 0.015),
            certificate("c_a", "A", "lab_ref", 0.02),
            certificate("c_b", "B", "lab_ref", 0.025, digest=""),
        ]
        graph = TraceabilityGraph(nodes, full)
        ok = graph.assess("A", day(100))
        self.assertIs(ok.state, TraceabilityState.METADATA_VERIFIED)
        self.assertEqual(ok.path, ("A", "lab_ref", "national"))
        self.assertEqual(ok.certificates, ("c_a", "c_ref"))
        self.assertIn("no traceability is confirmed", ok.notes[0])
        open_ev = graph.assess("B", day(100))
        self.assertIs(open_ev.state, TraceabilityState.EXTERNAL_EVIDENCE_REQUIRED)
        expired = graph.assess("A", day(400))
        self.assertIs(expired.state, TraceabilityState.CHAIN_INCOMPLETE)
        self.assertTrue(any("no applicable certificate" in p for p in expired.problems))
        out_of_range = graph.assess("A", day(100), 500.0)
        self.assertIs(out_of_range.state, TraceabilityState.CHAIN_INCOMPLETE)

    def test_interval_is_not_an_expiry(self) -> None:
        """A certificate without a stated limit does not expire."""
        graph = TraceabilityGraph(
            shared_standard_nodes(),
            [
                certificate("c_ref", "lab_ref", "national", 0.015, end=None),
                certificate("c_a", "A", "lab_ref", 0.02, end=None),
            ],
        )
        res = graph.assess("A", day(5000))
        self.assertIs(res.state, TraceabilityState.METADATA_VERIFIED)

    def test_uncertainty_inconsistent_with_node_is_flagged(self) -> None:
        """A stated uncertainty that differs from the node's is a problem."""
        graph = TraceabilityGraph(
            shared_standard_nodes(),
            [
                certificate("c_ref", "lab_ref", "national", 0.015),
                certificate("c_a", "A", "lab_ref", 0.03),
            ],
        )
        res = graph.assess("A", day(1))
        self.assertIs(res.state, TraceabilityState.CHAIN_INCOMPLETE)

    def test_expanded_uncertainty_uses_stated_factor(self) -> None:
        """The coverage factor is the stated one, never assumed to be 2."""
        cert = CalibrationCertificate(
            "c", "A", "r", "x", day(0), day(0), None, "q", "mm",
            0.0, 1.0, 0.1, 3.0,
        )  # fmt: skip
        self.assertAlmostEqual(cert.expanded_uncertainty, 0.3, delta=1e-15)


class DriftTests(StoredValueMixin):
    """Out-of-tolerance probability and the interval search."""

    model = LinearDriftModel(0.05, 0.02, 0.01, 0.3)

    def test_fx_15_drift_oot_probabilities(self) -> None:
        """FX-15-DRIFT-OOT: stored probabilities by month and the formula."""
        stored = fixture("FX-15-DRIFT-OOT")["outputs"]["P_oot_by_month"]
        phi = NormalDist().cdf
        for month, value in stored.items():
            t = float(month)
            got = self.model.out_of_tolerance_probability(t)
            self.assertStored(got, value)
            m, s = 0.02 * t, math.hypot(0.05, 0.01 * t)
            formula = phi((-0.3 - m) / s) + 1.0 - phi((0.3 - m) / s)
            if got > 1e-3:
                self.assertLess(abs(got - formula) / got, 1e-12)

    def test_fx_15_drift_oot_longest_interval(self) -> None:
        """FX-15-DRIFT-OOT: the longest interval with risk at most 0.05."""
        expected = fixture("FX-15-DRIFT-OOT")["outputs"][
            "longest_interval_with_P_oot_le_0.05_months"
        ]
        rec = recalibration_interval(
            self.model,
            risk_limit=0.05,
            candidates=range(1, 25),
            policy_maximum=24.0,
        )
        self.assertEqual(rec.interval, expected)
        self.assertEqual(rec.limited_by, "risk")
        self.assertTrue(rec.requires_review)
        self.assertLessEqual(rec.risk_at_interval, 0.05)  # type: ignore[arg-type]
        # exhaustive check: 8 months is the first over the limit
        self.assertGreater(self.model.out_of_tolerance_probability(8.0), 0.05)

    def test_policy_maximum_cannot_be_exceeded(self) -> None:
        """A tight mandated maximum caps the interval below the risk bound."""
        rec = recalibration_interval(
            self.model, risk_limit=0.05, candidates=range(1, 25), policy_maximum=5.0
        )
        self.assertEqual(rec.interval, 5.0)
        self.assertEqual(rec.limited_by, "policy_maximum")
        self.assertTrue(all(c <= 5.0 for c in rec.candidates))
        rec2 = recalibration_interval(
            self.model, risk_limit=0.05, candidates=[3, 6, 9], policy_maximum=24.0
        )
        self.assertEqual(rec2.interval, 6.0)

    def test_no_acceptable_interval_is_reported(self) -> None:
        """A limit that even the shortest candidate violates gives None."""
        rec = recalibration_interval(
            self.model, risk_limit=1e-9, candidates=[3, 6], policy_maximum=24.0
        )
        self.assertIsNone(rec.interval)
        self.assertIsNone(rec.risk_at_interval)

    def test_scan_stops_at_first_violation(self) -> None:
        """A later candidate with low risk is not chosen across a violation."""
        wobble = LinearDriftModel(0.05, -0.05, 0.001, 0.3, initial_mean=0.3)
        risks = [wobble.out_of_tolerance_probability(t) for t in (0.5, 4.0, 8.0)]
        self.assertGreater(risks[0], 0.1)
        self.assertLess(risks[1], 0.1)
        self.assertLess(risks[2], 0.1)
        rec = recalibration_interval(
            wobble, risk_limit=0.1, candidates=[0.5, 4, 8], policy_maximum=10.0
        )
        self.assertIsNone(rec.interval)
        self.assertEqual(rec.limited_by, "risk")

    def test_fx_15_drift_oot_simulation_at_12_months(self) -> None:
        """FX-15-DRIFT-OOT: simulation at 12 months within 4 standard errors."""
        rng = random.Random(15)
        m = 40000
        hits = sum(
            abs(rng.gauss(0.0, 0.05) + rng.gauss(0.02, 0.01) * 12.0) > 0.3
            for _ in range(m)
        )
        p = hits / m
        exact = self.model.out_of_tolerance_probability(12.0)
        self.assertLess(abs(p - exact), 4 * math.sqrt(exact * (1 - exact) / m))

    def test_invalid_inputs(self) -> None:
        """Bad parameters are refused."""
        with self.assertRaises(ValueError):
            LinearDriftModel(0.0, 0.02, 0.0, 0.3)
        with self.assertRaises(ValueError):
            LinearDriftModel(0.05, 0.02, 0.01, 0.0)
        with self.assertRaises(ValueError):
            self.model.out_of_tolerance_probability(-1.0)
        with self.assertRaises(ValueError):
            recalibration_interval(
                self.model, risk_limit=1.5, candidates=[1], policy_maximum=2.0
            )
        with self.assertRaises(ValueError):
            recalibration_interval(
                self.model, risk_limit=0.1, candidates=[], policy_maximum=2.0
            )


class TiltTests(StoredValueMixin):
    """Static tilt from gravity (FX-16-LAB-BASELINES)."""

    sigma = 0.01
    g = 9.80665

    def test_fx_16_lab_tilt_analytic(self) -> None:
        """FX-16-LAB-BASELINES: first-order u(pitch) and u(roll)."""
        tilt = fixture("FX-16-LAB-BASELINES")["outputs"]["tilt"]
        for key, deg in (("pitch_0", 0.0), ("pitch_60", 60.0), ("pitch_80", 80.0)):
            res = tilt_uncertainty(math.radians(deg), self.sigma, self.g)
            self.assertStored(res.u_pitch, tilt[key]["u_pitch_analytic"])
            self.assertStored(res.u_roll, tilt[key]["u_roll_analytic"])
            self.assertLess(
                abs(res.u_roll - self.sigma / (self.g * math.cos(math.radians(deg))))
                / res.u_roll,
                1e-12,
            )
            self.assertTrue(res.first_order_valid)
        eighty = tilt_uncertainty(math.radians(80.0), self.sigma, self.g)
        self.assertAlmostEqual(eighty.roll_growth, 5.8, delta=0.05)

    def test_fx_16_lab_tilt_roll_singularity(self) -> None:
        """FX-16-LAB-BASELINES: roll is undefined at 90 degrees of pitch."""
        res = tilt_uncertainty(math.pi / 2, self.sigma, self.g)
        self.assertTrue(math.isinf(res.u_roll))
        self.assertFalse(res.first_order_valid)
        # the flag trips about 0.2 degrees (3 sigma / g) from vertical
        near = tilt_uncertainty(math.radians(89.9), self.sigma, self.g)
        far = tilt_uncertainty(math.radians(89.7), self.sigma, self.g)
        self.assertFalse(near.first_order_valid)
        self.assertTrue(far.first_order_valid)

    def test_tilt_inverts_the_gravity_vector(self) -> None:
        """The atan2 formulas recover the angles of the exact reading."""
        p, r = math.radians(35.0), math.radians(20.0)
        a = (
            -self.g * math.sin(p),
            self.g * math.cos(p) * math.sin(r),
            self.g * math.cos(p) * math.cos(r),
        )
        gp, gr = tilt_from_gravity(*a)
        self.assertAlmostEqual(gp, p, delta=1e-14)
        self.assertAlmostEqual(gr, r, delta=1e-14)
        with self.assertRaises(ValueError):
            tilt_from_gravity(0.0, 0.0, 0.0)

    def test_fx_16_lab_tilt_monte_carlo(self) -> None:
        """FX-16-LAB-BASELINES: simulation agrees within 3 % (independent)."""
        rng = random.Random(16)
        roll = math.radians(20.0)
        m = 20000
        for deg in (0.0, 60.0, 80.0):
            p = math.radians(deg)
            truth = (
                -self.g * math.sin(p),
                self.g * math.cos(p) * math.sin(roll),
                self.g * math.cos(p) * math.cos(roll),
            )
            ps, rs = [], []
            for _ in range(m):
                gp, gr = tilt_from_gravity(
                    *(c + rng.gauss(0, self.sigma) for c in truth)
                )
                ps.append(gp - p)
                rs.append(gr - roll)
            sd_p = math.sqrt(sum(v * v for v in ps) / m)
            sd_r = math.sqrt(sum(v * v for v in rs) / m)
            exact = tilt_uncertainty(p, self.sigma, self.g)
            self.assertLess(abs(sd_p / exact.u_pitch - 1.0), 0.03)
            self.assertLess(abs(sd_r / exact.u_roll - 1.0), 0.03)

    def test_fx_16_lab_tilt_rayleigh_at_90_degrees(self) -> None:
        """FX-16-LAB-BASELINES: u(pitch) at 90 degrees is the Rayleigh value."""
        rng = random.Random(90)
        m = 40000
        devs = []
        for _ in range(m):
            gp, _ = tilt_from_gravity(
                -self.g + rng.gauss(0, self.sigma),
                rng.gauss(0, self.sigma),
                rng.gauss(0, self.sigma),
            )
            devs.append(gp - math.pi / 2)
        mean = sum(devs) / m
        sd = math.sqrt(sum((v - mean) ** 2 for v in devs) / (m - 1))
        rayleigh = math.sqrt(2.0 - math.pi / 2.0) * self.sigma / self.g
        self.assertLess(abs(sd / rayleigh - 1.0), 0.02)
        stored = fixture("FX-16-LAB-BASELINES")["outputs"]["tilt"]["pitch_90"]
        self.assertLess(abs(rayleigh / stored["u_pitch_MC"] - 1.0), 0.005)


class TwoDofTests(StoredValueMixin):
    """Fixed-free two-mass chain (FX-16-LAB-BASELINES)."""

    def test_fx_16_lab_chain_eigenvalues_and_golden_ratio(self) -> None:
        """FX-16-LAB-BASELINES: eigenvalues (3 -+ sqrt 5)/2, ratio phi^2."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        modes = TwoDofChain().modes()
        for got, want in zip(modes.eigenvalues, out["eigenvalues"], strict=True):
            self.assertStored(got, want)
        for got, want in zip(modes.omega, out["omega"], strict=True):
            self.assertStored(got, want)
        s5 = math.sqrt(5.0)
        self.assertLess(abs(modes.eigenvalues[0] - (3 - s5) / 2) / 0.38, 1e-12)
        self.assertLess(abs(modes.eigenvalues[1] - (3 + s5) / 2) / 2.6, 1e-12)
        ratio = modes.omega[1] / modes.omega[0]
        self.assertStored(ratio, out["omega_ratio"])
        phi = (1 + s5) / 2
        self.assertLess(abs(ratio - phi * phi) / ratio, 1e-12)

    def test_fx_16_lab_chain_first_order_frequency_uncertainty(self) -> None:
        """FX-16-LAB-BASELINES: first-order u(omega) and a simulation."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        chain = TwoDofChain()
        u = chain.omega_uncertainty(0.01, 0.01)
        for got, want in zip(u, out["u_omega_first_order"], strict=True):
            self.assertStored(got, want)
        rng = random.Random(1618)
        m = 20000
        w = ([], [])
        for _ in range(m):
            sample = TwoDofChain(
                1.0, 1.0, 1.0 + rng.gauss(0, 0.01), 1.0 + rng.gauss(0, 0.01)
            ).modes()
            w[0].append(sample.omega[0])
            w[1].append(sample.omega[1])
        for k, ref in enumerate(out["u_omega_MC"]):
            mean = sum(w[k]) / m
            sd = math.sqrt(sum((v - mean) ** 2 for v in w[k]) / (m - 1))
            self.assertLess(abs(sd / ref - 1.0), 0.04)

    def test_mode_shapes_are_mass_orthonormal_with_fixed_sign(self) -> None:
        """Shapes satisfy phi^T M phi = 1, phi_i^T M phi_j = 0 and the sign rule."""
        chain = TwoDofChain(2.0, 1.0, 3.0, 1.5)
        modes = chain.modes()
        masses = (2.0, 1.0)
        for i, a in enumerate(modes.shapes):
            for j, b in enumerate(modes.shapes):
                dot = sum(m * x * y for m, x, y in zip(masses, a, b, strict=True))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, delta=1e-12)
            self.assertGreater(max(a, key=abs), 0.0)
        # K phi = lambda M phi
        k = ((4.5, -1.5), (-1.5, 1.5))
        for lam, phi in zip(modes.eigenvalues, modes.shapes, strict=True):
            for row in range(2):
                lhs = k[row][0] * phi[0] + k[row][1] * phi[1]
                self.assertAlmostEqual(lhs, lam * masses[row] * phi[row], delta=1e-12)

    def test_invalid_parameters(self) -> None:
        """Non-positive masses or stiffnesses are refused."""
        with self.assertRaises(ValueError):
            TwoDofChain(0.0)


class ThermalLagTests(StoredValueMixin):
    """Heater step and first-order sensor (FX-16-LAB25-BASELINES)."""

    args = (50.0, 5.0, 500.0, 10.0)

    def test_fx_16_lab25_node_sensor_and_lag(self) -> None:
        """FX-16-LAB25-BASELINES: node rise, sensor rise and lag at four times."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        times = fixture("FX-16-LAB25-BASELINES")["inputs"]["thermal"]["t_eval_s"]
        for i, t in enumerate(times):
            r = heater_step_response(t, *self.args)
            self.assertStored(r.node_rise, out["T_node_K"][i])
            self.assertStored(r.sensor_rise, out["T_sensor_K"][i])
            self.assertStored(r.lag, out["sensor_lag_K"][i])
            self.assertLess(
                abs(r.node_rise - 10.0 * (1 - math.exp(-t / 100.0))) / r.node_rise,
                1e-12,
            )

    def test_fx_16_lab25_lag_peak(self) -> None:
        """FX-16-LAB25-BASELINES: peak lag 0.7743 K at 25.58 s."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        t_peak, peak = lag_peak(*self.args)
        self.assertStored(t_peak, out["lag_peak_time_s"])
        self.assertStored(peak, out["lag_peak_K"])
        # the lag equals tau_s dT_s/dt, which is maximal there
        h = 1e-3
        lag = [heater_step_response(t_peak + d, *self.args).lag for d in (-h, 0.0, h)]
        self.assertGreater(lag[1], lag[0])
        self.assertGreater(lag[1], lag[2])
        rate_n = (
            heater_step_response(t_peak + h, *self.args).node_rise
            - heater_step_response(t_peak - h, *self.args).node_rise
        ) / (2 * h)
        rate_s = (
            heater_step_response(t_peak + h, *self.args).sensor_rise
            - heater_step_response(t_peak - h, *self.args).sensor_rise
        ) / (2 * h)
        self.assertLess(abs(rate_n - rate_s), 1e-6)

    def test_fx_16_lab25_energy_balance(self) -> None:
        """FX-16-LAB25-BASELINES: stored plus dissipated energy is Q t."""
        want = fixture("FX-16-LAB25-BASELINES")["outputs"]["energy_balance_J"]
        stored, lost = node_energy_balance(300.0, 50.0, 5.0, 500.0)
        self.assertLess(abs(stored + lost - 50.0 * 300.0) / 15000.0, 1e-12)
        self.assertStored(stored + lost, want[0])
        self.assertStored(stored + lost, want[1])

    def test_fx_16_lab25_ode_convergence_to_closed_form(self) -> None:
        """FX-16-LAB25-BASELINES: a fixed-step RK4 converges to the closed form.

        The stored errors belong to an adaptive DOP853 run; this independent
        integrator checks that the closed form is the limit of the ODE.
        """

        def rhs(y: tuple[float, float]) -> tuple[float, float]:
            node, sensor = y
            return ((50.0 - 5.0 * node) / 500.0, (node - sensor) / 10.0)

        def solve(steps: int) -> float:
            h = 300.0 / steps
            y = (0.0, 0.0)
            for _ in range(steps):
                k1 = rhs(y)
                k2 = rhs((y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]))
                k3 = rhs((y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]))
                k4 = rhs((y[0] + h * k3[0], y[1] + h * k3[1]))
                y = (
                    y[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                    y[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                )
            return y[1]

        exact = heater_step_response(300.0, *self.args).sensor_rise
        errors = [abs(solve(n) - exact) for n in (30, 60, 120, 240)]
        for a, b in zip(errors, errors[1:], strict=False):
            self.assertLess(b, a / 8.0)  # fourth order: about 16 per halving
        self.assertLess(errors[-1], 1e-8)

    def test_equal_time_constants_use_the_limit(self) -> None:
        """tau_n = tau_s gives the continuous limit of the general formula."""
        near = heater_step_response(40.0, 50.0, 5.0, 500.0, 100.0 * (1 + 1e-6))
        eq = heater_step_response(40.0, 50.0, 5.0, 500.0, 100.0)
        self.assertAlmostEqual(near.sensor_rise, eq.sensor_rise, delta=1e-5)

    def test_invalid_inputs(self) -> None:
        """Negative time and non-positive coefficients are refused."""
        with self.assertRaises(ValueError):
            heater_step_response(-1.0, *self.args)
        with self.assertRaises(ValueError):
            lag_peak(50.0, 0.0, 500.0, 10.0)


class PixelMeanTests(StoredValueMixin):
    """Area mean with common, structured and independent errors."""

    def test_fx_16_lab25_pixel_mean(self) -> None:
        """FX-16-LAB25-BASELINES: u = 0.1795, 0.11832 if independent."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        res = pixel_mean_uncertainty(10, 0.1, 0.2, 2.0, 0.3)
        self.assertStored(res.u_mean, out["u_area_mean"])
        self.assertStored(res.u_mean_if_independent, out["u_area_mean_if_independent"])
        self.assertLess(
            abs(res.u_mean_if_independent - math.sqrt(0.14 / 10)) / res.u_mean, 1e-12
        )
        total = math.fsum(res.variance_parts)
        self.assertLess(abs(math.sqrt(total) - res.u_mean) / res.u_mean, 1e-12)

    def test_fx_16_lab25_pixel_mean_monte_carlo(self) -> None:
        """FX-16-LAB25-BASELINES: simulation within 4 standard errors."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        n, rho = 10, math.exp(-0.5)
        rng = random.Random(25)
        m = 40000
        means = []
        for _ in range(m):
            # AR(1) with unit variance has correlation exp(-|i-j|/2)
            e = [rng.gauss(0, 1)]
            for _ in range(n - 1):
                e.append(rho * e[-1] + math.sqrt(1 - rho * rho) * rng.gauss(0, 1))
            common = rng.gauss(0, 0.1)
            means.append(common + sum(0.2 * v + rng.gauss(0, 0.3) for v in e) / n)
        sd = math.sqrt(sum(v * v for v in means) / m)
        se = out["u_area_mean"] / math.sqrt(2 * m)
        self.assertLess(abs(sd - out["u_area_mean"]), 4 * se)

    def test_covariance_structure(self) -> None:
        """The matrix is symmetric with the stated entries."""
        cov = pixel_covariance(3, 0.1, 0.2, 2.0, 0.3)
        self.assertAlmostEqual(cov[0][0], 0.01 + 0.04 + 0.09, delta=1e-15)
        self.assertAlmostEqual(cov[0][2], 0.01 + 0.04 * math.exp(-1.0), delta=1e-15)
        self.assertEqual(cov[0][1], cov[1][0])
        with self.assertRaises(ValueError):
            pixel_covariance(0, 0.1, 0.2, 2.0, 0.3)
        with self.assertRaises(ValueError):
            pixel_covariance(3, 0.1, 0.2, 0.0, 0.3)


class WeibullStrengthTests(StoredValueMixin):
    """NIST TN 1900 E14 alumina strength."""

    data = fixture("FX-16-TN1900-E14")["inputs"]["rupture_stress_MPa"]
    out = fixture("FX-16-TN1900-E14")["outputs"]

    def test_fx_16_tn1900_e14_fit_and_uncertainties(self) -> None:
        """FX-16-TN1900-E14: shape, scale, u, correlation."""
        s = weibull_strength_summary(self.data)
        self.assertStored(s.shape, self.out["shape"])
        self.assertStored(s.scale, self.out["scale_MPa"])
        self.assertStored(s.u_shape, self.out["u_shape"])
        self.assertStored(s.u_scale, self.out["u_scale"])
        self.assertStored(s.correlation, self.out["corr"])

    def test_fx_16_tn1900_e14_intervals_for_characteristic_strength(self) -> None:
        """FX-16-TN1900-E14: profile and Wald intervals for the scale."""
        s = weibull_strength_summary(self.data)
        for got, want in zip(
            s.profile_scale, self.out["profile_95_scale"], strict=True
        ):
            self.assertStored(got, want)
        for got, want in zip(s.wald_scale, self.out["wald_95_scale"], strict=True):
            self.assertStored(got, want)
        self.assertIn("profile", s.interval_method)

    def test_fx_16_tn1900_e14_mean_strength_is_another_measurand(self) -> None:
        """FX-16-TN1900-E14: mean strength 364.94 MPa, u 7.7 MPa, 18 MPa below."""
        s = weibull_strength_summary(self.data)
        self.assertStored(s.mean_strength, self.out["mean_strength"])
        self.assertStored(s.u_mean, self.out["u_mean_delta"])
        self.assertAlmostEqual(s.scale - s.mean_strength, 18.5, delta=0.1)
        gam = math.gamma(1.0 + 1.0 / s.shape)
        self.assertLess(abs(s.mean_strength - s.scale * gam) / s.mean_strength, 1e-12)

    def test_fx_16_tn1900_e14_bootstrap_within_stated_tolerance(self) -> None:
        """FX-16-TN1900-E14: parametric bootstrap within 1.5 MPa of the stored."""
        s = weibull_strength_summary(self.data, bootstrap=4000, seed=1900)
        assert s.bootstrap_interval is not None and s.bootstrap_mean is not None
        self.assertLess(abs(s.bootstrap_mean - self.out["bootstrap_mean"]), 1.5)
        for got, want in zip(
            s.bootstrap_interval, self.out["bootstrap_95"], strict=True
        ):
            self.assertLess(abs(got - want), 1.5)
        self.assertEqual(s.replicates, 4000)
        again = weibull_strength_summary(self.data, bootstrap=200, seed=1900)
        same = weibull_strength_summary(self.data, bootstrap=200, seed=1900)
        self.assertEqual(again.bootstrap_interval, same.bootstrap_interval)

    def test_profile_interval_equals_likelihood_ratio_boundary(self) -> None:
        """Both profile endpoints sit where twice the log-likelihood drop is 3.8415."""
        from uncertis.measurement.data import laboratories as lab

        s = weibull_strength_summary(self.data)
        peak = lab._weibull_loglik(self.data, s.shape, s.scale)
        for end in s.profile_scale:
            k = lab._profile_shape(self.data, end, s.shape)
            drop = 2.0 * (peak - lab._weibull_loglik(self.data, k, end))
            self.assertAlmostEqual(drop, 3.841458820694124, delta=1e-6)

    def test_invalid_data(self) -> None:
        """Too few or non-positive stresses are refused."""
        with self.assertRaises(ValueError):
            weibull_strength_summary([1.0, 2.0])
        with self.assertRaises(ValueError):
            weibull_strength_summary([1.0, -2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
