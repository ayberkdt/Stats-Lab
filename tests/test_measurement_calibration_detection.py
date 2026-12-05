"""Tests for polynomial calibration, detection limits, Fieller sets and global risks.

Every number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``), whose ID is in
the test name. Stored values are compared within half a unit of their last
stored digit, printed values within half a unit of their last printed digit,
and certified NIST StRD values by the log relative error (LRE) the StRD
guidance uses.
"""

from __future__ import annotations

import math
import random
import unittest
from pathlib import Path
from statistics import NormalDist

from uncertis.engineering.risk import conformance_probability, global_conformity_risks
from uncertis.measurement import (
    fieller_set,
    normal_detection_limits,
    poisson_critical_count,
    polynomial_calibration,
)
from uncertis.workflow import round_to_uncertainty

STRD = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "external"
    / "strd"
)
Z975 = NormalDist().inv_cdf(0.975)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    mantissa = text.lower().split("e")[0]
    exponent = int(text.lower().split("e")[1]) if "e" in text.lower() else 0
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (exponent - decimals)


def log_relative_error(actual: float, certified: float) -> float:
    """Return ``-log10(|actual - certified| / |certified|)``, capped at 15.

    Args:
        actual: Computed value.
        certified: Certified value.

    Returns:
        The number of correct significant digits.

    References:
        [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

    """
    if actual == certified:
        return 15.0
    return min(15.0, -math.log10(abs(actual - certified) / abs(certified)))


def read_strd(name: str) -> tuple[list[float], list[float]]:
    """Read the ``(x, y)`` data block of a StRD linear least-squares file.

    Args:
        name: File name in the roadmap's ``data/external/strd`` folder.

    Returns:
        ``(x, y)``.

    References:
        [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

    """
    lines = (STRD / name).read_text(encoding="ascii").splitlines()
    start = max(i for i, line in enumerate(lines) if line.strip().startswith("Data:"))
    rows = [
        list(map(float, line.split())) for line in lines[start + 1 :] if line.strip()
    ]
    return [r[1] for r in rows], [r[0] for r in rows]


class StoredMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` matches ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )


T_GUM = [
    21.521,
    22.012,
    22.512,
    23.003,
    23.507,
    23.999,
    24.513,
    25.002,
    25.503,
    26.01,
    26.511,
]
B_GUM = [
    -0.171,
    -0.169,
    -0.166,
    -0.159,
    -0.164,
    -0.165,
    -0.156,
    -0.157,
    -0.159,
    -0.161,
    -0.16,
]


class PolynomialCalibrationTests(StoredMixin):
    """Least-squares calibration functions."""

    def test_fx_05_gum_h3_coefficients_and_correlation(self) -> None:
        """FX-05-GUM-H3: y1, y2, their uncertainties, r and s with t0 = 20 degC."""
        fit = polynomial_calibration(T_GUM, B_GUM, 1, center=20.0)
        self.assertStored(fit.coefficients[0], "-0.171204")
        self.assertStored(fit.standard_errors[0], "0.002878")
        self.assertStored(fit.coefficients[1], "0.0021827")
        self.assertStored(fit.standard_errors[1], "0.0006679")
        self.assertStored(fit.correlation(0, 1), "-0.9304")
        self.assertStored(fit.residual_sd, "0.003498")
        self.assertEqual(fit.dof, 9)
        predicted = [
            "-0.16788", "-0.16681", "-0.16572", "-0.16465", "-0.16355", "-0.16248",
            "-0.16135", "-0.16029", "-0.15919", "-0.15809", "-0.15699",
        ]  # fmt: skip
        for t, text in zip(T_GUM, predicted, strict=True):
            self.assertStored(fit.predict(t).value, text)

    def test_fx_05_gum_h3_prediction_outside_the_range_is_flagged(self) -> None:
        """FX-05-GUM-H3: b(30 degC) = -0.149377 with u = 0.004139, flagged."""
        fit = polynomial_calibration(T_GUM, B_GUM, 1, center=20.0)
        p = fit.predict(30.0)
        self.assertStored(p.value, "-0.149377")
        self.assertStored(p.standard_uncertainty, "0.004139")
        self.assertTrue(p.extrapolated)
        self.assertFalse(fit.predict(24.0).extrapolated)
        # Printed (JCGM 100 H.3.4): -0.1494 with u = 0.0041.
        self.assertStored(p.value, "-0.1494")
        self.assertStored(p.standard_uncertainty, "0.0041")

    def test_fx_05_gum_h3_centring_at_the_mean_removes_the_correlation(self) -> None:
        """FX-05-GUM-H3: with t_min = 24.0085 degC the coefficients are uncorrelated."""
        t_bar = sum(T_GUM) / len(T_GUM)
        self.assertStored(t_bar, "24.0085")
        fit = polynomial_calibration(T_GUM, B_GUM, 1, center=t_bar)
        self.assertLess(abs(fit.correlation(0, 1)), 1e-12)
        other = polynomial_calibration(T_GUM, B_GUM, 1, center=20.0)
        self.assertTrue(
            math.isclose(
                fit.predict(30.0).standard_uncertainty,
                other.predict(30.0).standard_uncertainty,
                rel_tol=1e-9,
            )
        )

    def test_fx_05_strd_norris_certified_values(self) -> None:
        """FX-05-STRD-NORRIS: estimates, SDs and residual SD to at least 9 digits."""
        x, y = read_strd("Norris.dat")
        self.assertEqual(len(x), 36)
        fit = polynomial_calibration(x, y, 1)
        certified = [-0.262323073774029, 1.00211681802045]
        sds = [0.232818234301152, 0.000429796848199937]
        for k in range(2):
            self.assertGreaterEqual(
                log_relative_error(fit.coefficients[k], certified[k]), 9.0
            )
            self.assertGreaterEqual(
                log_relative_error(fit.standard_errors[k], sds[k]), 9.0
            )
        self.assertGreaterEqual(
            log_relative_error(fit.residual_sd, 0.884796396144373), 9.0
        )

    def test_fx_05_strd_pontius_certified_values(self) -> None:
        """FX-05-STRD-PONTIUS: quadratic estimates and SDs to at least 9 digits."""
        x, y = read_strd("Pontius.dat")
        self.assertEqual(len(x), 40)
        fit = polynomial_calibration(x, y, 2)
        certified = [0.000673565789473684, 7.32059160401003e-07, -3.16081871345029e-15]
        sds = [0.000107938612033077, 1.57817399981659e-10, 4.86652849992036e-17]
        for k in range(3):
            self.assertGreaterEqual(
                log_relative_error(fit.coefficients[k], certified[k]), 9.0
            )
            self.assertGreaterEqual(
                log_relative_error(fit.standard_errors[k], sds[k]), 9.0
            )
        self.assertGreaterEqual(
            log_relative_error(fit.residual_sd, 0.000205177424076185), 9.0
        )

    def test_stated_uncertainty_convention_is_named(self) -> None:
        """Weights 1/u^2 with known u: covariance is (A^T W A)^-1, unscaled."""
        u = [0.0035] * len(T_GUM)
        known = polynomial_calibration(
            T_GUM, B_GUM, 1, center=20.0, uncertainties=u, residual_scale=False
        )
        self.assertEqual(known.standard_error_convention, "stated-uncertainty")
        n = len(T_GUM)
        d = [t - 20.0 for t in T_GUM]
        sxx = math.fsum((v - sum(d) / n) ** 2 for v in d)
        self.assertTrue(
            math.isclose(
                known.standard_errors[1], 0.0035 / math.sqrt(sxx), rel_tol=1e-10
            )
        )
        with self.assertRaises(ValueError):
            polynomial_calibration([1.0, 2.0], [1.0, 2.0], 1)


class DetectionTests(StoredMixin):
    """Critical values and minimum detectable values."""

    def test_fx_05_lod_normal(self) -> None:
        """FX-05-LOD-NORMAL: y_C, x_D and the net critical value."""
        r = normal_detection_limits(1.0, 2.0, alpha=0.05, beta=0.05)
        self.assertStored(r.critical_signal, "1.644853627")
        self.assertStored(r.minimum_detectable_value, "1.644853627")
        self.assertStored(r.critical_value, "0.8224268135")
        z = NormalDist().inv_cdf(0.95)
        self.assertTrue(math.isclose(r.detectable_signal, 2.0 * z, rel_tol=1e-12))

    def test_fx_05_lod_poisson(self) -> None:
        """FX-05-LOD-POISSON: exact critical counts and the normal rule's error."""
        r = poisson_critical_count(10.0, 0.05)
        self.assertEqual(r.critical_count, 15)
        self.assertStored(r.false_positive, "0.0487404033")
        self.assertStored(r.normal_threshold, "15.20148388")
        self.assertStored(r.normal_rule_false_positive, "0.0487404033")
        r4 = poisson_critical_count(4.0, 0.05)
        self.assertEqual(r4.critical_count, 8)
        self.assertStored(r4.false_positive, "0.02136343449")
        self.assertStored(r4.normal_threshold, "7.289707254")
        self.assertStored(r4.normal_rule_false_positive, "0.05113361579")
        self.assertGreater(r4.normal_rule_false_positive, 0.05)
        tail = 1.0 - math.fsum(
            math.exp(-10.0) * 10.0**k / math.factorial(k) for k in range(16)
        )
        self.assertTrue(math.isclose(r.false_positive, tail, rel_tol=1e-9))


class FiellerTests(StoredMixin):
    """Confidence sets for a ratio."""

    def test_fx_05_fieller_four_shapes(self) -> None:
        """FX-05-FIELLER: bounded, two rays, whole line and a single ray."""
        b = fieller_set(6.0, 2.0, 0.0089, 0.01, 0.004, Z975)
        self.assertEqual(b.shape, "bounded")
        self.assertStored(b.bounds[0], "2.754537553")
        self.assertStored(b.bounds[1], "3.295885659")
        r = fieller_set(6.0, 0.15, 0.25, 0.01, 0.0, Z975)
        self.assertEqual(r.shape, "two_rays")
        self.assertStored(r.bounds[0], "-130.0355354")
        self.assertStored(r.bounds[1], "16.93176068")
        w = fieller_set(0.1, 0.05, 0.25, 0.01, 0.0, Z975)
        self.assertEqual(w.shape, "whole_line")
        s = fieller_set(6.0, 2.0, 0.25, (2.0 / Z975) ** 2, 0.0, Z975)
        self.assertEqual(s.shape, "single_ray")
        self.assertStored(s.bounds[0], "1.459984804")
        self.assertTrue(s.contains(1e9))
        self.assertFalse(s.contains(0.0))

    def test_fx_05_fieller_set_always_contains_the_estimate(self) -> None:
        """FX-05-FIELLER: the estimate satisfies the inequality, so never empty."""
        rng = random.Random(7)
        for _ in range(2000):
            v11, v22 = rng.uniform(0.01, 4.0), rng.uniform(0.01, 4.0)
            rho = rng.uniform(-0.99, 0.99)
            res = fieller_set(
                rng.uniform(-5, 5),
                rng.choice([-1, 1]) * rng.uniform(0.05, 5),
                v11,
                v22,
                rho * math.sqrt(v11 * v22),
                Z975,
            )
            self.assertTrue(res.contains(res.estimate))

    def test_fx_05_fieller_bounded_case_matches_the_inverse_fixture(self) -> None:
        """FX-05-FIELLER: case 1 is the ratio of FX-05-INVERSE (x = (z - b)/a = 3)."""
        b = fieller_set(7.0 - 1.0, 2.0, 0.05**2 + 0.0064, 0.01, 0.004, Z975)
        self.assertEqual(b.estimate, 3.0)


class GlobalRiskTests(StoredMixin):
    """Global consumer's and producer's risks."""

    def test_fx_14_global_risk_with_and_without_guard_band(self) -> None:
        """FX-14-GLOBAL-RISK: joint risks, guard band w = 2u, conditional risk."""
        r = global_conformity_risks(10.0, 1.0, 0.25, lower=8.0, upper=12.0)
        self.assertStored(r.consumer_risk, "0.008006084834")
        self.assertStored(r.producer_risk, "0.01485088421")
        self.assertStored(r.conditional_consumer_risk, "0.008448312275")
        g = global_conformity_risks(
            10.0, 1.0, 0.25, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        self.assertStored(g.consumer_risk, "0.0001946147747")
        self.assertStored(g.producer_risk, "0.1003044463")
        self.assertLess(g.consumer_risk, r.consumer_risk)
        self.assertGreater(g.producer_risk, r.producer_risk)

    def test_fx_14_jcgm106_resistor_global_risks(self) -> None:
        """FX-14-JCGM106: resistors p_c 0.90442, R_C 0.0098783, R_P 0.069027."""
        r = global_conformity_risks(
            1500.0,
            0.12,
            0.04,
            lower=1499.8,
            upper=1500.2,
            accept_lower=1499.82,
            accept_upper=1500.18,
        )
        self.assertStored(r.probability_conforming, "0.90442")
        self.assertStored(r.consumer_risk, "0.0098783")
        self.assertStored(r.producer_risk, "0.069027")
        self.assertStored(r.probability_accept, "0.84527")

    def test_fx_14_jcgm106_specific_conformance_probabilities(self) -> None:
        """FX-14-JCGM106: Zener, container and oil examples."""
        self.assertStored(conformance_probability(-5.47, 0.05, upper=-5.4), "0.91924")
        self.assertStored(conformance_probability(509.7, 8.6, lower=490.0), "0.98901")
        self.assertStored(
            conformance_probability(13.6, 1.8, lower=12.5, upper=16.3), "0.66263"
        )
        # Printed in JCGM 106: 0.92, 0.99 and 0.66.
        self.assertStored(
            conformance_probability(13.6, 1.8, lower=12.5, upper=16.3), "0.66"
        )


class RoundingTests(unittest.TestCase):
    """Display rounding of a value and its uncertainty."""

    def test_fx_03_round_two_digits_nearest_and_up(self) -> None:
        """FX-03-ROUND: 0.0349 -> 0.035 with 12.346; 0.0341 rounded up -> 0.035."""
        self.assertEqual(round_to_uncertainty(12.34567, 0.0349), ("12.346", "0.035"))
        value, shown = round_to_uncertainty(12.34567, 0.0341, mode="up")
        self.assertEqual((value, shown), ("12.346", "0.035"))
        self.assertGreaterEqual(float(shown), 0.0341)
        self.assertEqual(round_to_uncertainty(12.34567, 0.0341), ("12.346", "0.034"))

    def test_fx_03_gum_rounding_printed_examples(self) -> None:
        """FX-03-GUM-ROUNDING: 10.47 up to 11; 28.05 to 28; 10.05762 with 0.027."""
        self.assertEqual(round_to_uncertainty(0.0, 10.47, mode="up")[1], "11")
        self.assertEqual(round_to_uncertainty(0.0, 10.47)[1], "10")
        self.assertEqual(round_to_uncertainty(0.0, 28.05)[1], "28")
        self.assertEqual(round_to_uncertainty(10.05762, 0.027), ("10.058", "0.027"))

    def test_round_up_never_below_the_computed_value(self) -> None:
        """Rounding up keeps exact two-digit values and never lowers one."""
        self.assertEqual(round_to_uncertainty(5.0, 0.035, mode="up")[1], "0.035")
        self.assertEqual(round_to_uncertainty(5.0, 0.0991, mode="up")[1], "0.10")
        rng = random.Random(11)
        for _ in range(500):
            u = 10.0 ** rng.uniform(-4.0, 3.0)
            self.assertGreaterEqual(
                float(round_to_uncertainty(1.0, u, mode="up")[1]), u * (1 - 1e-12)
            )
        with self.assertRaises(ValueError):
            round_to_uncertainty(1.0, 0.1, mode="down")


if __name__ == "__main__":
    unittest.main()
