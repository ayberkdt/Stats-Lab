"""Tests for the scientific interpretation checks of measured data.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo results are independent checks within a few standard
errors on fixed seeds, never expected values.

References:
    [REF-FULLER-1987], [REF-COOK-STEFANSKI-1994], [REF-SCHUIRMANN-1987],
    [REF-POSSOLO-2015], [REF-NIST-STRD-LLS].

"""

from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from probstat.measurement import (
    attenuated_slope,
    difference_significance,
    equivalence_from_summary,
    gaussian_update,
    isotope_atomic_weight,
    isotope_atomic_weight_uncertainty,
    joint_coverage,
    least_squares_fit,
    log_relative_error,
    pointwise_constant,
    prior_from_reduction_range,
    reliability_ratio,
    sceptical_odds_ratio,
    simex_extrapolate,
    simex_sensitivity,
    simex_slope,
    simultaneous_constant,
)

LONGLEY = (
    Path(__file__).parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "external"
    / "strd"
    / "Longley.dat"
)
REL = 1e-12


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


class AttenuationTests(StoredValueMixin):
    """FX-13-ATTENUATION: regression dilution and SIMEX."""

    LAMBDAS = (0.0, 0.5, 1.0, 1.5, 2.0)

    def curve(self) -> list[float]:
        """Return the exact expected naive slopes on the SIMEX grid.

        Returns:
            ``attenuated_slope`` at each multiple of the fixture.

        References:
            [EQ-MEAS-INT-001]. No mathematical equation is evaluated.

        """
        return [attenuated_slope(2.0, 1.0, 0.25, lam) for lam in self.LAMBDAS]

    def test_fx_13_attenuation_reliability_and_naive_slope(self) -> None:
        """Reliability ratio 0.8 and naive slope 1.6 (FX-13-ATTENUATION)."""
        self.assertAlmostEqual(reliability_ratio(1.0, 0.25), 1.0 / 1.25, delta=REL)
        self.assertAlmostEqual(self.curve()[0], 2.0 * 1.0 / 1.25, delta=REL * 2)
        self.assertStored(reliability_ratio(1.0, 0.25), "0.8")
        self.assertStored(self.curve()[0], "1.6")

    def test_fx_13_attenuation_exact_extrapolant_is_beta(self) -> None:
        """The rational curve at lambda = -1 is the true slope 2.0."""
        self.assertAlmostEqual(attenuated_slope(2.0, 1.0, 0.25, -1.0), 2.0, delta=REL)

    def test_fx_13_attenuation_quadratic_simex(self) -> None:
        """The quadratic extrapolant is 1.941258741, not 2.0 (FX-13-ATTENUATION)."""
        value = simex_extrapolate(self.LAMBDAS, self.curve(), degree=2)
        self.assertStored(value, "1.941258741")
        self.assertGreater(2.0 - value, 0.05)

    def test_fx_13_attenuation_extrapolant_sensitivity(self) -> None:
        """Degree 1 to 4 extrapolants rise toward 2.0 and differ visibly."""
        values = simex_sensitivity(self.LAMBDAS, self.curve(), (1, 2, 3, 4))
        ordered = [values[d] for d in (1, 2, 3, 4)]
        self.assertEqual(ordered, sorted(ordered))
        self.assertGreater(ordered[-1] - ordered[0], 0.15)
        self.assertLess(ordered[-1], 2.0)

    def test_fx_13_attenuation_monte_carlo_simex(self) -> None:
        """A simulated SIMEX fit lands between naive and true slope.

        FX-13-ATTENUATION: the naive slope is near 1.6; the quadratic SIMEX
        value is near 1.94, so it is closer to 2.0 than the naive slope.
        """
        rng = random.Random(2026)
        n = 4000
        truth = [rng.gauss(0.0, 1.0) for _ in range(n)]
        observed = [t + rng.gauss(0.0, 0.5) for t in truth]
        y = [2.0 * t + rng.gauss(0.0, 1.0) for t in truth]
        fit = simex_slope(observed, y, 0.25, replications=60, seed=7)
        self.assertLess(abs(fit.naive_slope - 1.6), 0.1)
        self.assertLess(abs(fit.slope - 1.94), 0.15)
        self.assertLess(abs(fit.slope - 2.0), abs(fit.naive_slope - 2.0))
        self.assertEqual(sorted(fit.extrapolants), [1, 2, 3])

    def test_invalid_inputs_are_refused(self) -> None:
        """Negative error variance and too few points raise ValueError."""
        with self.assertRaises(ValueError):
            reliability_ratio(1.0, -0.1)
        with self.assertRaises(ValueError):
            simex_extrapolate((0.0, 1.0), (1.0, 0.5), degree=2)


class EquivalenceTests(StoredValueMixin):
    """FX-13-NOT-EQUIVALENT: a large p-value is not equivalence."""

    def test_fx_13_not_equivalent_p_value_and_interval(self) -> None:
        """Two-sided p 0.7388826804 and 90 % interval, margin exceeded."""
        result = equivalence_from_summary(0.1, 0.3, 0.5, alpha=0.05)
        expected_p = math.erfc((0.1 / 0.3) / math.sqrt(2.0))
        self.assertAlmostEqual(result.p_two_sided, expected_p, delta=REL)
        self.assertStored(result.p_two_sided, "0.7388826804")
        self.assertStored(result.interval[0], "-0.3934560881")
        self.assertStored(result.interval[1], "0.5934560881")
        self.assertTrue(result.not_different)
        self.assertFalse(result.equivalent)

    def test_fx_13_not_equivalent_tost_p_value(self) -> None:
        """The TOST p-value is the larger one-sided p, above alpha."""
        result = equivalence_from_summary(0.1, 0.3, 0.5)
        upper = 0.5 * math.erfc(((0.5 - 0.1) / 0.3) / math.sqrt(2.0))
        self.assertAlmostEqual(result.p_upper, upper, delta=REL)
        self.assertAlmostEqual(result.p_tost, max(result.p_lower, upper), delta=REL)
        self.assertGreater(result.p_tost, 0.05)

    def test_fx_13_not_equivalent_tighter_se_gives_equivalence(self) -> None:
        """With se 0.1 the same difference is equivalent, and p is smaller."""
        result = equivalence_from_summary(0.1, 0.1, 0.5)
        self.assertTrue(result.equivalent)
        self.assertLess(result.p_tost, 0.05)

    def test_fx_13_not_equivalent_interval_matches_decision(self) -> None:
        """TOST at alpha rejects exactly when the 1 - 2 alpha interval fits."""
        for se in (0.05, 0.1, 0.2, 0.3, 0.5):
            for d in (-0.4, 0.0, 0.3):
                r = equivalence_from_summary(d, se, 0.5)
                self.assertEqual(r.equivalent, r.p_tost < r.alpha)

    def test_asymmetric_margin_and_invalid_inputs(self) -> None:
        """An ordered pair of margins is accepted, a reversed one refused."""
        r = equivalence_from_summary(0.0, 0.1, (-0.3, 0.6))
        self.assertTrue(r.equivalent)
        with self.assertRaises(ValueError):
            equivalence_from_summary(0.0, 0.1, (0.3, -0.6))
        with self.assertRaises(ValueError):
            equivalence_from_summary(0.0, 0.0, 0.5)


class SimultaneousBandTests(StoredValueMixin):
    """FX-13-SIMULTANEOUS-BAND: pointwise versus max-statistic band."""

    DRAWS = 6000

    @staticmethod
    def covariance() -> list[list[float]]:
        """Return the fixture covariance ``exp(-(t - t')^2 / (2 0.1^2))``.

        Returns:
            50 x 50 covariance on ``linspace(0, 1, 50)``.

        References:
            [EQ-MEAS-INT-003]. No mathematical equation is evaluated.

        """
        t = [i / 49.0 for i in range(50)]
        return [[math.exp(-((a - b) ** 2) / (2 * 0.1**2)) for b in t] for a in t]

    def test_fx_13_simultaneous_band_pointwise_constant(self) -> None:
        """The pointwise constant is 1.959963985 (FX-13-SIMULTANEOUS-BAND)."""
        self.assertStored(pointwise_constant(0.95), "1.959963985")

    def test_fx_13_simultaneous_band_constants_and_coverage(self) -> None:
        """Pointwise 1.96 covers about 0.5724, the max constant about 2.894.

        The stored values come from 200000 draws; this check uses 6000
        calibration and 6000 validation draws and compares within four
        combined standard errors.
        """
        cov = self.covariance()
        band = simultaneous_constant(cov, 0.95, draws=self.DRAWS, seed=13)
        stored_se = 0.003
        combined = math.hypot(band.quantile_standard_error, stored_se)
        self.assertLess(abs(band.constant - 2.894), 4.0 * combined)
        self.assertGreater(band.constant, 2.7)

        pointwise = joint_coverage(cov, 1.959963985, draws=self.DRAWS, seed=14)
        self.assertLess(abs(pointwise.coverage - 0.5724), 4.0 * pointwise.mcse)
        self.assertLess(pointwise.coverage, 0.7)

        validated = joint_coverage(cov, band.constant, draws=self.DRAWS, seed=15)
        combined_mcse = math.sqrt(2.0) * validated.mcse
        self.assertLess(abs(validated.coverage - 0.95), 4.0 * combined_mcse)

        stored = joint_coverage(cov, 2.894, draws=self.DRAWS, seed=16)
        self.assertLess(abs(stored.coverage - 0.9485), 4.0 * stored.mcse + 0.0007)

    def test_independent_curves_follow_sidak(self) -> None:
        """For independent points the max constant solves 0.95 = (2 Phi - 1)^n.

        FX-13-SIMULTANEOUS-BAND (method): with an identity covariance the
        joint coverage of ``c`` is ``erf(c / sqrt(2))^n``.
        """
        n = 20
        identity = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        band = simultaneous_constant(identity, 0.95, draws=self.DRAWS, seed=3)
        exact = joint_coverage(identity, 2.5, draws=self.DRAWS, seed=4)
        self.assertLess(
            abs(exact.coverage - math.erf(2.5 / math.sqrt(2.0)) ** n),
            4.0 * exact.mcse,
        )
        lo, hi = 1.96, 4.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if math.erf(mid / math.sqrt(2.0)) ** n < 0.95:
                lo = mid
            else:
                hi = mid
        self.assertLess(abs(band.constant - lo), 4.0 * band.quantile_standard_error)

    def test_invalid_inputs_are_refused(self) -> None:
        """A non-square covariance and a tiny draw count raise ValueError."""
        with self.assertRaises(ValueError):
            simultaneous_constant([[1.0, 0.0]], 0.95)
        with self.assertRaises(ValueError):
            simultaneous_constant([[1.0]], 0.95, draws=10)


class ScepticalPriorTests(StoredValueMixin):
    """FX-13-TN1900-E19: a prior that outweighs the data."""

    def test_fx_13_tn1900_e19_wald_result(self) -> None:
        """OR 0.471, log OR -0.7529, u 0.3675, z -2.049, p 0.0203."""
        r = sceptical_odds_ratio((13, 150), (23, 125), (0.0, 0.4))
        self.assertAlmostEqual(r.odds_ratio, (13 / 150) / (23 / 125), delta=REL)
        self.assertAlmostEqual(
            r.standard_error, math.sqrt(1 / 13 + 1 / 150 + 1 / 23 + 1 / 125), delta=REL
        )
        self.assertStored(r.odds_ratio, "0.471")
        self.assertStored(r.log_odds_ratio, "-0.7529")
        self.assertStored(r.standard_error, "0.3675")
        self.assertStored(r.z, "-2.049")
        self.assertStored(r.p_one_sided, "0.0203")

    def test_fx_13_tn1900_e19_prior_and_posterior(self) -> None:
        """Prior -0.2554 sd 0.1303, posterior -0.311 sd 0.1228, 27 % reduction."""
        r = sceptical_odds_ratio((13, 150), (23, 125), (0.0, 0.4))
        self.assertAlmostEqual(r.update.prior_mean, math.log(0.6) / 2.0, delta=REL)
        self.assertAlmostEqual(
            r.update.prior_sd, -math.log(0.6) / (2.0 * 1.959963984540054), delta=REL
        )
        self.assertStored(r.update.prior_mean, "-0.2554")
        self.assertStored(r.update.prior_sd, "0.1303")
        self.assertStored(r.update.posterior_mean, "-0.311")
        self.assertStored(r.update.posterior_sd, "0.1228")
        self.assertStored(r.posterior_reduction, "0.267")
        self.assertStored(r.credible_reduction[0], "0.0678")
        self.assertStored(r.credible_reduction[1], "0.424")

    def test_fx_13_tn1900_e19_wald_reduction_and_prior_weight(self) -> None:
        """Wald reduction 3 % to 77 %; the prior weighs about eight data sets."""
        r = sceptical_odds_ratio((13, 150), (23, 125), (0.0, 0.4))
        self.assertStored(r.wald_reduction[0], "0.032")
        self.assertStored(r.wald_reduction[1], "0.771")
        self.assertAlmostEqual(
            r.update.prior_weight_ratio,
            (r.standard_error / r.update.prior_sd) ** 2,
            delta=REL * 10,
        )
        self.assertGreater(r.update.prior_weight_ratio, 7.9)
        self.assertLess(r.update.prior_weight_ratio, 8.0)

    def test_gaussian_update_is_precision_weighted(self) -> None:
        """Equal weights give the midpoint and sd divided by sqrt(2)."""
        u = gaussian_update(0.0, 1.0, 2.0, 1.0)
        self.assertAlmostEqual(u.posterior_mean, 1.0, delta=REL)
        self.assertAlmostEqual(u.posterior_sd, 1.0 / math.sqrt(2.0), delta=REL)
        self.assertAlmostEqual(u.prior_weight_ratio, 1.0, delta=REL)

    def test_invalid_inputs_are_refused(self) -> None:
        """A zero count and a reversed reduction range raise ValueError."""
        with self.assertRaises(ValueError):
            sceptical_odds_ratio((0, 10), (5, 5), (0.0, 0.4))
        with self.assertRaises(ValueError):
            prior_from_reduction_range(0.4, 0.0)


class HydrogenDifferenceTests(StoredValueMixin):
    """FX-13-TN1900-E33: a difference of two measured values."""

    M1H = 1.0078250322
    M2H = 2.0141017781
    X1H = 0.99984426

    def weight(self, delta: float) -> float:
        """Return the atomic weight for a delta value.

        Args:
            delta: Delta value as a fraction.

        Returns:
            Atomic weight of hydrogen.

        References:
            [EQ-MEAS-INT-005]. No mathematical equation is evaluated.

        """
        return isotope_atomic_weight(delta, self.X1H, self.M1H, self.M2H)

    def uncertainty(self, delta: float) -> float:
        """Return the first-order uncertainty of the weight.

        Args:
            delta: Delta value as a fraction.

        Returns:
            Standard uncertainty of the atomic weight.

        References:
            [EQ-MEAS-INT-005]. No mathematical equation is evaluated.

        """
        return isotope_atomic_weight_uncertainty(
            delta, 0.0017, self.X1H, 2.5e-8, self.M1H, self.M2H
        )

    def test_fx_13_tn1900_e33_atomic_weights(self) -> None:
        """Orange juice 1.0079843, tap water 1.0079791 (FX-13-TN1900-E33)."""
        self.assertStored(self.weight(0.0162), "1.0079843")
        self.assertStored(self.weight(-0.0168), "1.0079791")
        self.assertStored(self.weight(0.0), "1.0079817")

    def test_fx_13_tn1900_e33_uncertainty_matches_monte_carlo(self) -> None:
        """First-order u within 5e-4 relative of the stored Monte Carlo u."""
        for delta, stored in ((0.0162, 2.6756054e-07), (-0.0168, 2.6749194e-07)):
            self.assertLess(abs(self.uncertainty(delta) / stored - 1.0), 5e-4)

    def test_fx_13_tn1900_e33_difference_and_direction(self) -> None:
        """Difference 5.17e-06 and z 13.7, with the sign of the effect."""
        diff = difference_significance(
            self.weight(0.0162),
            self.uncertainty(0.0162),
            self.weight(-0.0168),
            self.uncertainty(-0.0168),
        )
        self.assertStored(diff.difference, "0.00000517")
        self.assertStored(diff.z, "13.7")
        self.assertGreater(diff.difference, 0.0)
        self.assertGreater(self.weight(0.0162), self.weight(0.0))
        self.assertLess(self.weight(-0.0168), self.weight(0.0))
        self.assertAlmostEqual(
            diff.standard_uncertainty,
            math.hypot(self.uncertainty(0.0162), self.uncertainty(-0.0168)),
            delta=REL * 1e-6,
        )

    def test_fx_13_tn1900_e33_printed_z_from_printed_estimates(self) -> None:
        """The printed z = 5.7 follows from the printed estimates and u = 3e-7."""
        diff = difference_significance(1.0079837, 3e-7, 1.0079813, 3e-7)
        self.assertStored(diff.z, "5.7")
        self.assertAlmostEqual(diff.z, 2.4e-6 / (math.sqrt(2.0) * 3e-7), delta=1e-6)

    def test_shared_error_shrinks_the_difference_uncertainty(self) -> None:
        """A positive correlation reduces u(x1 - x2); r = 0 is quadrature."""
        independent = difference_significance(1.0, 0.1, 0.0, 0.1)
        shared = difference_significance(1.0, 0.1, 0.0, 0.1, correlation=0.5)
        self.assertAlmostEqual(independent.standard_uncertainty, 0.1 * math.sqrt(2.0))
        self.assertAlmostEqual(shared.standard_uncertainty, 0.1)
        with self.assertRaises(ValueError):
            difference_significance(1.0, 0.1, 0.0, 0.1, correlation=1.0)


class LongleyTests(unittest.TestCase):
    """FX-13-STRD-LONGLEY: certified regression by stable solvers."""

    CERTIFIED = (
        -3482258.63459582,
        15.0618722713733,
        -0.035819179292591,
        -2.02022980381683,
        -1.03322686717359,
        -0.0511041056535807,
        1829.15146461355,
    )
    CERTIFIED_SD = (
        890420.383607373,
        84.9149257747669,
        0.0334910077722432,
        0.488399681651699,
        0.214274163161675,
        0.22607320006937,
        455.478499142212,
    )
    RESIDUAL_SD = 304.854073561965
    R_SQUARED = 0.995479004577296

    @staticmethod
    def data() -> tuple[list[list[float]], list[float]]:
        """Read the StRD data block (lines 61 to 76) of ``Longley.dat``.

        Returns:
            Design matrix with an intercept column and the response.

        References:
            [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

        """
        lines = LONGLEY.read_text(encoding="ascii").splitlines()
        rows = [[float(v) for v in line.split()] for line in lines[60:76]]
        return [[1.0, *r[1:]] for r in rows], [r[0] for r in rows]

    def lre(self, method: str, *, scaled: bool) -> tuple[float, float, float, float]:
        """Return the minimum LRE of each certified quantity for one route.

        Args:
            method: ``"qr"``, ``"svd"`` or ``"normal"``.
            scaled: Whether columns are scaled to unit norm.

        Returns:
            Minimum LRE of the coefficients, their standard errors, and the
            LRE of the residual standard deviation and of ``R^2``.

        References:
            [EQ-MEAS-INT-006]. No mathematical equation is evaluated.

        """
        x, y = self.data()
        fit = least_squares_fit(
            x,
            y,
            method=method,  # type: ignore[arg-type]
            scale_columns=scaled,
        )
        return (
            min(
                log_relative_error(a, b)
                for a, b in zip(fit.coefficients, self.CERTIFIED, strict=True)
            ),
            min(
                log_relative_error(a, b)
                for a, b in zip(fit.standard_errors, self.CERTIFIED_SD, strict=True)
            ),
            log_relative_error(fit.residual_sd, self.RESIDUAL_SD),
            log_relative_error(fit.r_squared, self.R_SQUARED),
        )

    def test_fx_13_strd_longley_data_shape(self) -> None:
        """16 observations and 7 parameters (FX-13-STRD-LONGLEY)."""
        x, y = self.data()
        self.assertEqual((len(x), len(x[0]), len(y)), (16, 7, 16))
        self.assertEqual(y[0], 60323.0)

    def test_fx_13_strd_longley_qr_scaled_lre(self) -> None:
        """Scaled QR reaches at least 10.8 correct digits (stored minimum)."""
        beta, sd, resid, r2 = self.lre("qr", scaled=True)
        self.assertGreaterEqual(beta, 10.8)
        self.assertGreaterEqual(sd, 10.8)
        self.assertGreaterEqual(resid, 10.8)
        self.assertGreaterEqual(r2, 10.8)

    def test_fx_13_strd_longley_svd_scaled_lre(self) -> None:
        """Scaled SVD reaches at least 10.9 correct digits (stored minimum)."""
        beta, sd, resid, r2 = self.lre("svd", scaled=True)
        self.assertGreaterEqual(beta, 10.9)
        self.assertGreaterEqual(sd, 10.9)
        self.assertGreaterEqual(resid, 10.9)
        self.assertGreaterEqual(r2, 10.9)

    def test_fx_13_strd_longley_normal_equations_lose_digits(self) -> None:
        """Normal equations lose about four digits against scaled QR.

        FX-13-STRD-LONGLEY: a normal-equations solve must not be used; the
        achieved LRE is several digits below the QR route on the same data.
        """
        qr = self.lre("qr", scaled=True)[0]
        normal = self.lre("normal", scaled=True)[0]
        unscaled = self.lre("normal", scaled=False)[0]
        self.assertLess(normal, qr - 3.0)
        self.assertLess(unscaled, qr - 3.0)
        self.assertGreater(normal, 5.0)

    def test_log_relative_error_definition(self) -> None:
        """LRE is -log10 of the relative error, capped at 15 for equality."""
        self.assertAlmostEqual(log_relative_error(1.001, 1.0), 3.0, delta=1e-9)
        self.assertEqual(log_relative_error(2.0, 2.0), 15.0)
        with self.assertRaises(ValueError):
            log_relative_error(1.0, 0.0)

    def test_rank_deficient_design_is_refused(self) -> None:
        """A repeated column raises instead of returning a fit."""
        x = [[1.0, float(i), float(i)] for i in range(6)]
        with self.assertRaises(ValueError):
            least_squares_fit(x, [float(i) for i in range(6)])


if __name__ == "__main__":
    unittest.main()
