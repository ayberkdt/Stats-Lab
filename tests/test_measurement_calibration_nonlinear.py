"""Tests for nonlinear calibration, correlated standards, intervals and design.

Expected numbers come from roadmap fixtures (``FX-05-INVERSE``,
``FX-12-COPT-CALIBRATION``, whose stored digits are compared within half a
unit) or from closed forms recomputed here: the four-parameter logistic
inverse, generalised least squares by an exact rational dense solve,
the shared-standard covariance of a straight line, the Fieller and
Working-Hotelling interval equations and the two-point design factor. Monte
Carlo and simulation are independent checks within a few standard errors
with fixed seeds, never expected values.

References:
    [EQ-MEAS-CAL-015], [EQ-MEAS-CAL-016], [EQ-MEAS-CAL-017],
    [EQ-MEAS-CAL-018], [REF-JCGM-100-2008], [REF-SCHEFFE-1973].

"""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
from fractions import Fraction
from statistics import NormalDist

from uncertis.measurement import (
    CalibrationInversionError,
    NonlinearCalibrationFit,
    ResponseModel,
    StraightLineFit,
    calibration_inverse_interval,
    correlated_standards_study,
    design_variance_factor,
    exponential_response,
    four_parameter_logistic,
    gls_line,
    inverse_prediction,
    line_calibration_design,
    nonlinear_calibration_fit,
    nonlinear_inverse_prediction,
    ols_line,
)
from uncertis.stats.inference.bayesian.conjugate import student_t_quantile
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf, f_sf

REL = 1e-12


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored decimal.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(actual - float(text)), half_unit(text))


THETA = (0.05, 1.3, 12.0, 2.1)
LEVELS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]


def logistic(x: float, theta: tuple[float, ...] = THETA) -> float:
    """Return the four-parameter logistic recomputed from its formula.

    Args:
        x: Reference value.
        theta: ``(a, b, c, d)``.

    Returns:
        ``d + (a - d) / (1 + (x / c)^b)``.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    return d + (a - d) / (1.0 + (x / c) ** b)


def logistic_inverse(z: float, theta: tuple[float, ...]) -> float:
    """Return the closed-form logistic inverse for explicit parameters.

    Args:
        z: Indication.
        theta: ``(a, b, c, d)``.

    Returns:
        ``c ((a - d) / (z - d) - 1)^(1 / b)``.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    return c * ((a - d) / (z - d) - 1.0) ** (1.0 / b)


def noisy_logistic_fit(seed: int = 5, sd: float = 0.01) -> NonlinearCalibrationFit:
    """Return a logistic fit of seeded noisy data.

    Args:
        seed: Seed of the noise.
        sd: Noise standard deviation.

    Returns:
        The fit.

    References:
        [EQ-MEAS-CAL-015].

    """
    rng = random.Random(seed)
    z = [logistic(x) + rng.gauss(0.0, sd) for x in LEVELS]
    return nonlinear_calibration_fit(four_parameter_logistic(), LEVELS, z)


class LinearModelAsNonlinear(StoredValueMixin):
    """The nonlinear machinery reproduces the straight-line inverse."""

    def test_fx_05_inverse_delta_method_and_gap(self) -> None:
        """FX-05-INVERSE: x = 3, u = 0.1368393218, Monte Carlo 0.1382."""
        model = ResponseModel(
            "line",
            2,
            lambda x, t: t[0] * x + t[1],
            lambda x, t: (x, 1.0),
            lambda x, t: t[0],
            lambda z, t: (z - t[1]) / t[0],
        )
        cov = ((0.01, -0.004), (-0.004, 0.0064))
        fit = NonlinearCalibrationFit(
            model, (2.0, 1.0), cov, "known-sigma", 0.0, 0.0, 1, 0, True, (0.0, 6.0), 4
        )
        res = nonlinear_inverse_prediction(
            fit, 7.0, 0.05, monte_carlo_draws=40000, seed=11
        )
        self.assertAlmostEqual(res.x, 3.0, delta=3e-15)
        self.assertStored(res.u_first_order, "0.1368393218")
        self.assertAlmostEqual(res.gradient_z, 0.5, delta=1e-15)
        # fixture gradient (z, b, a) = (0.5, -0.5, -1.5); here theta = (a, b)
        self.assertAlmostEqual(res.gradient_theta[0], -1.5, delta=1e-15)
        self.assertAlmostEqual(res.gradient_theta[1], -0.5, delta=1e-15)
        assert res.u_monte_carlo is not None
        assert res.monte_carlo_standard_error is not None
        self.assertLess(
            abs(res.u_monte_carlo - 0.1382), 4.0 * res.monte_carlo_standard_error
        )
        assert res.relative_gap is not None
        self.assertGreater(res.relative_gap, 0.0)
        line = inverse_prediction(2.0, 1.0, cov, 7.0, 0.05)
        self.assertAlmostEqual(res.u_first_order, line.u_first_order, delta=1e-15)


class LogisticCalibration(unittest.TestCase):
    """Four-parameter logistic fit and inverse."""

    def test_noise_free_fit_recovers_parameters_and_inverse_is_exact(self) -> None:
        """Noise-free data: parameters and the closed-form inverse are exact."""
        model = four_parameter_logistic()
        fit = nonlinear_calibration_fit(model, LEVELS, [logistic(x) for x in LEVELS])
        self.assertTrue(fit.converged)
        for got, want in zip(fit.theta, THETA, strict=True):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-9)
        for x_true in (0.8, 5.0, 40.0, 150.0):
            z = logistic(x_true)
            res = nonlinear_inverse_prediction(fit, z, 0.0)
            expect = logistic_inverse(z, THETA)
            self.assertAlmostEqual(res.x / expect, 1.0, delta=1e-8)
            self.assertAlmostEqual(res.x / x_true, 1.0, delta=1e-8)
            self.assertEqual(res.method, "closed-form")

    def test_closed_form_matches_bracketed_root(self) -> None:
        """The exact inverse and the bracketed root search agree."""
        fit = noisy_logistic_fit()
        closed = nonlinear_inverse_prediction(fit, 1.0, 0.01)
        model = dataclasses.replace(fit.model, inverse=None)
        rooted_fit = dataclasses.replace(fit, model=model)
        rooted = nonlinear_inverse_prediction(
            rooted_fit, 1.0, 0.01, x_bracket=(0.01, 1000.0)
        )
        self.assertEqual(rooted.method, "bracketed-root")
        self.assertAlmostEqual(rooted.x / closed.x, 1.0, delta=1e-9)
        self.assertAlmostEqual(
            rooted.u_first_order / closed.u_first_order, 1.0, delta=1e-9
        )
        with self.assertRaises(ValueError):
            nonlinear_inverse_prediction(rooted_fit, 1.0)

    def test_out_of_range_indication_raises(self) -> None:
        """An indication beyond an asymptote has no inverse."""
        fit = noisy_logistic_fit()
        with self.assertRaises(CalibrationInversionError):
            nonlinear_inverse_prediction(fit, 5.0, 0.01)

    def test_delta_method_equals_monte_carlo_at_small_noise(self) -> None:
        """Delta method and Monte Carlo agree within MCSE at small noise."""
        fit = noisy_logistic_fit(sd=0.005)
        res = nonlinear_inverse_prediction(
            fit, 1.0, 0.005, monte_carlo_draws=20000, seed=3
        )
        assert res.u_monte_carlo is not None
        assert res.monte_carlo_standard_error is not None
        self.assertEqual(res.failed_draws, 0)
        self.assertLess(
            abs(res.u_monte_carlo - res.u_first_order),
            4.0 * res.monte_carlo_standard_error,
        )
        self.assertAlmostEqual(
            res.u_first_order**2, res.u_z_part**2 + res.u_theta_part**2, delta=1e-15
        )

    def test_gradient_matches_finite_difference_of_inverse(self) -> None:
        """The implicit gradient equals a central difference of the inverse."""
        fit = noisy_logistic_fit()
        res = nonlinear_inverse_prediction(fit, 1.0, 0.0)
        h = 1e-6
        fd_z = (
            logistic_inverse(1.0 + h, fit.theta) - logistic_inverse(1.0 - h, fit.theta)
        ) / (2.0 * h)
        self.assertAlmostEqual(res.gradient_z, fd_z, delta=1e-6 * abs(fd_z))
        for i in range(4):
            up, dn = list(fit.theta), list(fit.theta)
            up[i] += h
            dn[i] -= h
            fd = (
                logistic_inverse(1.0, tuple(up)) - logistic_inverse(1.0, tuple(dn))
            ) / (2.0 * h)
            self.assertAlmostEqual(
                res.gradient_theta[i], fd, delta=1e-6 * max(1.0, abs(fd))
            )

    def test_extrapolation_is_flagged(self) -> None:
        """An inverse above the calibrated range is flagged, not refused."""
        model = four_parameter_logistic()
        fit = nonlinear_calibration_fit(model, LEVELS, [logistic(x) for x in LEVELS])
        inside = nonlinear_inverse_prediction(fit, logistic(10.0), 0.0)
        outside = nonlinear_inverse_prediction(fit, logistic(600.0), 0.0)
        self.assertFalse(inside.extrapolated)
        self.assertTrue(outside.extrapolated)

    def test_covariance_conventions(self) -> None:
        """Relative weights scale the covariance by the residual variance."""
        rng = random.Random(8)
        z = [logistic(x) + rng.gauss(0.0, 0.01) for x in LEVELS]
        model = four_parameter_logistic()
        sig = [0.01] * len(LEVELS)
        known = nonlinear_calibration_fit(model, LEVELS, z, sigma=sig, sigma_known=True)
        rel = nonlinear_calibration_fit(model, LEVELS, z, sigma=sig)
        self.assertEqual(known.covariance_convention, "known-sigma")
        self.assertEqual(rel.covariance_convention, "residual-scale")
        scale = rel.weighted_rss / rel.dof
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(
                    rel.covariance[i][j] / (known.covariance[i][j] * scale),
                    1.0,
                    delta=1e-7,
                )

    def test_input_validation(self) -> None:
        """Too few points, bad sigma and bad theta0 are rejected."""
        model = four_parameter_logistic()
        z = [logistic(x) for x in LEVELS]
        with self.assertRaises(ValueError):
            nonlinear_calibration_fit(model, LEVELS[:4], [1.0] * 4)
        with self.assertRaises(ValueError):
            nonlinear_calibration_fit(model, LEVELS, z, sigma=[0.0] * 10)
        with self.assertRaises(ValueError):
            nonlinear_calibration_fit(model, LEVELS, z, theta0=[1.0])


class ExponentialCalibration(unittest.TestCase):
    """Exponential response and its exact inverse."""

    def test_noise_free_exponential_and_inverse(self) -> None:
        """Noise-free exponential data: parameters and inverse are exact."""
        theta = (0.5, 0.2, 0.6)
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        z = [theta[0] + theta[1] * math.exp(theta[2] * v) for v in x]
        fit = nonlinear_calibration_fit(exponential_response(), x, z)
        for got, want in zip(fit.theta, theta, strict=True):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-8)
        z0 = theta[0] + theta[1] * math.exp(theta[2] * 3.3)
        res = nonlinear_inverse_prediction(fit, z0, 0.0)
        self.assertAlmostEqual(res.x / 3.3, 1.0, delta=1e-8)
        with self.assertRaises(CalibrationInversionError):
            nonlinear_inverse_prediction(fit, 0.1, 0.0)


def exact_gls(
    x: list[Fraction], z: list[Fraction], sigma: list[list[Fraction]]
) -> tuple[Fraction, Fraction]:
    """Return the GLS line by exact rational Gauss-Jordan elimination.

    Args:
        x: Reference values.
        z: Indications.
        sigma: Covariance of the indication errors.

    Returns:
        ``(slope, intercept)`` of ``min (z - a x - b)' sigma^-1 (z - a x - b)``.

    References:
        [EQ-MEAS-CAL-016].

    """
    n = len(x)
    aug = [
        row[:] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(sigma)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [u - f * w for u, w in zip(aug[r], aug[col], strict=True)]
    winv = [row[n:] for row in aug]

    def quad(u: list[Fraction], v: list[Fraction]) -> Fraction:
        """Return ``u' W v`` with ``W`` the inverse covariance.

        Args:
            u: Left vector.
            v: Right vector.

        Returns:
            The bilinear form.

        References:
            [EQ-MEAS-CAL-016].

        """
        return sum(
            (u[i] * winv[i][j] * v[j] for i in range(n) for j in range(n)),
            Fraction(0),
        )

    one = [Fraction(1)] * n
    sxx, sx1, s11 = quad(x, x), quad(x, one), quad(one, one)
    sxz, s1z = quad(x, z), quad(one, z)
    det = sxx * s11 - sx1 * sx1
    return (s11 * sxz - sx1 * s1z) / det, (sxx * s1z - sx1 * sxz) / det


def whitened_residuals(
    x: list[float],
    z: list[float],
    line: StraightLineFit,
    var: list[float],
    sx: list[list[float]],
) -> list[float]:
    """Return ``L^-1 r`` for the effective covariance at the fitted slope.

    Args:
        x: Reference values.
        z: Indications.
        line: Fitted line.
        var: Indication variances.
        sx: Reference covariance.

    Returns:
        The whitened residuals by a direct Cholesky recursion.

    References:
        [EQ-MEAS-CAL-016].

    """
    a, b = line.slope, line.intercept
    r = [zi - a * xi - b for xi, zi in zip(x, z, strict=True)]
    n = len(r)
    om = [
        [(var[i] if i == j else 0.0) + a * a * sx[i][j] for j in range(n)]
        for i in range(n)
    ]
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = om[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    out: list[float] = []
    for i in range(n):
        out.append((r[i] - sum(low[i][k] * out[k] for k in range(i))) / low[i][i])
    return out


class CorrelatedStandards(unittest.TestCase):
    """GLS line with a full covariance of the standards."""

    X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    Z = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]

    def test_diagonal_covariance_equals_weighted_least_squares(self) -> None:
        """GLS with a diagonal covariance is WLS with weights 1 / variance."""
        var = [0.01, 0.04, 0.09, 0.02, 0.05, 0.03]
        fit = gls_line(self.X, self.Z, var).line
        w = [1.0 / v for v in var]
        sw = math.fsum(w)
        swx = math.fsum(a * b for a, b in zip(w, self.X, strict=True))
        swz = math.fsum(a * b for a, b in zip(w, self.Z, strict=True))
        swxx = math.fsum(a * b * b for a, b in zip(w, self.X, strict=True))
        swxz = math.fsum(a * b * c for a, b, c in zip(w, self.X, self.Z, strict=True))
        det = sw * swxx - swx * swx
        slope = (sw * swxz - swx * swz) / det
        icpt = (swxx * swz - swx * swxz) / det
        self.assertAlmostEqual(fit.slope / slope, 1.0, delta=REL)
        self.assertAlmostEqual(fit.intercept / icpt, 1.0, delta=REL)
        assert fit.covariance is not None
        self.assertAlmostEqual(fit.covariance[0][0] / (sw / det), 1.0, delta=1e-10)
        self.assertEqual(fit.method, "gls")

    def test_full_indication_covariance_matches_exact_dense_solve(self) -> None:
        """A full indication covariance matches an exact rational solve."""
        n = 6
        sigma = [[0.04 * (0.6 ** abs(i - j)) for j in range(n)] for i in range(n)]
        fit = gls_line(self.X, self.Z, sigma).line
        fr = [[Fraction(v) for v in row] for row in sigma]
        xf = [Fraction(v) for v in self.X]
        zf = [Fraction(v) for v in self.Z]
        a, b = exact_gls(xf, zf, fr)
        self.assertAlmostEqual(fit.slope / float(a), 1.0, delta=1e-11)
        self.assertAlmostEqual(fit.intercept / float(b), 1.0, delta=1e-11)

    def test_shared_standard_inflates_intercept_not_slope(self) -> None:
        """A fully shared standard error leaves the slope at OLS."""
        n, u, s2 = 6, 0.1, 0.04
        shared = [[u * u] * n for _ in range(n)]
        fit = gls_line(self.X, self.Z, [s2] * n, shared)
        line = fit.line
        ols = ols_line(self.X, self.Z)
        self.assertTrue(fit.correlated)
        self.assertAlmostEqual(line.slope / ols.slope, 1.0, delta=1e-7)
        xbar = math.fsum(self.X) / n
        sxx = math.fsum((v - xbar) ** 2 for v in self.X)
        a = line.slope
        assert line.covariance is not None
        self.assertAlmostEqual(line.covariance[0][0] / (s2 / sxx), 1.0, delta=1e-9)
        want_b = s2 * (1.0 / n + xbar**2 / sxx) + a * a * u * u
        self.assertAlmostEqual(line.covariance[1][1] / want_b, 1.0, delta=1e-9)
        want_c = -xbar * s2 / sxx
        self.assertAlmostEqual(line.covariance[0][1] / want_c, 1.0, delta=1e-9)

    def test_inverse_uncertainty_with_shared_standard(self) -> None:
        """The shared standard enters the inverse uncertainty in full."""
        n, u, s2, uz = 6, 0.1, 0.04, 0.2
        shared = [[u * u] * n for _ in range(n)]
        study = correlated_standards_study(self.X, self.Z, shared, [s2] * n, 7.0, uz)
        a = study.correlated.line.slope
        b = study.correlated.line.intercept
        xbar = math.fsum(self.X) / n
        sxx = math.fsum((v - xbar) ** 2 for v in self.X)
        va = s2 / sxx
        vb = s2 * (1.0 / n + xbar**2 / sxx) + a * a * u * u
        cab = -xbar * va
        x0 = (7.0 - b) / a
        var = (uz**2 + vb + x0 * x0 * va + 2.0 * x0 * cab) / (a * a)
        got = study.inverse_correlated.u_first_order
        self.assertAlmostEqual(got / math.sqrt(var), 1.0, delta=1e-9)
        self.assertGreater(study.uncertainty_ratio, 1.05)
        self.assertGreater(got, study.inverse_independent.u_first_order)

    def test_vanishing_reference_covariance_reproduces_known_x_fit(self) -> None:
        """Sx -> 0 reproduces the exact-reference weighted fit."""
        var = [0.01, 0.04, 0.09, 0.02, 0.05, 0.03]
        tiny = [[1e-14 if i == j else 0.0 for j in range(6)] for i in range(6)]
        eiv = gls_line(self.X, self.Z, var, tiny).line
        known = gls_line(self.X, self.Z, var).line
        self.assertAlmostEqual(eiv.slope / known.slope, 1.0, delta=1e-7)
        self.assertAlmostEqual(eiv.intercept / known.intercept, 1.0, delta=1e-7)

    def test_independent_reference_error_objective_and_covariance(self) -> None:
        """The reported objective is the profiled joint Mahalanobis distance."""
        var = [0.04] * 6
        sx = [[0.05 if i == j else 0.0 for j in range(6)] for i in range(6)]
        with_x = gls_line(self.X, self.Z, var, sx).line
        without = gls_line(self.X, self.Z, var).line
        assert with_x.covariance is not None and without.covariance is not None
        self.assertTrue(with_x.converged)
        self.assertGreater(with_x.covariance[0][0], without.covariance[0][0])
        res = whitened_residuals(self.X, self.Z, with_x, var, sx)
        self.assertAlmostEqual(
            with_x.objective, math.fsum(r * r for r in res), delta=1e-9
        )
        self.assertEqual(with_x.dof, 4)

    def test_invalid_covariances_rejected(self) -> None:
        """Asymmetric, negative, mis-shaped and singular covariances fail."""
        n = 6
        with self.assertRaises(ValueError):
            gls_line(self.X, self.Z, [0.04] * 5)
        with self.assertRaises(ValueError):
            gls_line(self.X, self.Z, [-0.04] + [0.04] * 5)
        bad = [[0.04 if i == j else 0.0 for j in range(n)] for i in range(n)]
        bad[0][1] = 0.01
        with self.assertRaises(ValueError):
            gls_line(self.X, self.Z, bad)
        with self.assertRaises(ValueError):
            gls_line(self.X, self.Z, [[0.04] * n for _ in range(n)])
        with self.assertRaises(ValueError):
            gls_line([1.0] * 6, self.Z, [0.04] * n)


def simulate_calibration(
    rng: random.Random, levels: list[float], a: float, b: float, sigma: float
) -> tuple[float, float, float]:
    """Return the OLS slope, intercept and residual sd of simulated data.

    Args:
        rng: Random generator.
        levels: Reference values.
        a: True slope.
        b: True intercept.
        sigma: Indication standard deviation.

    Returns:
        ``(slope, intercept, s)``.

    References:
        [EQ-MEAS-CAL-017].

    """
    z = [a * x + b + rng.gauss(0.0, sigma) for x in levels]
    fit = ols_line(levels, z)
    return fit.slope, fit.intercept, math.sqrt(fit.objective / fit.dof)


class InverseIntervals(unittest.TestCase):
    """Single-use and multiple-use inverse intervals."""

    X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    Z = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]

    def setUp(self) -> None:
        """Compute the sums of the fixed calibration data.

        References:
            [EQ-MEAS-CAL-017]. No other equation is evaluated.

        """
        n = len(self.X)
        self.n = n
        self.xbar = math.fsum(self.X) / n
        self.zbar = math.fsum(self.Z) / n
        self.sxx = math.fsum((v - self.xbar) ** 2 for v in self.X)
        fit = ols_line(self.X, self.Z)
        self.a = fit.slope
        self.s = math.sqrt(fit.objective / fit.dof)

    def h(self, x0: float) -> float:
        """Return ``1/n + (x0 - xbar)^2 / Sxx``.

        Args:
            x0: Reference value.

        Returns:
            The leverage of the fitted line at ``x0``.

        References:
            [EQ-MEAS-CAL-017].

        """
        return 1.0 / self.n + (x0 - self.xbar) ** 2 / self.sxx

    def yhat(self, x0: float) -> float:
        """Return the fitted indication at ``x0``.

        Args:
            x0: Reference value.

        Returns:
            ``zbar + a (x0 - xbar)``.

        References:
            [EQ-MEAS-CAL-017].

        """
        return self.zbar + self.a * (x0 - self.xbar)

    def test_single_use_limits_satisfy_the_defining_equation(self) -> None:
        """Both limits solve |z0 - yhat| = t s sqrt(1 + h)."""
        iv = calibration_inverse_interval(self.X, self.Z, 7.0, level=0.9)
        t = student_t_quantile(0.95, 4)
        self.assertTrue(iv.bounded)
        self.assertIsNotNone(iv.fieller)
        for lim in (iv.lower, iv.upper):
            lhs = abs(7.0 - self.yhat(lim))
            rhs = t * self.s * math.sqrt(1.0 + self.h(lim))
            self.assertAlmostEqual(lhs / rhs, 1.0, delta=1e-9)
        self.assertLess(iv.lower, iv.x)
        self.assertGreater(iv.upper, iv.x)
        self.assertIn("ONE", iv.guarantee)

    def test_single_use_unbounded_when_slope_is_not_significant(self) -> None:
        """A flat calibration gives an unbounded set, never truncated."""
        z = [1.0, 1.4, 0.7, 1.3, 0.8, 1.1]
        iv = calibration_inverse_interval(self.X, z, 1.0, level=0.95)
        self.assertFalse(iv.bounded)
        self.assertIn(iv.shape, ("two_rays", "whole_line", "single_ray"))
        self.assertTrue(math.isinf(iv.lower) or math.isinf(iv.upper))
        mu = calibration_inverse_interval(self.X, z, 1.0, multiple_use=(0.9, 0.05))
        self.assertFalse(mu.bounded)
        self.assertEqual((mu.lower, mu.upper), (-math.inf, math.inf))

    def test_multiple_use_limits_and_factors(self) -> None:
        """Limits solve the band equation; the factors match their definitions."""
        p_cov, alpha = 0.9, 0.05
        iv = calibration_inverse_interval(
            self.X, self.Z, 7.0, multiple_use=(p_cov, alpha)
        )
        assert iv.half_width_factors is not None
        c_band, c_sigma = iv.half_width_factors
        self.assertTrue(iv.bounded)
        for lim in (iv.lower, iv.upper):
            lhs = abs(7.0 - self.yhat(lim))
            rhs = self.s * (c_band * math.sqrt(self.h(lim)) + c_sigma)
            self.assertAlmostEqual(lhs / rhs, 1.0, delta=1e-9)
        sf = f_sf(0.5 * c_band**2, 2, 4)
        self.assertAlmostEqual(sf / (alpha / 2), 1.0, delta=1e-9)
        zp = NormalDist().inv_cdf(0.5 * (1.0 + p_cov))
        q = 4.0 / (c_sigma / zp) ** 2
        self.assertAlmostEqual(chi_square_sf(q, 4) / (1 - alpha / 2), 1.0, delta=1e-9)
        single = calibration_inverse_interval(self.X, self.Z, 7.0, level=0.95)
        self.assertLess(iv.lower, single.lower)
        self.assertGreater(iv.upper, single.upper)
        self.assertEqual(iv.multiple_use, (p_cov, alpha))
        self.assertAlmostEqual(iv.confidence, 0.95, delta=1e-15)
        self.assertIn("not every interval", iv.guarantee)
        self.assertIn("Scheffe", iv.procedure)

    def test_replicates_narrow_the_interval(self) -> None:
        """Averaging m new readings shrinks both interval kinds."""
        one = calibration_inverse_interval(self.X, self.Z, 7.0)
        four = calibration_inverse_interval(self.X, self.Z, 7.0, new_replicates=4)
        self.assertLess(four.upper - four.lower, one.upper - one.lower)
        mu = (0.9, 0.05)
        mu1 = calibration_inverse_interval(self.X, self.Z, 7.0, multiple_use=mu)
        mu4 = calibration_inverse_interval(
            self.X, self.Z, 7.0, multiple_use=mu, new_replicates=4
        )
        self.assertLess(mu4.upper - mu4.lower, mu1.upper - mu1.lower)

    def test_extrapolation_flag_and_validation(self) -> None:
        """An inverse outside the levels is flagged; bad inputs fail."""
        far = calibration_inverse_interval(self.X, self.Z, 30.0)
        near = calibration_inverse_interval(self.X, self.Z, 7.0)
        self.assertTrue(far.extrapolated)
        self.assertFalse(near.extrapolated)
        with self.assertRaises(ValueError):
            calibration_inverse_interval(self.X, self.Z, 7.0, level=1.0)
        with self.assertRaises(ValueError):
            calibration_inverse_interval(self.X, self.Z, 7.0, multiple_use=(1.0, 0.05))
        with self.assertRaises(ValueError):
            calibration_inverse_interval(self.X, self.Z, 7.0, new_replicates=0)

    def test_single_use_coverage_by_simulation(self) -> None:
        """One future indication: coverage equals the level within 4 MCSE."""
        rng = random.Random(20261202)
        levels = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        a, b, sigma, x0 = 2.0, 1.0, 1.0, 3.3
        n_sim, hits = 3000, 0
        for _ in range(n_sim):
            z = [a * x + b + rng.gauss(0.0, sigma) for x in levels]
            z0 = a * x0 + b + rng.gauss(0.0, sigma)
            iv = calibration_inverse_interval(levels, z, z0, level=0.95)
            hits += iv.lower <= x0 <= iv.upper
        mcse = math.sqrt(0.95 * 0.05 / n_sim)
        self.assertLess(abs(hits / n_sim - 0.95), 4.0 * mcse)

    def test_multiple_use_population_coverage_by_simulation(self) -> None:
        """Multiple-use intervals keep a proportion P of the future population.

        For each simulated calibration the population coverage at fixed
        reference values is the exact Gaussian probability that a future
        indication falls inside the band; the multiple-use rule needs it to
        reach P in at least 1 - alpha of the calibrations, which pointwise
        single-use intervals applied repeatedly do not achieve.
        """
        rng = random.Random(77)
        levels = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        a, b, sigma, p_cov, alpha = 2.0, 1.0, 1.0, 0.95, 0.05
        n, nu = len(levels), len(levels) - 2
        xbar = math.fsum(levels) / n
        sxx = math.fsum((v - xbar) ** 2 for v in levels)
        probe = calibration_inverse_interval(
            levels,
            [a * x + b + rng.gauss(0.0, sigma) for x in levels],
            8.0,
            multiple_use=(p_cov, alpha),
        )
        assert probe.half_width_factors is not None
        c_band, c_sigma = probe.half_width_factors
        t = student_t_quantile(1.0 - alpha / 2.0, nu)
        phi = NormalDist().cdf
        grid = [0.0, 1.75, 3.5, 5.25, 7.0]
        n_sim, ok_multi, ok_single = 2000, 0, 0
        for _ in range(n_sim):
            ah, bh, s = simulate_calibration(rng, levels, a, b, sigma)
            all_multi = all_single = True
            for x0 in grid:
                h = 1.0 / n + (x0 - xbar) ** 2 / sxx
                delta = (a - ah) * x0 + (b - bh)
                k_multi = s * (c_band * math.sqrt(h) + c_sigma)
                k_single = t * s * math.sqrt(1.0 + h)
                for k, is_multi in ((k_multi, True), (k_single, False)):
                    cover = phi((k - delta) / sigma) - phi((-k - delta) / sigma)
                    if cover < p_cov:
                        if is_multi:
                            all_multi = False
                        else:
                            all_single = False
            ok_multi += all_multi
            ok_single += all_single
        mcse = math.sqrt(0.95 * 0.05 / n_sim)
        self.assertGreater(ok_multi / n_sim, 1.0 - alpha - 4.0 * mcse)
        self.assertLess(ok_single / n_sim, 0.8)

    def test_interval_membership_matches_the_band_for_random_draws(self) -> None:
        """x0 lies in the multiple-use interval iff |z - yhat(x0)| <= k(x0)."""
        rng = random.Random(4)
        mu = (0.9, 0.1)
        probe = calibration_inverse_interval(self.X, self.Z, 7.0, multiple_use=mu)
        assert probe.half_width_factors is not None
        c_band, c_sigma = probe.half_width_factors
        for _ in range(200):
            z0 = rng.uniform(2.0, 12.0)
            x0 = rng.uniform(0.0, 7.0)
            iv = calibration_inverse_interval(self.X, self.Z, z0, multiple_use=mu)
            k = self.s * (c_band * math.sqrt(self.h(x0)) + c_sigma)
            inside = abs(z0 - self.yhat(x0)) <= k
            self.assertEqual(iv.lower <= x0 <= iv.upper, inside)


class CalibrationDesign(StoredValueMixin):
    """Placement of straight-line calibration levels."""

    def test_fx_12_copt_calibration_factors(self) -> None:
        """FX-12-COPT-CALIBRATION: 1.36, 1.0, mass 0.8 and determinant 0.64."""
        d = line_calibration_design(0.6, -1.0, 1.0, 10)
        self.assertStored(d.equal_split_factor, "1.36")
        self.assertStored(d.optimal_factor, "1.0")
        self.assertStored(d.optimal_mass_upper, "0.8")
        self.assertStored(d.information_determinant, "0.64")
        self.assertAlmostEqual(d.equal_split_factor, 1.0 + 0.6**2, delta=1e-15)
        self.assertEqual(d.runs_at_upper, 8)
        self.assertAlmostEqual(d.integer_factor, 1.0, delta=1e-15)
        self.assertFalse(d.lack_of_fit_testable)
        self.assertEqual(d.residual_dof, 8)

    def test_two_point_and_equal_split_closed_forms(self) -> None:
        """Two-point and equal-split factors follow 1/m + 1/n + (x0-xbar)^2/Sxx."""
        d2 = line_calibration_design(0.6, -1.0, 1.0, 2)
        want = 1.0 + 0.5 + 0.36 / 2.0
        self.assertAlmostEqual(d2.inverse_factor / want, 1.0, delta=REL)
        self.assertAlmostEqual(d2.two_point_inverse_factor / want, 1.0, delta=REL)
        explicit = design_variance_factor([-1.0, 1.0], 0.6)
        self.assertAlmostEqual(explicit / want, 1.0, delta=REL)
        d10 = line_calibration_design(0.6, -1.0, 1.0, 10)
        equal = design_variance_factor([-1.0] * 5 + [1.0] * 5, 0.6)
        self.assertAlmostEqual(equal, 1.0 + 0.1 + 0.36 / 10.0, delta=REL)
        best = design_variance_factor([-1.0] * 2 + [1.0] * 8, 0.6)
        self.assertAlmostEqual(best / d10.inverse_factor, 1.0, delta=REL)
        self.assertLess(d10.inverse_factor, equal)

    def test_best_integer_split_is_the_enumerated_minimum(self) -> None:
        """No other integer split of the end-point runs does better."""
        for x0, n in ((0.3, 7), (-0.45, 9), (0.0, 6), (0.9, 12)):
            d = line_calibration_design(x0, -1.0, 1.0, n)
            values = [
                design_variance_factor([-1.0] * (n - k) + [1.0] * k, x0)
                for k in range(1, n)
            ]
            self.assertAlmostEqual(d.inverse_factor / min(values), 1.0, delta=REL)
            got = values[d.runs_at_upper - 1]
            self.assertAlmostEqual(d.inverse_factor / got, 1.0, delta=REL)

    def test_continuous_optimum_is_the_minimum_over_masses(self) -> None:
        """A grid over the mass at +1 puts the minimum at (1 + u0) / 2."""
        u0 = 0.35
        d = line_calibration_design(u0, -1.0, 1.0, 20)

        def factor(w: float) -> float:
            """Return the mean-prediction factor for mass ``w`` at +1.

            Args:
                w: Mass at the upper end.

            Returns:
                ``1 + (u0 - m1)^2 / (1 - m1^2)`` with ``m1 = 2 w - 1``.

            References:
                [EQ-MEAS-CAL-018].

            """
            m1 = 2.0 * w - 1.0
            return 1.0 + (u0 - m1) ** 2 / (1.0 - m1 * m1)

        grid = [i / 1000.0 for i in range(1, 1000)]
        best = min(grid, key=factor)
        self.assertAlmostEqual(best, d.optimal_mass_upper, delta=1e-3)
        self.assertGreaterEqual(min(factor(w) for w in grid), 1.0 - 1e-15)

    def test_range_scaling_is_invariant(self) -> None:
        """Rescaling and shifting the range leaves the factors unchanged."""
        d1 = line_calibration_design(0.6, -1.0, 1.0, 10)
        d2 = line_calibration_design(40.0 + 5.0 * 0.6, 35.0, 45.0, 10)
        self.assertAlmostEqual(d2.scaled_target, 0.6, delta=1e-14)
        self.assertAlmostEqual(d2.inverse_factor, d1.inverse_factor, delta=1e-14)
        self.assertEqual(d2.runs_at_upper, d1.runs_at_upper)

    def test_design_variance_matches_first_order_inverse_prediction(self) -> None:
        """The factor equals the delta-method variance of the straight line."""
        levels = [-1.0] * 2 + [1.0] * 8
        a, b, sigma, x0 = 3.0, 0.5, 0.2, 0.6
        n = len(levels)
        xbar = math.fsum(levels) / n
        sxx = math.fsum((v - xbar) ** 2 for v in levels)
        va = sigma**2 / sxx
        cov = ((va, -xbar * va), (-xbar * va, sigma**2 * (1.0 / n + xbar**2 / sxx)))
        pred = inverse_prediction(a, b, cov, a * x0 + b, sigma)
        want = sigma**2 / a**2 * design_variance_factor(levels, x0)
        self.assertAlmostEqual(pred.u_first_order**2 / want, 1.0, delta=1e-12)

    def test_invalid_designs_rejected(self) -> None:
        """A target outside the range, a tiny n or equal levels fail."""
        with self.assertRaises(ValueError):
            line_calibration_design(1.5, -1.0, 1.0, 10)
        with self.assertRaises(ValueError):
            line_calibration_design(0.0, -1.0, 1.0, 1)
        with self.assertRaises(ValueError):
            line_calibration_design(0.0, 1.0, 1.0, 5)
        with self.assertRaises(ValueError):
            design_variance_factor([2.0, 2.0, 2.0], 2.0)


if __name__ == "__main__":
    unittest.main()
