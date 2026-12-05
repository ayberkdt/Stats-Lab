"""Tests for errors-in-variables, multichannel and chain-response calibration.

Expected numbers come from roadmap fixtures (``FX-05-YORK-PEARSON``,
``FX-05-DEMING``, ``FX-05-INVERSE``, ``FX-05-GUM-H3``; stored digits compared
within half a unit) or from closed forms recomputed here: weighted least
squares for exact references, the effective-variance covariance
``(X' Omega^-1 X)^-1`` for shared reference errors, the profile objective of
a nonlinear model by a one-dimensional search, and the York solution of the
library. Monte Carlo is an independent check within a few standard errors
with fixed seeds, never an expected value.

References:
    [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020], [EQ-MEAS-CAL-021],
    [EQ-MEAS-CAL-022], [EQ-MEAS-CAL-023],
    [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    AffineResponse,
    CalibratedResponseStage,
    MeasurementChain,
    MultichannelCalibrationFit,
    NoiseStage,
    OrthogonalDistanceFit,
    PolynomialResponse,
    RegressionModel,
    ResponseStage,
    WhiteNoise,
    calibrate_chain_response,
    joint_inverse_prediction,
    multichannel_inverse_prediction,
    multichannel_line_fit,
    orthogonal_distance_regression,
    polynomial_model,
    york_line,
)
from uncertis.numerics.linalg import cholesky_semidefinite, inverse_spd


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
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative difference, with an absolute floor.

        Args:
            actual: Computed value.
            expected: Recomputed value.
            rel: Relative tolerance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(abs(expected), 1e-300) + 1e-300,
            msg=f"{actual} vs {expected}",
        )


PEARSON_X = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
PEARSON_Y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
PEARSON_WX = [1000.0, 1000.0, 500.0, 800.0, 200.0, 80.0, 60.0, 20.0, 1.8, 1.0]
PEARSON_WY = [1.0, 1.8, 4.0, 8.0, 20.0, 20.0, 70.0, 70.0, 100.0, 500.0]
DEMING_X = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
DEMING_Y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]


def wls_line(
    x: list[float], z: list[float], s: list[float]
) -> tuple[float, float, list[list[float]]]:
    """Return the weighted least-squares line and its covariance.

    Args:
        x: Reference values.
        z: Indications.
        s: Standard deviations of the indications.

    Returns:
        ``(slope, intercept, covariance of (slope, intercept))`` from the
        normal equations written out for two parameters.

    References:
        [EQ-MEAS-CAL-001]. No other equation is evaluated.

    """
    w = [1.0 / v**2 for v in s]
    sw = math.fsum(w)
    swx = math.fsum(a * b for a, b in zip(w, x, strict=True))
    swxx = math.fsum(a * b * b for a, b in zip(w, x, strict=True))
    swz = math.fsum(a * b for a, b in zip(w, z, strict=True))
    swxz = math.fsum(a * b * c for a, b, c in zip(w, x, z, strict=True))
    det = sw * swxx - swx * swx
    slope = (sw * swxz - swx * swz) / det
    intercept = (swxx * swz - swx * swxz) / det
    return (
        slope,
        intercept,
        [[sw / det, -swx / det], [-swx / det, swxx / det]],
    )


class TestOrthogonalDistance(StoredValueMixin):
    """Orthogonal distance regression [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020]."""

    def pearson(self) -> OrthogonalDistanceFit:
        """Return the ODR line of Pearson's data with York's weights.

        Returns:
            The fit.

        References:
            [EQ-MEAS-CAL-019]. No other equation is evaluated.

        """
        return orthogonal_distance_regression(
            polynomial_model(1),
            PEARSON_X,
            PEARSON_Y,
            [0.0, 0.0],
            u_x=[1 / math.sqrt(w) for w in PEARSON_WX],
            u_y=[1 / math.sqrt(w) for w in PEARSON_WY],
        )

    def test_fx_05_york_pearson_stored_values(self) -> None:
        """FX-05-YORK-PEARSON: line, unscaled and scaled standard errors."""
        fit = self.pearson()
        self.assertTrue(fit.converged)
        self.assertStored(fit.beta[0], "5.4799102")
        self.assertStored(fit.beta[1], "-0.48053341")
        self.assertStored(fit.u_beta[0], "0.294971")
        self.assertStored(fit.u_beta[1], "0.057985")
        self.assertStored(fit.objective, "11.866353")
        self.assertStored(fit.reduced_chi_square, "1.48329")
        assert fit.scaled_covariance is not None
        self.assertStored(math.sqrt(fit.scaled_covariance[1][1]), "0.0706203")
        self.assertStored(math.sqrt(fit.scaled_covariance[0][0]), "0.359247")
        self.assertEqual(fit.dof, 8)

    def test_fx_05_york_pearson_equals_york_line(self) -> None:
        """FX-05-YORK-PEARSON: ODR equals the library York solution to 1e-9."""
        fit = self.pearson()
        ref = york_line(
            PEARSON_X,
            PEARSON_Y,
            [1 / math.sqrt(w) for w in PEARSON_WX],
            [1 / math.sqrt(w) for w in PEARSON_WY],
        )
        assert ref.covariance is not None
        self.assertRel(fit.beta[1], ref.slope, 1e-9)
        self.assertRel(fit.beta[0], ref.intercept, 1e-9)
        self.assertRel(fit.objective, ref.objective, 1e-9)
        # york_line orders (slope, intercept); ODR orders (intercept, slope).
        self.assertRel(fit.covariance[1][1], ref.covariance[0][0], 1e-8)
        self.assertRel(fit.covariance[0][0], ref.covariance[1][1], 1e-8)
        self.assertRel(fit.covariance[0][1], ref.covariance[0][1], 1e-8)

    def test_correlated_errors_equal_york_line(self) -> None:
        """York line with correlated errors; the covariance form agrees."""
        ux = [0.10, 0.12, 0.09, 0.15, 0.11, 0.10]
        uy = [0.20, 0.18, 0.25, 0.22, 0.19, 0.21]
        x = [0.5, 1.4, 2.2, 3.1, 4.3, 5.0]
        z = [2.1, 3.2, 3.9, 5.3, 6.1, 7.4]
        r = 0.4
        fit = orthogonal_distance_regression(
            polynomial_model(1), x, z, [0.0, 1.0], u_x=ux, u_y=uy, correlation=r
        )
        ref = york_line(x, z, ux, uy, r)
        self.assertRel(fit.beta[1], ref.slope, 1e-9)
        self.assertRel(fit.beta[0], ref.intercept, 1e-9)
        self.assertRel(fit.objective, ref.objective, 1e-9)
        cov = [
            [[a * a, r * a * b], [r * a * b, b * b]]
            for a, b in zip(ux, uy, strict=True)
        ]
        alt = orthogonal_distance_regression(
            polynomial_model(1), x, z, [0.0, 1.0], covariance=cov
        )
        self.assertRel(alt.beta[1], fit.beta[1], 1e-12)
        self.assertRel(alt.objective, fit.objective, 1e-12)

    def test_fx_05_deming_lambda_one(self) -> None:
        """FX-05-DEMING: equal error variances give the first principal axis."""
        n = len(DEMING_X)
        fit = orthogonal_distance_regression(
            polynomial_model(1),
            DEMING_X,
            DEMING_Y,
            [0.0, 1.0],
            u_x=[1.0] * n,
            u_y=[1.0] * n,
        )
        self.assertStored(fit.beta[1], "0.9730548324")
        self.assertStored(fit.beta[0], "0.1594268835")

    def test_fx_05_deming_error_free_x_is_ols(self) -> None:
        """FX-05-DEMING: exact references (and a tiny u_x) give the OLS slope."""
        n = len(DEMING_X)
        exact = orthogonal_distance_regression(
            polynomial_model(1),
            DEMING_X,
            DEMING_Y,
            [0.0, 1.0],
            u_x=[0.0] * n,
            u_y=[1.0] * n,
        )
        self.assertStored(exact.beta[1], "0.967332451")
        tiny = orthogonal_distance_regression(
            polynomial_model(1),
            DEMING_X,
            DEMING_Y,
            [0.0, 1.0],
            u_x=[1e-5] * n,
            u_y=[1.0] * n,
        )
        self.assertLessEqual(abs(tiny.beta[1] - 0.967332451), 1e-8)
        self.assertEqual(exact.latent_x, tuple(DEMING_X))

    def test_exact_references_equal_weighted_least_squares(self) -> None:
        """Zero reference variance: closed-form WLS slope, intercept, covariance."""
        s = [0.1, 0.2, 0.15, 0.3, 0.1, 0.25, 0.2, 0.15]
        fit = orthogonal_distance_regression(
            polynomial_model(1),
            DEMING_X,
            DEMING_Y,
            [0.0, 0.0],
            u_x=[0.0] * 8,
            u_y=s,
        )
        slope, intercept, cov = wls_line(DEMING_X, DEMING_Y, s)
        self.assertRel(fit.beta[1], slope, 1e-11)
        self.assertRel(fit.beta[0], intercept, 1e-11)
        self.assertRel(fit.covariance[1][1], cov[0][0], 1e-11)
        self.assertRel(fit.covariance[0][0], cov[1][1], 1e-11)
        self.assertRel(fit.covariance[0][1], cov[0][1], 1e-11)

    def profile_objective(
        self,
        beta: tuple[float, float],
        x: list[float],
        y: list[float],
        ux: float,
        uy: float,
    ) -> float:
        """Return ``S`` for ``y = A exp(k x)`` with the latent values profiled out.

        Args:
            beta: ``(A, k)``.
            x: Observed references.
            y: Observed indications.
            ux: Reference uncertainty.
            uy: Indication uncertainty.

        Returns:
            The sum over points of the minimum over ``xi`` of the squared
            Mahalanobis distance, found by ternary search.

        References:
            [EQ-MEAS-CAL-019].

        """
        total = 0.0
        for xo, yo in zip(x, y, strict=True):

            def dist(xi: float, xo: float = xo, yo: float = yo) -> float:
                """Return the squared distance for a latent value.

                Args:
                    xi: Latent reference value.
                    xo: Observed reference.
                    yo: Observed indication.

                Returns:
                    The squared Mahalanobis distance.

                References:
                    [EQ-MEAS-CAL-019].

                """
                return ((xo - xi) / ux) ** 2 + (
                    (yo - beta[0] * math.exp(beta[1] * xi)) / uy
                ) ** 2

            lo, hi = xo - 6 * ux, xo + 6 * ux
            for _ in range(200):
                m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                if dist(m1) < dist(m2):
                    hi = m2
                else:
                    lo = m1
            total += dist(0.5 * (lo + hi))
        return total

    def exponential_model(self) -> RegressionModel:
        """Return ``y = A exp(k x)`` with exact derivatives.

        Returns:
            The model.

        References:
            [EQ-MEAS-CAL-019]. No other equation is evaluated.

        """
        return RegressionModel(
            lambda x, b: b[0] * math.exp(b[1] * x),
            lambda x, b: b[0] * b[1] * math.exp(b[1] * x),
            lambda x, b: (math.exp(b[1] * x), b[0] * x * math.exp(b[1] * x)),
        )

    def test_nonlinear_matches_profile_objective(self) -> None:
        """The augmented fit minimises the independently profiled objective."""
        rng = random.Random(20260215)
        xi = [0.4 * i for i in range(12)]
        ux, uy = 0.08, 0.15
        x = [v + rng.gauss(0.0, ux) for v in xi]
        y = [2.0 * math.exp(0.3 * v) + rng.gauss(0.0, uy) for v in xi]
        fit = orthogonal_distance_regression(
            self.exponential_model(), x, y, [1.5, 0.2], u_x=[ux] * 12, u_y=[uy] * 12
        )
        self.assertTrue(fit.converged)
        beta = (fit.beta[0], fit.beta[1])
        s_prof = self.profile_objective(beta, x, y, ux, uy)
        self.assertRel(fit.objective, s_prof, 1e-9)
        for db in ((1e-3, 0.0), (-1e-3, 0.0), (0.0, 1e-4), (0.0, -1e-4)):
            moved = (beta[0] + db[0], beta[1] + db[1])
            self.assertGreater(self.profile_objective(moved, x, y, ux, uy), s_prof)
        # The profile gradient vanishes at the fit (central differences).
        h = 1e-5
        for k in range(2):
            up, dn = list(beta), list(beta)
            up[k] += h
            dn[k] -= h
            grad = (
                self.profile_objective((up[0], up[1]), x, y, ux, uy)
                - self.profile_objective((dn[0], dn[1]), x, y, ux, uy)
            ) / (2 * h)
            self.assertLess(abs(grad), 1e-4)

    def test_finite_difference_model_matches_exact_derivatives(self) -> None:
        """A model given without derivatives reaches the same fit to 1e-8."""
        rng = random.Random(7)
        xi = [0.4 * i for i in range(10)]
        x = [v + rng.gauss(0.0, 0.05) for v in xi]
        y = [2.0 * math.exp(0.3 * v) + rng.gauss(0.0, 0.1) for v in xi]
        exact = orthogonal_distance_regression(
            self.exponential_model(), x, y, [1.5, 0.2], u_x=[0.05] * 10, u_y=[0.1] * 10
        )
        plain = RegressionModel(lambda x, b: b[0] * math.exp(b[1] * x))
        approx = orthogonal_distance_regression(
            plain, x, y, [1.5, 0.2], u_x=[0.05] * 10, u_y=[0.1] * 10
        )
        for a, b in zip(exact.beta, approx.beta, strict=True):
            self.assertRel(a, b, 1e-8)

    def test_noise_free_data_recover_the_curve(self) -> None:
        """Data on the curve give S = 0 and the true coefficients."""
        xs = [0.5 * i for i in range(8)]
        ys = [1.7 * math.exp(0.25 * v) for v in xs]
        fit = orthogonal_distance_regression(
            self.exponential_model(), xs, ys, [1.0, 0.1], u_x=[0.1] * 8, u_y=[0.2] * 8
        )
        self.assertLess(fit.objective, 1e-16)
        self.assertRel(fit.beta[0], 1.7, 1e-7)
        self.assertRel(fit.beta[1], 0.25, 1e-7)

    def test_monte_carlo_bias_and_spread_within_mcse(self) -> None:
        """Seeded simulation: mean and spread of the estimates agree within MCSE."""
        rng = random.Random(14051)
        xi = [0.4 * i for i in range(12)]
        ux, uy, m = 0.05, 0.08, 200
        model = self.exponential_model()
        est: list[tuple[float, float]] = []
        sds: list[tuple[float, float]] = []
        for _ in range(m):
            x = [v + rng.gauss(0.0, ux) for v in xi]
            y = [2.0 * math.exp(0.3 * v) + rng.gauss(0.0, uy) for v in xi]
            fit = orthogonal_distance_regression(
                model, x, y, [1.5, 0.2], u_x=[ux] * 12, u_y=[uy] * 12
            )
            est.append((fit.beta[0], fit.beta[1]))
            sds.append((fit.u_beta[0], fit.u_beta[1]))
        for k, truth in enumerate((2.0, 0.3)):
            vals = [e[k] for e in est]
            mean = math.fsum(vals) / m
            sd = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / (m - 1))
            self.assertLess(abs(mean - truth), 4.0 * sd / math.sqrt(m))
            model_sd = math.fsum(s[k] for s in sds) / m
            self.assertLess(abs(sd / model_sd - 1.0), 4.0 / math.sqrt(2.0 * (m - 1)))

    def test_polynomial_degree_two_exact_references(self) -> None:
        """A quadratic with exact references equals WLS normal equations."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        y = [1.0, 1.9, 4.2, 8.8, 15.3, 24.6]
        s = [0.1] * 6
        fit = orthogonal_distance_regression(
            polynomial_model(2), x, y, [0.0, 0.0, 0.0], u_x=[0.0] * 6, u_y=s
        )
        # Normal equations X' X b = X' y with X = [1, x, x^2], solved by the
        # library's SPD inverse applied to power sums computed here.
        gram = tuple(
            tuple(math.fsum(v ** (i + j) for v in x) for j in range(3))
            for i in range(3)
        )
        rhs = [math.fsum(v**i * w for v, w in zip(x, y, strict=True)) for i in range(3)]
        inv = inverse_spd(gram)
        for i in range(3):
            self.assertRel(
                fit.beta[i], math.fsum(inv[i][j] * rhs[j] for j in range(3)), 1e-10
            )
            self.assertRel(fit.covariance[i][i], inv[i][i] * 0.01, 1e-10)

    def test_invalid_inputs(self) -> None:
        """Inconsistent or singular specifications are refused."""
        m = polynomial_model(1)
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(
                m, [1, 2, 3], [1, 2], [0, 1], u_x=[1] * 3, u_y=[1] * 3
            )
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(m, [1, 2, 3], [1, 2, 3], [0, 1], u_x=[1] * 3)
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(
                m, [1, 2, 3], [1, 2, 3], [0, 1], u_x=[1] * 3, u_y=[0.0] * 3
            )
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(
                m,
                [1, 2, 3],
                [1, 2, 3],
                [0, 1],
                u_x=[1] * 3,
                u_y=[1] * 3,
                correlation=1.0,
            )
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(
                m,
                [1, 2, 3],
                [1, 2, 3],
                [0, 1],
                u_x=[1] * 3,
                u_y=[1] * 3,
                covariance=[[[1, 0], [0, 1]]] * 3,
            )
        with self.assertRaises(ValueError):
            orthogonal_distance_regression(m, [1], [1], [0, 1], u_x=[1], u_y=[1])
        with self.assertRaises(ValueError):
            polynomial_model(0)
        with self.assertRaises(ValueError):  # identical references, no slope
            orthogonal_distance_regression(
                m, [1, 1, 1], [1, 2, 3], [0, 1], u_x=[0.0] * 3, u_y=[1] * 3
            )


def make_channels() -> tuple[list[float], list[float], list[float]]:
    """Return a reference grid and two channels' readings.

    Returns:
        ``(x, z1, z2)``.

    References:
        [EQ-MEAS-CAL-021]. No mathematical equation is evaluated.

    """
    x = [float(v) for v in range(8)]
    z1 = [1.02 + 2.0 * v + 0.03 * (-1) ** int(v) for v in x]
    z2 = [-0.5 + 0.7 * v + 0.02 * (-1) ** (int(v) // 2) for v in x]
    return x, z1, z2


class TestMultichannel(StoredValueMixin):
    """Joint calibration against shared standards [EQ-MEAS-CAL-021], [EQ-MEAS-CAL-022].

    References:
        [EQ-MEAS-CAL-021], [EQ-MEAS-CAL-022].

    """

    def test_exact_references_give_independent_wls_channels(self) -> None:
        """Exact standards: each channel is its own WLS fit, cross terms vanish."""
        x, z1, z2 = make_channels()
        s1, s2 = [0.05 + 0.01 * (i % 3) for i in range(8)], 0.04
        fit = multichannel_line_fit(x, [z1, z2], [s1, s2])
        for k, (z, s) in enumerate(((z1, s1), (z2, [s2] * 8))):
            slope, intercept, cov = wls_line(x, z, s)
            self.assertRel(fit.slopes[k], slope, 1e-11)
            self.assertRel(fit.intercepts[k], intercept, 1e-11)
            self.assertRel(fit.covariance[2 * k][2 * k], cov[0][0], 1e-10)
            self.assertRel(fit.covariance[2 * k + 1][2 * k + 1], cov[1][1], 1e-10)
        cross = fit.block("ch1", "ch2")
        self.assertTrue(all(abs(v) < 1e-14 for row in cross for v in row))
        self.assertEqual(fit.dof, 16 - 4)

    def test_missing_readings_match_the_subset_fit(self) -> None:
        """A channel with missing readings equals WLS on the readings it has."""
        x, z1, z2 = make_channels()
        z2m: list[float | None] = list(z2)
        z2m[1] = z2m[5] = None
        fit = multichannel_line_fit(x, [z1, z2m], [0.05, 0.04])
        keep = [i for i in range(8) if i not in (1, 5)]
        slope, intercept, cov = wls_line(
            [x[i] for i in keep], [z2[i] for i in keep], [0.04] * 6
        )
        self.assertRel(fit.slopes[1], slope, 1e-11)
        self.assertRel(fit.intercepts[1], intercept, 1e-11)
        self.assertRel(fit.covariance[3][3], cov[1][1], 1e-10)
        self.assertEqual(fit.dof, 8 + 6 - 4)

    def test_single_channel_equals_york(self) -> None:
        """One channel with independent reference errors is the York solution."""
        x, z1, _ = make_channels()
        ux = [0.10, 0.15, 0.10, 0.12, 0.2, 0.1, 0.1, 0.15]
        fit = multichannel_line_fit(x, [z1], [0.05], u_reference=ux)
        ref = york_line(x, z1, ux, [0.05] * 8)
        assert ref.covariance is not None
        self.assertRel(fit.slopes[0], ref.slope, 1e-9)
        self.assertRel(fit.intercepts[0], ref.intercept, 1e-9)
        self.assertRel(fit.objective, ref.objective, 1e-9)
        self.assertRel(fit.covariance[0][0], ref.covariance[0][0], 1e-8)
        self.assertRel(fit.covariance[1][1], ref.covariance[1][1], 1e-8)
        self.assertRel(fit.covariance[0][1], ref.covariance[0][1], 1e-8)

    def test_dense_diagonal_covariance_equals_u_reference(self) -> None:
        """A dense but diagonal Sx gives the same fit as u_reference."""
        x, z1, z2 = make_channels()
        u = [0.1, 0.2, 0.1, 0.15, 0.1, 0.1, 0.3, 0.1]
        a = multichannel_line_fit(x, [z1, z2], [0.05, 0.04], u_reference=u)
        sx = [[u[i] ** 2 if i == j else 0.0 for j in range(8)] for i in range(8)]
        b = multichannel_line_fit(x, [z1, z2], [0.05, 0.04], reference_covariance=sx)
        for p, q in zip(a.slopes + a.intercepts, b.slopes + b.intercepts, strict=True):
            self.assertRel(p, q, 1e-10)
        self.assertRel(a.covariance[0][2], b.covariance[0][2], 1e-8)
        # Independent reference errors still correlate the channels' slopes.
        self.assertGreater(abs(a.covariance[0][2]), 1e-6)

    def test_shared_offset_noise_free_covariance_is_effective_variance(self) -> None:
        """Shared offset: cov = (X' W X)^-1 with W the inverse of S + A Sx A'."""
        x = [float(v) for v in range(6)]
        a_true, b_true = (2.0, 0.7), (1.0, -0.5)
        z = [[a * v + b for v in x] for a, b in zip(a_true, b_true, strict=True)]
        s, uc = (0.05, 0.08), 0.3
        sx = [[uc * uc] * 6 for _ in range(6)]
        fit = multichannel_line_fit(x, z, list(s), reference_covariance=sx)
        for k in range(2):
            self.assertRel(fit.slopes[k], a_true[k], 1e-9)
            self.assertAlmostEqual(fit.intercepts[k], b_true[k], places=9)
        # Omega over the 12 readings (channel-major) and design X.
        n = 12
        omega = tuple(
            tuple(
                (s[i // 6] ** 2 if i == j else 0.0)
                + a_true[i // 6] * a_true[j // 6] * sx[i % 6][j % 6]
                for j in range(n)
            )
            for i in range(n)
        )
        cols = []
        for k in range(2):
            cols.append([x[i % 6] if i // 6 == k else 0.0 for i in range(n)])
            cols.append([1.0 if i // 6 == k else 0.0 for i in range(n)])
        w = inverse_spd(omega)
        info = tuple(
            tuple(
                math.fsum(
                    cols[p][i] * w[i][j] * cols[q][j]
                    for i in range(n)
                    for j in range(n)
                )
                for q in range(4)
            )
            for p in range(4)
        )
        expected = inverse_spd(info)
        for p in range(4):
            for q in range(4):
                self.assertLessEqual(
                    abs(fit.covariance[p][q] - expected[p][q]),
                    1e-8 * abs(expected[p][p] * expected[q][q]) ** 0.5 + 1e-14,
                )
        # The shared offset correlates the two intercepts.
        self.assertGreater(fit.covariance[1][3], 0.9 * a_true[0] * a_true[1] * uc * uc)

    def test_monte_carlo_cross_covariance_within_mcse(self) -> None:
        """Seeded simulation: intercept covariances agree with the model."""
        rng = random.Random(12345)
        k_ch, m = 2, 8
        xi = [float(v) for v in range(m)]
        a_true, b_true = (2.0, 0.7), (1.0, -0.5)
        uc, ui, s, reps = 0.3, 0.1, 0.1, 300
        sx = [
            [uc * uc + (ui * ui if i == j else 0.0) for j in range(m)] for i in range(m)
        ]
        factor = cholesky_semidefinite(tuple(tuple(r) for r in sx))
        b1: list[float] = []
        b2: list[float] = []
        model_v1 = model_c = 0.0
        for _ in range(reps):
            g = [rng.gauss(0.0, 1.0) for _ in range(m)]
            delta = [math.fsum(factor[i][j] * g[j] for j in range(m)) for i in range(m)]
            x = [xi[i] + delta[i] for i in range(m)]
            z = [
                [a_true[k] * xi[j] + b_true[k] + rng.gauss(0.0, s) for j in range(m)]
                for k in range(k_ch)
            ]
            fit = multichannel_line_fit(x, z, [s, s], reference_covariance=sx)
            b1.append(fit.intercepts[0])
            b2.append(fit.intercepts[1])
            model_v1 += fit.covariance[1][1] / reps
            model_c += fit.covariance[1][3] / reps
        m1, m2 = math.fsum(b1) / reps, math.fsum(b2) / reps
        v1 = math.fsum((v - m1) ** 2 for v in b1) / (reps - 1)
        v2 = math.fsum((v - m2) ** 2 for v in b2) / (reps - 1)
        c12 = math.fsum((u - m1) * (v - m2) for u, v in zip(b1, b2, strict=True)) / (
            reps - 1
        )
        self.assertLess(abs(v1 - model_v1), 4.0 * v1 * math.sqrt(2.0 / (reps - 1)))
        self.assertLess(
            abs(c12 - model_c), 4.0 * math.sqrt((v1 * v2 + c12 * c12) / (reps - 1))
        )

    def test_fx_05_inverse_through_a_channel(self) -> None:
        """FX-05-INVERSE: x = 3, u = 0.1368393218, gradient (0.5, -0.5, -1.5)."""
        cov = ((0.01, -0.004), (-0.004, 0.0064))
        full = (
            (0.01, -0.004, 0.0, 0.0),
            (-0.004, 0.0064, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        fit = MultichannelCalibrationFit(
            ("A", "B"), (2.0, 1.0), (1.0, 0.0), full, None, (), 0.0, 0, 0, True, "", 0
        )
        self.assertEqual(fit.block("A"), cov)
        res = multichannel_inverse_prediction(fit, "A", 7.0, 0.05)
        self.assertEqual(res.x, 3.0)
        self.assertStored(res.u_first_order, "0.1368393218")
        self.assertEqual(res.gradient, (0.5, -0.5, -1.5))
        mc = multichannel_inverse_prediction(
            fit, "A", 7.0, 0.05, monte_carlo_draws=40000, seed=2026
        )
        assert mc.u_monte_carlo is not None
        assert mc.monte_carlo_standard_error is not None
        self.assertLess(
            abs(mc.u_monte_carlo - 0.13824), 4.0 * mc.monte_carlo_standard_error
        )
        with self.assertRaises(KeyError):
            multichannel_inverse_prediction(fit, "C", 7.0, 0.05)

    def test_joint_inverse_covariance_carries_shared_reference_terms(self) -> None:
        """Two channels: gradient sandwich recomputed here, diagonal as one channel."""
        x, z1, z2 = make_channels()
        fit = multichannel_line_fit(
            x, [z1, z2], [0.05, 0.04], reference_covariance=[[0.09] * 8] * 8
        )
        ind = {"ch1": (7.0, 0.05), "ch2": (3.0, 0.04)}
        joint = joint_inverse_prediction(fit, ind)
        a1, b1, a2, b2 = (
            fit.slopes[0],
            fit.intercepts[0],
            fit.slopes[1],
            fit.intercepts[1],
        )
        g1 = (-(7.0 - b1) / a1**2, -1.0 / a1)
        g2 = (-(3.0 - b2) / a2**2, -1.0 / a2)
        cov = fit.covariance
        cross = math.fsum(
            g1[r] * cov[r][2 + s] * g2[s] for r in range(2) for s in range(2)
        )
        self.assertRel(joint.covariance[0][1], cross, 1e-12)
        self.assertRel(joint.covariance[1][0], cross, 1e-12)
        self.assertRel(joint.x[0], (7.0 - b1) / a1, 1e-14)
        single = multichannel_inverse_prediction(fit, "ch1", 7.0, 0.05)
        self.assertRel(joint.u_x[0], single.u_first_order, 1e-12)
        # The shared offset makes the two predictions positively covary less
        # than independence would suggest: the cross term is not zero.
        self.assertGreater(abs(cross), 1e-9)

    def test_invalid_inputs(self) -> None:
        """Malformed channel specifications are refused."""
        x, z1, z2 = make_channels()
        with self.assertRaises(ValueError):
            multichannel_line_fit(x, [z1, z2[:-1]], [0.05, 0.04])
        with self.assertRaises(ValueError):
            multichannel_line_fit(x, [z1], [0.0])
        with self.assertRaises(ValueError):
            multichannel_line_fit(
                x,
                [z1],
                [0.05],
                u_reference=[0.1] * 8,
                reference_covariance=[[0.0] * 8] * 8,
            )
        with self.assertRaises(ValueError):
            multichannel_line_fit(x, [z1, z2], [0.05, 0.04], channels=["a", "a"])
        with self.assertRaises(ValueError):
            multichannel_line_fit(x, [[1.0] + [None] * 7], [0.05])
        sx = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        sx[0][0] = -1.0
        with self.assertRaises(ValueError):
            multichannel_line_fit(x, [z1], [0.05], reference_covariance=sx)


class TestChainAdapter(StoredValueMixin):
    """Calibration of a chain's response stage [EQ-MEAS-CAL-023]."""

    def chain(self) -> MeasurementChain:
        """Return a chain with a nominal affine response and noise.

        Returns:
            The chain.

        References:
            [EQ-MEAS-CAL-023]. No mathematical equation is evaluated.

        """
        return MeasurementChain(
            [ResponseStage(AffineResponse(1.0, 0.0)), NoiseStage(WhiteNoise(0.01))]
        )

    def test_fx_05_gum_h3_through_the_adapter(self) -> None:
        """FX-05-GUM-H3: y1, y2, their uncertainties and correlation, scaled."""
        t = [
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
        b = [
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
        q = [v - 20.0 for v in t]
        res = calibrate_chain_response(
            self.chain(), q, b, [0.0] * 11, [1.0] * 11, scaled=True
        )
        self.assertEqual(res.convention, "scaled")
        self.assertStored(res.coefficients[0], "-0.171204")
        self.assertStored(res.coefficients[1], "0.0021827")
        self.assertStored(math.sqrt(res.covariance[0][0]), "0.002878")
        self.assertStored(math.sqrt(res.covariance[1][1]), "0.0006679")
        corr = res.covariance[0][1] / math.sqrt(
            res.covariance[0][0] * res.covariance[1][1]
        )
        self.assertStored(corr, "-0.9304")
        self.assertStored(math.sqrt(res.fit.objective / res.fit.dof), "0.003498")
        self.assertEqual(res.fit.dof, 9)

    def test_new_chain_uses_fitted_response_and_records_covariance(self) -> None:
        """The original chain is unchanged; the new one records the covariance."""
        chain = self.chain()
        q = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        r = [0.52, 2.55, 4.47, 6.52, 8.55, 10.45]
        res = calibrate_chain_response(chain, q, r, [0.02] * 6, [0.05] * 6)
        stage = res.chain.stages[0]
        self.assertIsInstance(stage, CalibratedResponseStage)
        assert isinstance(stage, CalibratedResponseStage)
        self.assertIsInstance(stage.response, AffineResponse)
        assert isinstance(stage.response, AffineResponse)
        self.assertEqual(stage.response.gain, res.fit.beta[1])
        self.assertEqual(stage.response.offset, res.fit.beta[0])
        self.assertEqual(stage.response.valid_range, (0.0, 5.0))
        self.assertEqual(stage.coefficient_covariance, res.covariance)
        self.assertEqual(res.covariance, res.fit.covariance)
        self.assertEqual(res.chain.stage_names, chain.stage_names)
        self.assertIs(res.chain.stages[1], chain.stages[1])
        orig = chain.stages[0]
        assert isinstance(orig, ResponseStage)
        self.assertIsNot(res.chain.stages[0], orig)
        self.assertEqual(orig.response, AffineResponse(1.0, 0.0))
        latent = res.chain.predict_latent([2.5])
        self.assertRel(latent[0], res.fit.predict(2.5), 1e-14)
        slope, warn = stage.derivative(7.0)
        self.assertEqual(slope, res.fit.beta[1])
        self.assertIsNotNone(warn)

    def test_quadratic_response_is_polynomial(self) -> None:
        """A degree of 2 gives a PolynomialResponse with three coefficients."""
        q = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        r = [0.1, 1.2, 4.1, 9.3, 15.8, 25.1, 36.0]
        res = calibrate_chain_response(
            self.chain(), q, r, [0.05] * 7, [0.1] * 7, degree=2, valid_range=(0.0, 6.0)
        )
        stage = res.chain.stages[0]
        assert isinstance(stage, CalibratedResponseStage)
        self.assertIsInstance(stage.response, PolynomialResponse)
        assert isinstance(stage.response, PolynomialResponse)
        self.assertEqual(len(stage.response.coefficients), 3)
        self.assertEqual(len(res.covariance), 3)
        self.assertEqual(stage.response.valid_range, (0.0, 6.0))

    def test_refuses_chain_without_unique_response(self) -> None:
        """No response stage, or two without an index, is an error."""
        q = [0.0, 1.0, 2.0, 3.0]
        r = [0.0, 1.1, 1.9, 3.1]
        only_noise = MeasurementChain([NoiseStage(WhiteNoise(0.1))])
        with self.assertRaises(ValueError):
            calibrate_chain_response(only_noise, q, r, [0.1] * 4, [0.1] * 4)
        two = MeasurementChain(
            [ResponseStage(AffineResponse(1.0)), ResponseStage(AffineResponse(2.0))]
        )
        with self.assertRaises(ValueError):
            calibrate_chain_response(two, q, r, [0.1] * 4, [0.1] * 4)
        res = calibrate_chain_response(two, q, r, [0.1] * 4, [0.1] * 4, stage_index=1)
        self.assertEqual(res.stage_index, 1)
        with self.assertRaises(ValueError):
            calibrate_chain_response(two, q, r, [0.1] * 4, [0.1] * 4, stage_index=5)


if __name__ == "__main__":
    unittest.main()
