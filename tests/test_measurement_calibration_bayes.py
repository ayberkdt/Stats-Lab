"""Tests for the structural line, calibration estimators and dark uncertainty.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the fixture
ID in the test name: FX-05-DEMING (straight-line data and the Deming slope),
FX-05-GUM-H3 (a calibration data set with stored coefficients) and
FX-05-STRD-NORRIS (certified coefficients, used as the declared true
parameters of a coverage study). Closed forms are recomputed here at relative
1e-12; stored values are compared within half a unit of their last digit;
Monte Carlo is only an independent check within a few standard errors, with a
fixed seed.

References:
    [EQ-MEAS-CAL-024], [EQ-MEAS-CAL-025], [EQ-MEAS-CAL-026],
    [EQ-MEAS-CAL-027], [EQ-MEAS-CAL-028], [EQ-MEAS-CAL-029],
    [REF-FULLER-1987], [REF-HOADLEY-1970].

"""

from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from uncertis.measurement import (
    InversePrior,
    bayesian_inverse_prediction,
    calibration_coverage_study,
    compare_inverse_estimators,
    dark_uncertainty_fit,
    dark_uncertainty_posterior,
    dark_uncertainty_prior_sensitivity,
    deming_line,
    estimator_error_study,
    inverse_prediction,
    ols_line,
    structural_line_fit,
)

STRD = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "external"
    / "strd"
)

# FX-05-DEMING inputs
DEMING_X = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
DEMING_Y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]

# FX-05-GUM-H3 inputs
H3_T = [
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
H3_B = [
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


def read_norris() -> tuple[list[float], list[float]]:
    """Read the ``(x, y)`` data block of the NIST StRD Norris file.

    Returns:
        ``(x, y)`` with ``x`` the reference and ``y`` the indication.

    References:
        [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

    """
    lines = (STRD / "Norris.dat").read_text(encoding="ascii").splitlines()
    start = max(i for i, line in enumerate(lines) if line.strip().startswith("Data:"))
    rows = [
        list(map(float, line.split())) for line in lines[start + 1 :] if line.strip()
    ]
    return [r[1] for r in rows], [r[0] for r in rows]


def sums(x: list[float], z: list[float]) -> tuple[float, float, float, float, float]:
    """Return means and centred sums, recomputed independently of the library.

    Args:
        x: Reference values.
        z: Indications.

    Returns:
        ``(mean_x, mean_z, Sxx, Szz, Sxz)``.

    References:
        [EQ-MEAS-CAL-024]. No other equation is evaluated.

    """
    n = len(x)
    mx, mz = sum(x) / n, sum(z) / n
    return (
        mx,
        mz,
        sum((v - mx) ** 2 for v in x),
        sum((v - mz) ** 2 for v in z),
        sum((a - mx) * (b - mz) for a, b in zip(x, z, strict=True)),
    )


def pair_loglik(
    n: int, sxx: float, szz: float, sxz: float, a: float, s: float, vx: float, vz: float
) -> float:
    """Return the bivariate normal log likelihood at the sample means.

    Args:
        n: Number of points.
        sxx: Centred ``Sxx``.
        szz: Centred ``Szz``.
        sxz: Centred ``Sxz``.
        a: Slope.
        s: Variance of the true values.
        vx: Variance of the reference error.
        vz: Variance of the indication error.

    Returns:
        The log likelihood of ``n`` pairs, written out from the density.

    References:
        [EQ-MEAS-CAL-024].

    """
    c11, c12, c22 = s + vx, a * s, a * a * s + vz
    det = c11 * c22 - c12 * c12
    quad = (c22 * sxx - 2 * c12 * sxz + c11 * szz) / det
    return -n * math.log(2 * math.pi) - 0.5 * n * math.log(det) - 0.5 * quad


# ------------------------------------------------------ structural line


class StructuralLineTests(StoredValueMixin):
    """Structural errors-in-variables line and its relation to Deming."""

    def test_fx_05_deming_structural_slope_is_the_deming_slope(self) -> None:
        """FX-05-DEMING: lambda = 1 gives slope 0.9730548324, intercept 0.1594268835."""
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=1.0)
        self.assertStored(fit.slope, "0.9730548324")
        self.assertStored(fit.intercept, "0.1594268835")
        self.assertStored(fit.ols_slope, "0.967332451")
        self.assertEqual(fit.model, "known-ratio")
        ref = deming_line(DEMING_X, DEMING_Y, 1.0)
        self.assertAlmostEqual(fit.slope, ref.slope, delta=1e-13)
        self.assertAlmostEqual(fit.functional_slope, ref.slope, delta=1e-13)

    def test_fx_05_deming_moment_equations_are_met_exactly(self) -> None:
        """FX-05-DEMING data: the five moment equations of the ML solution."""
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=1.0)
        mx, mz, sxx, szz, sxz = sums(DEMING_X, DEMING_Y)
        n, a = len(DEMING_X), fit.slope
        self.assertAlmostEqual(fit.mean_true, mx, delta=1e-13)
        self.assertAlmostEqual(fit.intercept, mz - a * mx, delta=1e-13)
        for lhs, rhs in (
            (fit.variance_true + fit.variance_x_error, sxx / n),
            (a * fit.variance_true, sxz / n),
            (a * a * fit.variance_true + fit.variance_z_error, szz / n),
        ):
            self.assertTrue(math.isclose(lhs, rhs, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(
                fit.variance_z_error, 1.0 * fit.variance_x_error, rel_tol=1e-12
            )
        )

    def test_fx_05_deming_functional_variance_is_half_the_structural(self) -> None:
        """FX-05-DEMING data: the functional ML variance is exactly half."""
        for lam in (0.5, 1.0, 3.0):
            fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=lam)
            a, b = fit.slope, fit.intercept
            # functional ML: profile the latent x out, then divide by 2 n
            r = sum(
                (z - a * x - b) ** 2 for x, z in zip(DEMING_X, DEMING_Y, strict=True)
            ) / (lam + a * a)
            n = len(DEMING_X)
            assert fit.functional_variance_x_error is not None
            self.assertTrue(
                math.isclose(
                    fit.functional_variance_x_error, r / (2 * n), rel_tol=1e-12
                )
            )
            self.assertTrue(math.isclose(fit.variance_x_error, r / n, rel_tol=1e-12))

    def test_fx_05_deming_reliability_explains_the_ols_attenuation(self) -> None:
        """FX-05-DEMING data: slope * reliability equals the OLS slope exactly."""
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=1.0)
        self.assertTrue(
            math.isclose(fit.slope * fit.reliability, fit.ols_slope, rel_tol=1e-12)
        )
        self.assertLess(fit.reliability, 1.0)

    def test_fx_05_deming_axis_swap_gives_the_reciprocal_slope(self) -> None:
        """FX-05-DEMING property: swapping axes inverts the slope (ratio 1 / lambda)."""
        fwd = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=2.5)
        swp = structural_line_fit(DEMING_Y, DEMING_X, variance_ratio=1.0 / 2.5)
        self.assertTrue(math.isclose(swp.slope, 1.0 / fwd.slope, rel_tol=1e-12))
        # the two error variances change places
        self.assertTrue(
            math.isclose(swp.variance_x_error, fwd.variance_z_error, rel_tol=1e-12)
        )

    def test_known_variances_slope_equals_deming_for_the_ratio(self) -> None:
        """FX-05-DEMING data: known variances give the Deming slope of their ratio."""
        for ux, uz in ((0.3, 0.3), (0.3, 0.6), (0.5, 0.2)):
            fit = structural_line_fit(DEMING_X, DEMING_Y, u_x=ux, u_z=uz)
            ref = deming_line(DEMING_X, DEMING_Y, (uz / ux) ** 2)
            self.assertTrue(math.isclose(fit.slope, ref.slope, rel_tol=1e-12))
            self.assertEqual(fit.model, "known-variances")
            self.assertAlmostEqual(fit.variance_x_error, ux * ux, delta=1e-15)
            self.assertIsNone(fit.functional_variance_x_error)

    def test_known_variances_ml_is_a_maximum_of_the_likelihood(self) -> None:
        """FX-05-DEMING data: no perturbation of (a, s) raises the likelihood."""
        ux, uz = 0.3, 0.6
        fit = structural_line_fit(DEMING_X, DEMING_Y, u_x=ux, u_z=uz)
        _mx, _mz, sxx, szz, sxz = sums(DEMING_X, DEMING_Y)
        n = len(DEMING_X)
        base = pair_loglik(
            n, sxx, szz, sxz, fit.slope, fit.variance_true, ux * ux, uz * uz
        )
        self.assertTrue(math.isclose(base, fit.log_likelihood, rel_tol=1e-12))
        for da in (-1e-3, 0.0, 1e-3):
            for rel in (-1e-3, 0.0, 1e-3):
                if da == 0.0 and rel == 0.0:
                    continue
                other = pair_loglik(
                    n,
                    sxx,
                    szz,
                    sxz,
                    fit.slope + da,
                    fit.variance_true * (1 + rel),
                    ux * ux,
                    uz * uz,
                )
                self.assertLess(other, base)

    def test_known_ratio_ml_is_a_maximum_of_the_likelihood(self) -> None:
        """FX-05-DEMING data: no perturbation of (a, s, vx) raises the likelihood."""
        lam = 1.0
        fit = structural_line_fit(DEMING_X, DEMING_Y, variance_ratio=lam)
        _mx, _mz, sxx, szz, sxz = sums(DEMING_X, DEMING_Y)
        n = len(DEMING_X)

        def ll(a: float, s: float, vx: float) -> float:
            """Return the log likelihood with ``vz = lam * vx``.

            Args:
                a: Slope.
                s: Variance of the true values.
                vx: Reference error variance.

            Returns:
                The log likelihood.

            References:
                [EQ-MEAS-CAL-024].

            """
            return pair_loglik(n, sxx, szz, sxz, a, s, vx, lam * vx)

        base = ll(fit.slope, fit.variance_true, fit.variance_x_error)
        self.assertTrue(math.isclose(base, fit.log_likelihood, rel_tol=1e-12))
        for da in (-1e-3, 0.0, 1e-3):
            for ds in (-1e-3, 0.0, 1e-3):
                for dv in (-1e-3, 0.0, 1e-3):
                    if da == ds == dv == 0.0:
                        continue
                    other = ll(
                        fit.slope + da,
                        fit.variance_true * (1 + ds),
                        fit.variance_x_error * (1 + dv),
                    )
                    self.assertLess(other, base)

    def test_structural_slope_removes_the_attenuation_of_ols(self) -> None:
        """Monte Carlo check: OLS is attenuated, the structural slope is not."""
        rng = random.Random(20260)
        a_true, vx, vz, s = 1.5, 1.0, 1.0, 4.0
        ols, struct = [], []
        for _ in range(300):
            xi = [rng.gauss(2.0, math.sqrt(s)) for _ in range(40)]
            x = [v + rng.gauss(0.0, math.sqrt(vx)) for v in xi]
            z = [a_true * v + 0.5 + rng.gauss(0.0, math.sqrt(vz)) for v in xi]
            ols.append(ols_line(x, z).slope)
            struct.append(structural_line_fit(x, z, variance_ratio=vz / vx).slope)

        def mean_se(v: list[float]) -> tuple[float, float]:
            """Return the mean and its standard error.

            Args:
                v: Sample.

            Returns:
                ``(mean, se)``.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            m = sum(v) / len(v)
            var = sum((t - m) ** 2 for t in v) / (len(v) - 1)
            return m, math.sqrt(var / len(v))

        m_ols, se_ols = mean_se(ols)
        m_str, se_str = mean_se(struct)
        reliability = s / (s + vx)
        self.assertLess(abs(m_ols - a_true * reliability), 4 * se_ols)
        self.assertLess(abs(m_str - a_true), 4 * se_str + 0.01)
        self.assertGreater(a_true - m_ols, 10 * se_ols)

    def test_unsupported_inputs_raise_value_error(self) -> None:
        """Unsupported inputs are refused, never replaced by a default."""
        x, z = DEMING_X, DEMING_Y
        with self.assertRaises(ValueError):
            structural_line_fit(x, z)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, variance_ratio=1.0, u_x=0.1, u_z=0.1)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, u_x=0.1)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, variance_ratio=0.0)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, variance_ratio=math.inf)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, u_x=0.0, u_z=0.1)
        with self.assertRaises(ValueError):
            structural_line_fit(x[:2], z[:2], variance_ratio=1.0)
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, u_x=5.0, u_z=5.0)  # errors explain all spread
        with self.assertRaises(ValueError):
            structural_line_fit(
                [1.0, 2.0, 3.0, 4.0], [1.0, -1.0, -1.0, 1.0], variance_ratio=1.0
            )
        with self.assertRaises(ValueError):
            structural_line_fit(x, z, variance_ratio=math.nan)


# ----------------------------------------- classical and inverse estimators


class EstimatorTests(unittest.TestCase):
    """The classical and the inverse estimator of an unknown reference value."""

    def test_fx_05_deming_data_classical_matches_inverse_prediction(self) -> None:
        """FX-05-DEMING data: the classical estimate is (z0 - b) / a of the OLS line."""
        z0 = 4.0
        cmp = compare_inverse_estimators(DEMING_X, DEMING_Y, z0)
        fit = ols_line(DEMING_X, DEMING_Y)
        ref = inverse_prediction(
            fit.slope, fit.intercept, fit.covariance or ((0, 0), (0, 0)), z0, 0.0
        )
        self.assertTrue(
            math.isclose(
                cmp.x_classical, (z0 - fit.intercept) / fit.slope, rel_tol=1e-12
            )
        )
        self.assertTrue(math.isclose(cmp.x_classical, ref.x, rel_tol=1e-12))

    def test_fx_05_deming_data_inverse_is_the_regression_of_x_on_z(self) -> None:
        """FX-05-DEMING data: the inverse estimate is c + d z0 of the regression."""
        z0 = 4.0
        cmp = compare_inverse_estimators(DEMING_X, DEMING_Y, z0)
        rev = ols_line(DEMING_Y, DEMING_X)  # x on z
        self.assertTrue(math.isclose(cmp.slope_inverse, rev.slope, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(cmp.intercept_inverse, rev.intercept, rel_tol=1e-12)
        )
        self.assertTrue(
            math.isclose(cmp.x_inverse, rev.slope * z0 + rev.intercept, rel_tol=1e-12)
        )
        self.assertTrue(
            math.isclose(
                cmp.residual_sd_inverse,
                math.sqrt(rev.objective / rev.dof),
                rel_tol=1e-12,
            )
        )

    def test_fx_05_deming_data_shrinkage_identity(self) -> None:
        """FX-05-DEMING data: x_inverse - mean_x = r^2 (x_classical - mean_x)."""
        mx, _mz, sxx, szz, sxz = sums(DEMING_X, DEMING_Y)
        r2 = sxz * sxz / (sxx * szz)
        for z0 in (0.5, 4.0, 9.0):
            cmp = compare_inverse_estimators(DEMING_X, DEMING_Y, z0)
            self.assertTrue(math.isclose(cmp.shrinkage, r2, rel_tol=1e-12))
            self.assertTrue(
                math.isclose(
                    cmp.x_inverse - mx,
                    r2 * (cmp.x_classical - mx),
                    rel_tol=1e-12,
                    abs_tol=1e-13,
                )
            )

    def test_exact_line_makes_both_estimators_equal(self) -> None:
        """Without noise r^2 = 1 and the two estimators coincide."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        z = [1.0 + 2.0 * v for v in x]
        cmp = compare_inverse_estimators(x, z, 5.0)
        self.assertAlmostEqual(cmp.shrinkage, 1.0, delta=1e-14)
        self.assertAlmostEqual(cmp.x_classical, 2.0, delta=1e-13)
        self.assertAlmostEqual(cmp.x_inverse, 2.0, delta=1e-13)

    def test_error_study_shows_inverse_bias_at_the_ends_and_gain_at_the_centre(
        self,
    ) -> None:
        """Seeded study: bias towards the mean at the ends, lower MSE at the centre."""
        design = [float(v) for v in range(8)]
        study = estimator_error_study(
            design, 2.0, 1.0, 3.0, [0.0, 3.5, 7.0], replications=3000, seed=11
        )
        low, mid, high = study.rows
        self.assertGreater(low.bias_inverse, 0.4)
        self.assertLess(high.bias_inverse, -0.4)
        self.assertGreater(abs(low.bias_inverse), 3 * abs(low.bias_classical))
        self.assertGreater(abs(high.bias_inverse), 3 * abs(high.bias_classical))
        gap = mid.mse_classical - mid.mse_inverse
        self.assertGreater(
            gap, 3 * math.hypot(mid.mcse_mse_classical, mid.mcse_mse_inverse)
        )
        self.assertEqual(study.replications, 3000)

    def test_error_study_is_reproducible_for_a_seed(self) -> None:
        """The same seed gives identical rows; another seed does not."""
        design = [0.0, 1.0, 2.0, 3.0, 4.0]
        first = estimator_error_study(
            design, 1.0, 0.0, 0.3, [2.0], replications=50, seed=5
        )
        again = estimator_error_study(
            design, 1.0, 0.0, 0.3, [2.0], replications=50, seed=5
        )
        other = estimator_error_study(
            design, 1.0, 0.0, 0.3, [2.0], replications=50, seed=6
        )
        self.assertEqual(first, again)
        self.assertNotEqual(first.rows, other.rows)

    def test_unsupported_inputs_raise_value_error(self) -> None:
        """Constant indications, zero covariance and bad study inputs are refused."""
        with self.assertRaises(ValueError):
            compare_inverse_estimators([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], 1.0)
        with self.assertRaises(ValueError):
            compare_inverse_estimators(
                [0.0, 1.0, 2.0, 3.0], [1.0, -1.0, -1.0, 1.0], 1.0
            )
        with self.assertRaises(ValueError):
            compare_inverse_estimators([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], 1.0)
        with self.assertRaises(ValueError):
            estimator_error_study([0.0, 1.0, 2.0], 0.0, 0.0, 1.0, [1.0], seed=1)
        with self.assertRaises(ValueError):
            estimator_error_study([0.0, 1.0, 2.0], 1.0, 0.0, 1.0, [], seed=1)
        with self.assertRaises(ValueError):
            estimator_error_study(
                [0.0, 1.0, 2.0], 1.0, 0.0, 1.0, [1.0], replications=3, seed=1
            )


# --------------------------------------------------- Bayesian estimator


def brute_force_marginal(
    x: list[float], z: list[float], z0: float, m: int, x0: float
) -> float:
    """Integrate ``RSS_w(a, b)^(-(n + 1) / 2)`` over ``(a, b)`` on a grid.

    The scale ``s`` is integrated out analytically; this is the
    ``x0``-dependent factor of the joint posterior, computed here without the
    sums used in the library.

    Args:
        x: Calibration references.
        z: Calibration indications.
        z0: New indication.
        m: Number of readings averaged in ``z0``.
        x0: Candidate reference value.

    Returns:
        The two-dimensional trapezoid integral.

    References:
        [EQ-MEAS-CAL-026].

    """
    n = len(x)
    xs, zs = list(x) + [x0], list(z) + [z0]
    w = [1.0] * n + [float(m)]
    sw = sum(w)
    xb = sum(a * b for a, b in zip(w, xs, strict=True)) / sw
    zb = sum(a * b for a, b in zip(w, zs, strict=True)) / sw
    sxx = sum(a * (b - xb) ** 2 for a, b in zip(w, xs, strict=True))
    sxz = sum(a * (b - xb) * (c - zb) for a, b, c in zip(w, xs, zs, strict=True))
    a_hat = sxz / sxx
    b_hat = zb - a_hat * xb
    rss0 = sum(
        a * (c - a_hat * b - b_hat) ** 2 for a, b, c in zip(w, xs, zs, strict=True)
    )
    s2 = rss0 / (n - 1)
    sa, sb = math.sqrt(s2 / sxx), math.sqrt(s2 / sw)
    k = 161
    span = 14.0
    total = 0.0
    for i in range(k):
        a = a_hat + sa * span * (2 * i / (k - 1) - 1)
        for j in range(k):
            # intercept at the weighted mean of x: uncorrelated with the slope
            c = zb + sb * span * (2 * j / (k - 1) - 1)
            rss = sum(
                wi * (zi - c - a * (xi - xb)) ** 2
                for wi, xi, zi in zip(w, xs, zs, strict=True)
            )
            total += rss ** (-(n + 1) / 2)
    return total * sa * sb * (2 * span / (k - 1)) ** 2


class BayesianInverseTests(unittest.TestCase):
    """Posterior of an unknown reference value on a grid."""

    def test_fx_05_deming_data_posterior_ratio_matches_brute_force_marginal(
        self,
    ) -> None:
        """FX-05-DEMING data: density ratios equal the (a, b) quadrature ratios."""
        z0, m = 4.0, 2
        post = bayesian_inverse_prediction(
            DEMING_X,
            DEMING_Y,
            z0,
            InversePrior.uniform(0.0, 10.0),
            new_replicates=m,
            grid_size=1001,
        )
        step = 10.0 / 1000
        ref_x = 3.0
        base = brute_force_marginal(DEMING_X, DEMING_Y, z0, m, ref_x)
        for x0 in (2.0, 4.0, 5.5):
            ratio_bf = brute_force_marginal(DEMING_X, DEMING_Y, z0, m, x0) / base
            i, j = round(x0 / step), round(ref_x / step)
            ratio_post = post.density[i] / post.density[j]
            self.assertTrue(
                math.isclose(ratio_post, ratio_bf, rel_tol=1e-8), msg=f"{x0}"
            )

    def test_density_is_normalised_and_summaries_are_consistent(self) -> None:
        """FX-05-DEMING data: unit area, ordered limits, mean near classical."""
        post = bayesian_inverse_prediction(
            DEMING_X, DEMING_Y, 4.0, InversePrior.uniform(0.0, 10.0)
        )
        area = sum(
            0.5
            * (post.grid[i + 1] - post.grid[i])
            * (post.density[i] + post.density[i + 1])
            for i in range(len(post.grid) - 1)
        )
        self.assertAlmostEqual(area, 1.0, delta=1e-12)
        self.assertLess(post.lower, post.median)
        self.assertLess(post.median, post.upper)
        self.assertLess(post.lower, post.x_classical)
        self.assertLess(post.x_classical, post.upper)
        self.assertLess(abs(post.mean - post.x_classical), 0.02)
        self.assertLess(post.edge_density_ratio, 1e-3)
        self.assertEqual(post.dof, 6)
        self.assertEqual(post.prior, "uniform on [0, 10]")

    def test_grid_refinement_converges(self) -> None:
        """FX-05-DEMING data: the mean and sd agree between 2001 and 8001 points."""
        prior = InversePrior.uniform(0.0, 10.0)
        coarse = bayesian_inverse_prediction(
            DEMING_X, DEMING_Y, 4.0, prior, grid_size=2001
        )
        fine = bayesian_inverse_prediction(
            DEMING_X, DEMING_Y, 4.0, prior, grid_size=8001
        )
        self.assertTrue(math.isclose(coarse.mean, fine.mean, rel_tol=1e-6))
        self.assertTrue(math.isclose(coarse.sd, fine.sd, rel_tol=1e-6))

    def test_fx_05_strd_norris_diffuse_prior_reproduces_the_classical_result(
        self,
    ) -> None:
        """FX-05-STRD-NORRIS: mean = classical x, sd = u * sqrt(nu / (nu - 2))."""
        x, z = read_norris()
        fit = ols_line(x, z)
        s = math.sqrt(fit.objective / fit.dof)
        z0 = fit.slope * (sum(x) / len(x)) + fit.intercept
        first = inverse_prediction(
            fit.slope, fit.intercept, fit.covariance or ((0, 0), (0, 0)), z0, s
        )
        post = bayesian_inverse_prediction(
            x, z, z0, InversePrior.uniform(min(x) - 100.0, max(x) + 100.0)
        )
        self.assertTrue(math.isclose(post.mean, first.x, rel_tol=1e-6))
        nu = fit.dof
        self.assertTrue(
            math.isclose(
                post.sd, first.u_first_order * math.sqrt(nu / (nu - 2)), rel_tol=1e-3
            )
        )

    def test_informative_prior_pulls_the_posterior_and_narrows_it(self) -> None:
        """FX-05-DEMING data: a normal prior pulls the mean and shrinks the sd."""
        flat = bayesian_inverse_prediction(
            DEMING_X, DEMING_Y, 4.0, InversePrior.uniform(-20.0, 30.0)
        )
        tight = bayesian_inverse_prediction(
            DEMING_X, DEMING_Y, 4.0, InversePrior.normal(5.0, 0.3)
        )
        self.assertGreater(tight.mean, flat.mean)
        self.assertLess(tight.mean, 5.0)
        self.assertLess(tight.sd, flat.sd)
        self.assertLess(tight.sd, 0.3)

    def test_credible_interval_has_near_nominal_frequentist_coverage(self) -> None:
        """Seeded check: the 95 % credible interval covers about 95 % of the time."""
        rng = random.Random(77)
        design = [float(v) for v in range(8)]
        prior = InversePrior.uniform(-10.0, 20.0)
        hits, reps = 0, 300
        for _ in range(reps):
            zs = [1.0 + 2.0 * v + rng.gauss(0.0, 0.8) for v in design]
            z0 = 1.0 + 2.0 * 3.0 + rng.gauss(0.0, 0.8)
            post = bayesian_inverse_prediction(design, zs, z0, prior, grid_size=801)
            hits += post.lower <= 3.0 <= post.upper
        p = hits / reps
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(p - 0.95), 4 * mcse + 0.02, msg=str(p))

    def test_unsupported_inputs_raise_value_error(self) -> None:
        """Improper priors, ranges for a uniform prior and exact lines are refused."""
        uni = InversePrior.uniform(0.0, 10.0)
        with self.assertRaises(ValueError):
            InversePrior("flat", 0.0, 1.0)
        with self.assertRaises(ValueError):
            InversePrior.uniform(1.0, 1.0)
        with self.assertRaises(ValueError):
            InversePrior.normal(0.0, 0.0)
        with self.assertRaises(TypeError):
            bayesian_inverse_prediction(DEMING_X, DEMING_Y, 4.0, (0.0, 10.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(
                DEMING_X, DEMING_Y, 4.0, uni, grid_range=(0.0, 5.0)
            )
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(DEMING_X, DEMING_Y, 4.0, uni, level=1.0)
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(DEMING_X, DEMING_Y, 4.0, uni, grid_size=50)
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(DEMING_X, DEMING_Y, 4.0, uni, new_replicates=0)
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(
                [0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0], 4.0, uni
            )
        with self.assertRaises(ValueError):
            bayesian_inverse_prediction(
                DEMING_X,
                DEMING_Y,
                4.0,
                InversePrior.normal(4.0, 1.0),
                grid_range=(5.0, 1.0),
            )


# ------------------------------------------------------ dark uncertainty


def weighted_criterion(
    x: list[float], z: list[float], u: list[float], tau2: float, restricted: bool
) -> float:
    """Return the profile criterion with the normal equations, independently.

    Args:
        x: Reference values.
        z: Indications.
        u: Stated standard uncertainties.
        tau2: Dark variance.
        restricted: Whether to use the REML criterion.

    Returns:
        The log likelihood of the weighted line, with the REML term if asked.

    References:
        [EQ-MEAS-CAL-027].

    """
    n = len(x)
    var = [ui * ui + tau2 for ui in u]
    w = [1.0 / v for v in var]
    s0 = sum(w)
    s1 = sum(wi * xi for wi, xi in zip(w, x, strict=True))
    s2 = sum(wi * xi * xi for wi, xi in zip(w, x, strict=True))
    t0 = sum(wi * zi for wi, zi in zip(w, z, strict=True))
    t1 = sum(wi * xi * zi for wi, xi, zi in zip(w, x, z, strict=True))
    det = s0 * s2 - s1 * s1
    a = (s0 * t1 - s1 * t0) / det
    b = (s2 * t0 - s1 * t1) / det
    chi2 = sum(wi * (zi - a * xi - b) ** 2 for wi, xi, zi in zip(w, x, z, strict=True))
    value = -0.5 * sum(math.log(v) for v in var) - 0.5 * chi2
    if restricted:
        return value - 0.5 * math.log(det) - 0.5 * (n - 2) * math.log(2 * math.pi)
    return value - 0.5 * n * math.log(2 * math.pi)


class DarkUncertaintyTests(StoredValueMixin):
    """Dark variance estimated jointly with the line, reported separately."""

    def test_fx_05_gum_h3_residual_scale_is_the_stored_value(self) -> None:
        """FX-05-GUM-H3: the OLS residual standard deviation is 0.003498."""
        fit = ols_line(H3_T, H3_B)
        self.assertStored(math.sqrt(fit.objective / fit.dof), "0.003498")

    def test_fx_05_gum_h3_equal_uncertainties_give_closed_form_ml_and_reml(
        self,
    ) -> None:
        """FX-05-GUM-H3, u = 0.002: tau^2 = RSS/n - u^2 (ML), RSS/(n-2) - u^2."""
        u = 0.002
        rss = ols_line(H3_T, H3_B).objective
        n = len(H3_T)
        ml = dark_uncertainty_fit(H3_T, H3_B, u, method="ml")
        reml = dark_uncertainty_fit(H3_T, H3_B, u, method="reml")
        self.assertTrue(math.isclose(ml.tau**2, rss / n - u * u, rel_tol=1e-9))
        self.assertTrue(math.isclose(reml.tau**2, rss / (n - 2) - u * u, rel_tol=1e-9))
        self.assertFalse(ml.at_boundary)
        self.assertGreater(reml.tau, ml.tau)
        # equal weights: the line is the OLS line and both fits agree on it
        ols = ols_line(H3_T, H3_B)
        self.assertTrue(math.isclose(ml.slope, ols.slope, rel_tol=1e-10))
        self.assertTrue(math.isclose(ml.intercept, ols.intercept, rel_tol=1e-10))

    def test_fx_05_gum_h3_covariance_is_reported_with_and_without_the_dark_term(
        self,
    ) -> None:
        """FX-05-GUM-H3 data: (X' W X)^-1 for both weights, dark one larger."""
        u = 0.002
        fit = dark_uncertainty_fit(H3_T, H3_B, u)
        n = len(H3_T)
        xbar = sum(H3_T) / n
        sxx = sum((v - xbar) ** 2 for v in H3_T)
        var_dark = u * u + fit.tau**2
        self.assertTrue(
            math.isclose(fit.covariance[0][0], var_dark / sxx, rel_tol=1e-9)
        )
        self.assertTrue(
            math.isclose(
                fit.covariance[1][1], var_dark * (1 / n + xbar**2 / sxx), rel_tol=1e-9
            )
        )
        self.assertTrue(
            math.isclose(fit.covariance_stated[0][0], u * u / sxx, rel_tol=1e-12)
        )
        self.assertTrue(
            math.isclose(
                fit.covariance_stated[0][1], -xbar * u * u / sxx, rel_tol=1e-12
            )
        )
        self.assertGreater(fit.u_slope, fit.u_slope_stated)
        self.assertTrue(
            math.isclose(
                fit.chi_square_stated,
                ols_line(H3_T, H3_B).objective / (u * u),
                rel_tol=1e-12,
            )
        )
        self.assertEqual(fit.dof, 9)

    def test_fx_05_gum_h3_data_consistent_with_stated_values_give_no_dark_term(
        self,
    ) -> None:
        """FX-05-GUM-H3 data, u = 0.01 > s: tau = 0, nothing is inflated."""
        fit = dark_uncertainty_fit(H3_T, H3_B, 0.01)
        self.assertTrue(fit.at_boundary)
        self.assertEqual(fit.tau, 0.0)
        self.assertEqual(fit.lr_statistic, 0.0)
        self.assertEqual(fit.covariance, fit.covariance_stated)
        self.assertEqual(fit.slope, fit.slope_stated)

    def test_unequal_uncertainties_estimate_is_the_maximum_of_the_criterion(
        self,
    ) -> None:
        """FX-05-GUM-H3 data, graded u: the estimate maximises the criterion."""
        u = [0.001 + 0.0004 * i for i in range(len(H3_T))]
        for method in ("ml", "reml"):
            fit = dark_uncertainty_fit(H3_T, H3_B, u, method=method)
            restricted = method == "reml"
            t2 = fit.tau**2
            self.assertGreater(t2, 0.0)
            base = weighted_criterion(H3_T, H3_B, u, t2, restricted)
            self.assertTrue(math.isclose(base, fit.log_likelihood, rel_tol=1e-10))
            for f in (0.99, 0.999, 1.001, 1.01):
                self.assertLess(
                    weighted_criterion(H3_T, H3_B, u, t2 * f, restricted), base
                )
            # a coarse global scan finds nothing higher
            best = max(
                weighted_criterion(H3_T, H3_B, u, 1e-9 * 1.05**k, restricted)
                for k in range(0, 600)
            )
            self.assertLessEqual(best, base + 1e-12)
            self.assertTrue(
                math.isclose(
                    fit.log_likelihood_stated,
                    weighted_criterion(H3_T, H3_B, u, 0.0, restricted),
                    rel_tol=1e-10,
                )
            )
            self.assertTrue(
                math.isclose(
                    fit.lr_statistic,
                    2 * (base - fit.log_likelihood_stated),
                    rel_tol=1e-9,
                )
            )

    def test_fx_05_deming_data_dark_term_separates_from_a_shared_offset(self) -> None:
        """FX-05-DEMING data: a common offset moves the intercept, not tau."""
        shifted = [v + 5.0 for v in DEMING_Y]
        a = dark_uncertainty_fit(DEMING_X, DEMING_Y, 0.1)
        b = dark_uncertainty_fit(DEMING_X, shifted, 0.1)
        self.assertTrue(math.isclose(a.tau, b.tau, rel_tol=1e-9))
        self.assertTrue(math.isclose(b.intercept - a.intercept, 5.0, rel_tol=1e-9))

    def test_reml_is_less_biased_than_ml_in_a_seeded_simulation(self) -> None:
        """Monte Carlo check: REML tau^2 centres on the truth, ML falls below it."""
        rng = random.Random(4242)
        x = [float(v) for v in range(10)]
        u, tau0 = 0.1, 0.3
        ml, reml = [], []
        for _ in range(150):
            z = [1.0 + 0.5 * v + rng.gauss(0.0, math.hypot(u, tau0)) for v in x]
            ml.append(dark_uncertainty_fit(x, z, u, method="ml").tau ** 2)
            reml.append(dark_uncertainty_fit(x, z, u, method="reml").tau ** 2)

        def mean_se(v: list[float]) -> tuple[float, float]:
            """Return the mean and its standard error.

            Args:
                v: Sample.

            Returns:
                ``(mean, se)``.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            m = sum(v) / len(v)
            return m, math.sqrt(sum((t - m) ** 2 for t in v) / (len(v) - 1) / len(v))

        m_ml, se_ml = mean_se(ml)
        m_re, se_re = mean_se(reml)
        self.assertLess(abs(m_re - tau0**2), 4 * se_re)
        self.assertLess(m_ml, tau0**2 - 3 * se_ml)

    def test_posterior_of_tau_is_normalised_and_its_mode_is_the_reml_estimate(
        self,
    ) -> None:
        """FX-05-GUM-H3 data, u = 0.002: unit area and mode = REML tau (grid step)."""
        post = dark_uncertainty_posterior(H3_T, H3_B, 0.002, 0.05, grid_size=4001)
        area = sum(
            0.5
            * (post.grid[i + 1] - post.grid[i])
            * (post.density[i] + post.density[i + 1])
            for i in range(len(post.grid) - 1)
        )
        self.assertAlmostEqual(area, 1.0, delta=1e-12)
        reml = dark_uncertainty_fit(H3_T, H3_B, 0.002, method="reml")
        self.assertLessEqual(abs(post.mode - reml.tau), 0.05 / 4000)
        self.assertLess(post.lower, post.median)
        self.assertLess(post.median, post.upper)
        self.assertLess(post.edge_density_ratio, 1e-3)
        crit = [
            weighted_criterion(H3_T, H3_B, [0.002] * 11, t * t, True) for t in post.grid
        ]
        top = max(crit)
        weights = [math.exp(c - top) for c in crit]
        h = post.grid[1] - post.grid[0]
        norm = h * (sum(weights) - 0.5 * (weights[0] + weights[-1]))
        mean = h * (
            sum(g * w for g, w in zip(post.grid, weights, strict=True))
            - 0.5 * (post.grid[0] * weights[0] + post.grid[-1] * weights[-1])
        )
        self.assertTrue(math.isclose(post.mean, mean / norm, rel_tol=1e-9))

    def test_prior_sensitivity_reports_one_posterior_per_bound(self) -> None:
        """FX-05-GUM-H3 data: wide bounds agree, a bound inside the mass is flagged."""
        bounds = [0.02, 0.04, 0.08]
        posts = dark_uncertainty_prior_sensitivity(
            H3_T, H3_B, 0.002, bounds, grid_size=2001
        )
        self.assertEqual([p.tau_max for p in posts], bounds)
        self.assertTrue(math.isclose(posts[0].mean, posts[2].mean, rel_tol=1e-3))
        tight = dark_uncertainty_posterior(H3_T, H3_B, 0.002, 0.004)
        self.assertGreater(tight.edge_density_ratio, 0.1)
        self.assertLess(tight.mean, posts[0].mean)

    def test_unsupported_inputs_raise_value_error(self) -> None:
        """Non-positive uncertainties, unknown methods and bad bounds are refused."""
        with self.assertRaises(ValueError):
            dark_uncertainty_fit(H3_T, H3_B, 0.0)
        with self.assertRaises(ValueError):
            dark_uncertainty_fit(H3_T, H3_B, [0.1] * 5)
        with self.assertRaises(ValueError):
            dark_uncertainty_fit(H3_T, H3_B, 0.1, method="moments")
        with self.assertRaises(ValueError):
            dark_uncertainty_fit(H3_T[:2], H3_B[:2], 0.1)
        with self.assertRaises(ValueError):
            dark_uncertainty_posterior(H3_T, H3_B, 0.1, 0.0)
        with self.assertRaises(ValueError):
            dark_uncertainty_posterior(H3_T, H3_B, 0.1, 1.0, grid_size=10)
        with self.assertRaises(ValueError):
            dark_uncertainty_prior_sensitivity(H3_T, H3_B, 0.1, [1.0])


# ------------------------------------------------------- coverage study


class CoverageStudyTests(StoredValueMixin):
    """Seeded coverage of the inverse-prediction interval."""

    def test_fx_05_strd_norris_declared_truth_single_use_coverage_is_nominal(
        self,
    ) -> None:
        """FX-05-STRD-NORRIS truth, 1500 runs: coverage within 4 MCSE of 0.95."""
        x, _z = read_norris()
        study = calibration_coverage_study(
            x,
            1.00211681802045,
            -0.262323073774029,
            0.884796396144373,
            sum(x) / len(x),
            replications=1500,
            seed=2026,
        )
        self.assertEqual(study.replications, 1500)
        self.assertTrue(
            math.isclose(
                study.mcse,
                math.sqrt(study.coverage * (1 - study.coverage) / 1500),
                rel_tol=1e-12,
            )
        )
        self.assertEqual(study.coverage, study.covered / 1500)
        self.assertLess(abs(study.coverage - 0.95), 4 * study.mcse)
        self.assertLess(abs(study.z_score), 4.0)
        self.assertEqual(study.unbounded_fraction, 0.0)
        self.assertIsNotNone(study.mean_length)
        self.assertIn("ONE future indication", study.guarantee)

    def test_study_is_reproducible_and_seed_dependent(self) -> None:
        """The same seed gives identical results; another seed gives another count."""
        design = [float(v) for v in range(6)]
        args = (design, 2.0, 1.0, 0.5, 2.0)
        first = calibration_coverage_study(*args, replications=200, seed=9)
        again = calibration_coverage_study(*args, replications=200, seed=9)
        other = calibration_coverage_study(*args, replications=200, seed=10)
        self.assertEqual(first, again)
        self.assertNotEqual(first.covered, other.covered)

    def test_near_zero_slope_gives_unbounded_sets_that_still_cover_exactly(
        self,
    ) -> None:
        """FX-05-FIELLER property: unbounded sets are kept, coverage stays nominal."""
        design = [float(v) for v in range(8)]
        study = calibration_coverage_study(
            design, 0.1, 1.0, 2.0, 3.0, replications=1000, seed=3
        )
        self.assertGreater(study.unbounded_fraction, 0.5)
        self.assertLess(abs(study.coverage - 0.95), 4 * study.mcse + 0.005)

    def test_multiple_use_interval_is_conservative_per_interval(self) -> None:
        """Multiple use (P = 0.9, alpha = 0.05): per-interval coverage is above P."""
        design = [float(v) for v in range(8)]
        study = calibration_coverage_study(
            design,
            2.0,
            1.0,
            0.5,
            3.0,
            replications=600,
            multiple_use=(0.9, 0.05),
            seed=3,
        )
        self.assertEqual(study.nominal, 0.9)
        self.assertGreaterEqual(study.coverage, 0.9)
        self.assertIn("not every interval is guaranteed", study.guarantee)

    def test_unsupported_inputs_raise_value_error(self) -> None:
        """Invalid designs, slopes, levels and counts are refused."""
        design = [0.0, 1.0, 2.0, 3.0]
        with self.assertRaises(ValueError):
            calibration_coverage_study([0.0, 1.0], 1.0, 0.0, 1.0, 0.5, seed=1)
        with self.assertRaises(ValueError):
            calibration_coverage_study(design, 0.0, 0.0, 1.0, 0.5, seed=1)
        with self.assertRaises(ValueError):
            calibration_coverage_study(design, 1.0, 0.0, 0.0, 0.5, seed=1)
        with self.assertRaises(ValueError):
            calibration_coverage_study(design, 1.0, 0.0, 1.0, 0.5, level=1.0, seed=1)
        with self.assertRaises(ValueError):
            calibration_coverage_study(
                design, 1.0, 0.0, 1.0, 0.5, replications=5, seed=1
            )
        with self.assertRaises(ValueError):
            calibration_coverage_study(
                design,
                1.0,
                0.0,
                1.0,
                0.5,
                multiple_use=(1.2, 0.05),
                replications=20,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()
