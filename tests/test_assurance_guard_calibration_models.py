"""Boundary behaviour of the calibration models.

The posterior of the slope of ``Y = beta x`` (``origin_line_posterior``) is
compared with an independent high precision quadrature written in this file
(mpmath, 30 digits, the mode and the width found from the log density, 80
local standard deviations on each side, split at 1, 3, 9, 27 widths), so
that no number comes from the code under test. The closed form used for a
prior much narrower than the likelihood is the normal limit: the posterior
is then ``N(m0, s0^2)`` up to a relative error of the order
``(s0 / u)^2`` where ``u`` is the data standard uncertainty.

References:
    [EQ-MEAS-CAL-014], [REF-JCGM-GUM-5-2026]. Each case names the
    expression it checks.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import mpmath

from uncertis.measurement.calibration import calibration_models as cm
from uncertis.measurement.calibration.polynomial import PolynomialCalibration

X = [1, 2, 3]
Y = [1.0, 2.1, 2.9]
SD = [0.1] * 3
N = [4] * 3
Z975 = 1.959963984540054


def _oracle_log_density(m0, s0, shape, factor):
    """Return ``L(beta)``, the log posterior of the slope, in mpmath.

    References:
        [EQ-MEAS-CAL-014]. The expression of the docstring of
        ``origin_line_posterior``.

    """

    def log_density(beta):
        """Return the unnormalised log posterior at ``beta``."""
        total = -(((beta - m0) / s0) ** 2) / 2
        for xi, yi, si, k in zip(X, Y, SD, N, strict=True):
            q = (k - 1) * mpmath.mpf(si) ** 2 + k * (yi - beta * xi) ** 2
            if shape is None:
                total -= mpmath.mpf(k) / 2 * mpmath.log(q)
            else:
                b = factor * mpmath.mpf(si) ** 2
                total -= (shape + mpmath.mpf(k) / 2) * mpmath.log(b + q / 2)
        return total

    return log_density


class _Oracle:
    """Quadrature of the slope posterior at 30 digits, independent of the module."""

    def __init__(self, m0, s0, shape=None, factor=2.0):
        """Locate the mode and width, then integrate on geometric panels."""
        mpmath.mp.dps = 30
        self.log_density = _oracle_log_density(
            mpmath.mpf(m0), mpmath.mpf(s0), shape, factor
        )
        ratios = [mpmath.mpf(yi) / xi for xi, yi in zip(X, Y, strict=True)]
        starts = [mpmath.mpf(m0)]
        for ends in (ratios, ratios + [mpmath.mpf(m0)]):
            left, right = min(ends), max(ends)
            starts += [left + (right - left) * i / 2000 for i in range(2001)]
        mode = max(starts, key=self.log_density)
        for _ in range(12):
            gradient = mpmath.diff(self.log_density, mode)
            curvature = mpmath.diff(self.log_density, mode, 2)
            if curvature >= 0:
                raise AssertionError("the oracle start is not near a maximum")
            mode = mode - gradient / curvature
        self.mode = mode
        self.top = self.log_density(mode)
        self.width = 1 / mpmath.sqrt(-mpmath.diff(self.log_density, mode, 2))
        edges = [mpmath.mpf(e) for e in (0, 1, 3, 9, 27, 80)]
        self.breaks = sorted(
            {mode - e * self.width for e in edges}
            | {mode + e * self.width for e in edges}
        )
        self.mass = self._integral(lambda b: 1, self.breaks[0], self.breaks[-1])

    def _density(self, b):
        """Return the density relative to the mode."""
        return mpmath.exp(self.log_density(b) - self.top)

    def _integral(self, g, lo, hi):
        """Integrate ``g * density`` over ``[lo, hi]`` panel by panel."""
        pts = [lo] + [p for p in self.breaks if lo < p < hi] + [hi]
        return mpmath.fsum(
            mpmath.quad(lambda b: g(b) * self._density(b), [a, c])
            for a, c in zip(pts, pts[1:], strict=False)
            if c > a
        )

    def moments(self):
        """Return the posterior mean and standard deviation."""
        lo, hi = self.breaks[0], self.breaks[-1]
        mean = self._integral(lambda b: b - self.mode, lo, hi) / self.mass + self.mode
        var = self._integral(lambda b: (b - mean) ** 2, lo, hi) / self.mass
        return float(mean), float(mpmath.sqrt(var))

    def cdf(self, t):
        """Return the posterior distribution function at ``t``."""
        t = mpmath.mpf(t)
        lo, hi = self.breaks[0], self.breaks[-1]
        if t <= lo:
            return mpmath.mpf(0)
        return self._integral(lambda b: 1, lo, min(t, hi)) / self.mass


def _beta_hat():
    """Return the inverse-variance least squares slope of the fixture data."""
    return sum(a * b for a, b in zip(X, Y, strict=True)) / sum(a * a for a in X)


class PosteriorAgainstQuadrature(unittest.TestCase):
    """The mean, sd and equal-tailed interval agree with the oracle."""

    def _check(self, m0, s0, shape=None, factor=2.0):
        """Compare one call with the oracle and test ``cdf(upper) - cdf(lower)``."""
        res = cm.origin_line_posterior(
            X,
            Y,
            SD,
            N,
            prior_mean=m0,
            prior_sd=s0,
            variance_prior_shape=shape,
            variance_prior_scale_factor=factor,
        )
        oracle = _Oracle(m0, s0, shape, factor)
        mean, sd = oracle.moments()
        self.assertAlmostEqual(res.mean, mean, delta=1e-7 * sd)
        self.assertAlmostEqual(res.sd, sd, delta=1e-7 * sd)
        lo, hi = res.interval
        self.assertAlmostEqual(float(oracle.cdf(lo)), 0.025, delta=1e-8)
        self.assertAlmostEqual(float(oracle.cdf(hi)), 0.975, delta=1e-8)
        self.assertAlmostEqual(float(oracle.cdf(hi) - oracle.cdf(lo)), 0.95, delta=1e-8)

    def test_reported_cases(self):
        """The narrow priors that returned a wrong or overflowing result."""
        for m0, s0 in (
            (1.0, 1e-3),
            (1.0, 3e-3),
            (1.0, 2e-4),
            (1.2, 1e-3),
            (1.0, 1e-6),
        ):
            with self.subTest(prior_mean=m0, prior_sd=s0):
                self._check(m0, s0)

    def test_sweep_of_prior_sd_and_offset(self):
        """Prior sd 1e-8, 0.1 and 1e3, centre 6 sd below and 4 sd above the fit."""
        fit = _beta_hat()
        for s0 in (1e-8, 1e-1, 1e3):
            for shift in (-6.0, 4.0):
                for shape in (None, 2.0):
                    with self.subTest(prior_sd=s0, shift=shift, shape=shape):
                        self._check(fit + shift * s0, s0, shape)

    def test_variance_prior_scale_factor(self):
        """A narrow prior with an informative variance prior and another factor."""
        for s0 in (1e-2,):
            with self.subTest(prior_sd=s0):
                self._check(1.0, s0, 1.5, 0.5)


class PosteriorNormalLimit(unittest.TestCase):
    """A prior far narrower than the data gives the prior back."""

    def test_normal_limit(self):
        """The mean is m0, the sd is s0 and the interval is ``m0 -/+ 1.96 s0``."""
        for m0 in (1.0, 1.2, -3.0):
            for s0 in (1e-8, 1e-7, 1e-6):
                with self.subTest(prior_mean=m0, prior_sd=s0):
                    res = cm.origin_line_posterior(
                        X, Y, SD, N, prior_mean=m0, prior_sd=s0
                    )
                    self.assertAlmostEqual(res.mean, m0, delta=1e-3 * s0)
                    self.assertAlmostEqual(res.sd / s0, 1.0, delta=1e-4)
                    self.assertAlmostEqual(
                        res.interval[0], m0 - Z975 * s0, delta=2e-3 * s0
                    )
                    self.assertAlmostEqual(
                        res.interval[1], m0 + Z975 * s0, delta=2e-3 * s0
                    )

    def test_prior_far_narrower_than_the_slope(self):
        """For ``s0`` down to ``1e-15`` at a slope of one the sd is still ``s0``.

        The posterior precision is ``1 / s0^2`` plus that of the data, about
        ``1 / 0.027^2``, so the posterior sd is ``s0`` to a relative
        ``s0^2 / (2 * 0.027^2)``, below ``1e-19`` here. The offsets of the
        slope from the mode are then ``1e-15`` and smaller beside a mode of
        one: the density has to be evaluated in the offset, since adding the
        offset to the mode first rounds it to a multiple of ``2.2e-16``. The
        ends of the interval are doubles next to one, so they carry that
        rounding and are compared to within one spacing.
        """
        spacing = 2.0**-52
        for s0 in (1e-11, 1e-13, 1e-14, 1e-15):
            with self.subTest(prior_sd=s0):
                res = cm.origin_line_posterior(X, Y, SD, N, prior_mean=1.0, prior_sd=s0)
                self.assertEqual(res.mean, 1.0)
                self.assertAlmostEqual(res.sd / s0, 1.0, delta=1e-9)
                self.assertAlmostEqual(res.interval[0], 1.0 - Z975 * s0, delta=spacing)
                self.assertAlmostEqual(res.interval[1], 1.0 + Z975 * s0, delta=spacing)


def _expand(roots):
    """Return the coefficients ``c_0 ... c_n`` of ``prod (t - r)`` as floats.

    The roots are decimal strings and the product is formed in exact
    rational arithmetic, so each coefficient is the correctly rounded value
    of the written polynomial.

    References:
        [EQ-MEAS-CAL-009]. Expansion of a product of linear factors.

    """
    coefficients = [Fraction(1)]
    for text in roots:
        r = Fraction(text)
        longer = [Fraction(0)] * (len(coefficients) + 1)
        for k, c in enumerate(coefficients):
            longer[k + 1] += c
            longer[k] -= r * c
        coefficients = longer
    return [float(c) for c in coefficients]


class MultipleRoots(unittest.TestCase):
    """A multiple root is one root, by one rule, at every location."""

    def test_reported_double_roots(self):
        """``(t - 0.1)^2`` and ``(t - 0.3)^2`` written with decimal literals."""
        self.assertEqual(cm.real_polynomial_roots([0.01, -0.2, 1.0]), (0.1,))
        self.assertEqual(cm.real_polynomial_roots([0.09, -0.6, 1.0]), (0.3,))

    def test_double_triple_and_quadruple_roots_sweep(self):
        """Each ``(t - r)^m`` has the single root ``r`` for several ``r`` and ``m``."""
        for text in ("0.1", "0.2", "1.1", "12.3", "-0.7", "-4.7", "0.05", "7.7"):
            for multiplicity in (2, 3, 4):
                with self.subTest(root=text, multiplicity=multiplicity):
                    roots = cm.real_polynomial_roots(_expand([text] * multiplicity))
                    self.assertEqual(len(roots), 1)
                    self.assertAlmostEqual(
                        roots[0], float(text), delta=1e-9 * (1 + abs(float(text)))
                    )

    def test_multiple_root_beside_simple_roots(self):
        """``(t - r)^m (t - s)`` for m = 2, 3 has the two roots ``r`` and ``s``."""
        for text in ("0.1", "1.1", "12.3", "-4.7", "0.2"):
            for other in ("5", "-9.5"):
                for multiplicity in (2, 3):
                    with self.subTest(
                        root=text, other=other, multiplicity=multiplicity
                    ):
                        roots = cm.real_polynomial_roots(
                            _expand([text] * multiplicity + [other])
                        )
                        want = sorted((float(text), float(other)))
                        self.assertEqual(len(roots), 2)
                        for got, w in zip(roots, want, strict=True):
                            self.assertAlmostEqual(got, w, delta=1e-9 * (1 + abs(w)))

    def test_distinct_roots_stay_distinct(self):
        """Simple roots, and a pair 2e-3 apart, are not merged."""
        roots = cm.real_polynomial_roots(_expand(["0.1", "0.3"]))
        self.assertEqual(len(roots), 2)
        self.assertAlmostEqual(roots[0], 0.1, delta=1e-12)
        self.assertAlmostEqual(roots[1], 0.3, delta=1e-12)
        # (t - 0.1)^2 - 1e-6 = (t - 0.099)(t - 0.101)
        pair = cm.real_polynomial_roots([0.01 - 1e-6, -0.2, 1.0])
        self.assertEqual(len(pair), 2)
        self.assertAlmostEqual(pair[0], 0.099, delta=1e-12)
        self.assertAlmostEqual(pair[1], 0.101, delta=1e-12)

    def test_tangent_indication_is_one_root_in_the_inversion(self):
        """``f(x) = (x - 0.1)^2`` inverted at 0 selects the tangent point."""
        zero = ((0.0,) * 3,) * 3
        fit = PolynomialCalibration(
            2, 0.0, (0.01, -0.2, 1.0), zero, "residual-scale", 0.0, 1, (0.0, 1.0)
        )
        inversion = cm.invert_polynomial_in_range(fit, 0.0)
        self.assertEqual(inversion.roots, (0.1,))
        self.assertEqual(inversion.selected, 0.1)


class RefusalsNameTheirReason(unittest.TestCase):
    """Degenerate tables and data give a ValueError that names the reason."""

    def test_goodness_of_fit_with_every_count_zero(self):
        """All regions at count 0 has sample mean 0, so no Poisson law is fitted."""
        with self.assertRaisesRegex(ValueError, "sample mean is zero"):
            cm.poisson_goodness_of_fit([0, 1, 2], [10, 0, 0])
        with self.assertRaisesRegex(ValueError, "sample mean is zero"):
            cm.poisson_goodness_of_fit([0, 1, 2, 3], [50, 0, 0, 0])

    def test_goodness_of_fit_with_no_region(self):
        """Frequencies summing to zero tabulate no region."""
        with self.assertRaisesRegex(ValueError, "no region is tabulated"):
            cm.poisson_goodness_of_fit([0, 1, 2], [0, 0, 0])

    def test_goodness_of_fit_other_table_errors(self):
        """Unequal lengths and a negative frequency are named, not zip errors."""
        with self.assertRaisesRegex(ValueError, "equal length"):
            cm.poisson_goodness_of_fit([0, 1, 2], [5, 5])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            cm.poisson_goodness_of_fit([0, 1, 2], [5, -1, 9])

    def test_goodness_of_fit_still_works(self):
        """A well-formed table keeps its closed-form statistic.

        Counts 0 .. 3 with frequencies 40, 40, 15, 5: mean 0.85 (hand sum
        ``(0 + 40 + 30 + 15) / 100``); the classes are 0, 1, 2 with expected
        frequency ``100 exp(-0.85) 0.85^k / k!`` and the open class ``>= 3``
        with the rest of the 100 regions; the smallest expected frequency
        is above 5, so nothing is pooled and ``chi2 = sum (o - e)^2 / e`` on
        ``4 - 2`` degrees of freedom.
        """
        mean = 0.85
        pmf = [math.exp(-mean) * mean**k / math.factorial(k) for k in range(3)]
        expected = [100 * q for q in pmf] + [100 * (1 - sum(pmf))]
        observed = [40, 40, 15, 5]
        chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, expected, strict=True))
        got = cm.poisson_goodness_of_fit([0, 1, 2, 3], observed)
        self.assertAlmostEqual(got.chi_square, chi2, delta=1e-9 * chi2)
        self.assertEqual(got.dof, 2)

    def test_slope_with_every_x_zero(self):
        """``Y = beta x`` with every ``x`` zero does not identify the slope."""
        args = ([0, 0, 0], [1.0, 2.0, 3.0], [0.1] * 3, [4] * 3)
        with self.assertRaisesRegex(ValueError, "all zero"):
            cm.origin_line_fit(*args)
        with self.assertRaisesRegex(ValueError, "all zero"):
            cm.origin_line_fit(*args, weighting="inverse-variance")
        with self.assertRaisesRegex(ValueError, "all zero"):
            cm.origin_line_posterior(*args, prior_mean=1.0, prior_sd=1.0)

    def test_posterior_with_no_data(self):
        """Empty lists are refused with the documented ValueError."""
        with self.assertRaisesRegex(ValueError, "two levels"):
            cm.origin_line_posterior([], [], [], [], prior_mean=1.0, prior_sd=1.0)
        with self.assertRaisesRegex(ValueError, "two levels"):
            cm.origin_line_fit([], [], [], [])

    def test_one_zero_x_is_still_fitted(self):
        """One zero reference level is legitimate: ``beta = sum w x y / sum w x^2``."""
        fit = cm.origin_line_fit([0, 1, 2], [0.1, 1.0, 2.1], [0.1] * 3, [4] * 3)
        want = (1.0 + 2 * 2.1) / (1 + 4)
        self.assertAlmostEqual(fit.slope, want, delta=1e-12)


class NonIntegerCountsAreRefused(unittest.TestCase):
    """A count with a fractional part is refused; an integral float is a count."""

    def test_poisson_posterior_values_and_frequencies(self):
        """``[2.7]`` and frequency ``2.9`` are not truncated to 2."""
        with self.assertRaisesRegex(ValueError, "values"):
            cm.poisson_jeffreys_posterior([2.7], [3])
        with self.assertRaisesRegex(ValueError, "frequencies"):
            cm.poisson_jeffreys_posterior([2], [2.9])
        with self.assertRaisesRegex(ValueError, "values"):
            cm.poisson_jeffreys_posterior([-0.5], [3])

    def test_poisson_posterior_integral_floats_and_closed_form(self):
        """Integral floats equal the integers; table 0,1,2 with 3,2,1 has s=4, m=6."""
        exact = cm.poisson_jeffreys_posterior([0, 1, 2], [3, 2, 1])
        as_float = cm.poisson_jeffreys_posterior([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])
        self.assertEqual(exact, as_float)
        self.assertEqual(exact.shape, 4.5)
        self.assertEqual(exact.rate, 6.0)
        self.assertAlmostEqual(exact.mean, 4 / 6, delta=1e-15)

    def test_goodness_of_fit_counts(self):
        """Fractional counts or frequencies are refused."""
        with self.assertRaisesRegex(ValueError, "values"):
            cm.poisson_goodness_of_fit([0, 1.5, 2], [10, 10, 10])
        with self.assertRaisesRegex(ValueError, "frequencies"):
            cm.poisson_goodness_of_fit([0, 1, 2], [10, 10.5, 10])

    def test_logistic_outcomes(self):
        """Outcomes 0.2 and 0.7 are not coerced to 0; 0.0 and 1.0 are outcomes."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        with self.assertRaisesRegex(ValueError, "y"):
            cm.logistic_ratio_fit(x, [0.2, 0, 0.7, 1, 0, 1])
        ints = cm.logistic_ratio_fit(x, [0, 0, 1, 0, 1, 1])
        floats = cm.logistic_ratio_fit(x, [0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        self.assertEqual(ints.ratio, floats.ratio)
        self.assertEqual(ints.y, floats.y)

    def test_repeats(self):
        """Repeat counts 2.9 are not truncated to 2; 4.0 is 4."""
        x, y, sd = [1, 2, 3], [1.0, 2.1, 2.9], [0.1] * 3
        with self.assertRaisesRegex(ValueError, "repeats"):
            cm.origin_line_fit(x, y, sd, [4, 2.9, 4])
        with self.assertRaisesRegex(ValueError, "repeats"):
            cm.origin_line_posterior(
                x, y, sd, [4, 2.9, 4], prior_mean=1.0, prior_sd=1.0
            )
        self.assertEqual(
            cm.origin_line_fit(x, y, sd, [4.0] * 3),
            cm.origin_line_fit(x, y, sd, [4] * 3),
        )


class VariancePriorIsValidated(unittest.TestCase):
    """The variance prior is validated at entry, each argument by its own message."""

    ARGS = (X, Y, SD, N)

    def test_shape(self):
        """A non-positive or non-finite shape is refused naming the shape."""
        for shape in (-5.0, 0.0, -1e-9, math.inf, math.nan):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "variance_prior_shape"):
                    cm.origin_line_posterior(
                        *self.ARGS,
                        prior_mean=1.0,
                        prior_sd=1.0,
                        variance_prior_shape=shape,
                    )

    def test_scale_factor(self):
        """A non-positive or non-finite factor is refused naming the factor."""
        for factor in (-1.0, 0.0, -1e-9, math.inf, math.nan):
            for shape in (None, 2.0):
                with self.subTest(factor=factor, shape=shape):
                    with self.assertRaisesRegex(
                        ValueError, "variance_prior_scale_factor"
                    ):
                        cm.origin_line_posterior(
                            *self.ARGS,
                            prior_mean=1.0,
                            prior_sd=1.0,
                            variance_prior_shape=shape,
                            variance_prior_scale_factor=factor,
                        )

    def test_valid_prior_is_accepted(self):
        """A small positive shape and factor are legitimate."""
        res = cm.origin_line_posterior(
            *self.ARGS,
            prior_mean=1.0,
            prior_sd=1.0,
            variance_prior_shape=0.5,
            variance_prior_scale_factor=0.25,
        )
        self.assertTrue(0.9 < res.mean < 1.1)


class ProportionalEIVSlopeSign(unittest.TestCase):
    """The routine is restricted to positive slopes and says so."""

    def test_negative_slope_data_are_refused_by_name(self):
        """Every ratio negative: the message names the restriction and the data."""
        with self.assertRaisesRegex(ValueError, "restricted to positive slopes") as cm_:
            cm.proportional_eiv_fit(
                [-1.0, -2.0, -3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
            )
        self.assertIn("-3.1", str(cm_.exception))
        with self.assertRaisesRegex(ValueError, "restricted to positive slopes"):
            cm.proportional_eiv_fit(
                [0.0, 0.0, 0.0], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
            )

    def test_a_zero_ratio_is_not_a_positive_one_and_the_ranges_are_the_data(self):
        """No positive ratio, one of them zero: the ranges are those passed in.

        The fit works on rescaled data; the message must give the ranges of
        the arguments, not of the rescaled copy.
        """
        with self.assertRaisesRegex(ValueError, "restricted to positive slopes") as cm_:
            cm.proportional_eiv_fit(
                [-200000.0, 0.0, -3.0], [0.1] * 3, [3e7, 4e7, 5e7], [0.1] * 3
            )
        self.assertIn("-200000.0", str(cm_.exception))
        self.assertIn("50000000.0", str(cm_.exception))

    def test_positive_slope_is_still_fitted(self):
        """The same magnitudes with positive sign lie between the extreme ratios."""
        fit = cm.proportional_eiv_fit(
            [1.0, 2.0, 3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
        )
        self.assertTrue(1.0 <= fit.slope <= 3.1 / 3.0)


class ScaleEquivariance(unittest.TestCase):
    """A rescaled copy of a problem that works gives the rescaled answer.

    The expected values are those of the unscaled problem, transformed by
    the exact scaling law of the model: the ratio of a logistic fit and the
    slope of ``Y = beta x`` and of ``x = beta r`` move with ``x``; the
    variances, uncertainties and the criterion follow the same laws.
    """

    LOGISTIC_X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    LOGISTIC_Y = [0, 0, 1, 0, 1, 1]

    def _close(self, got, want, rel=1e-9):
        """Assert agreement to a relative tolerance."""
        self.assertAlmostEqual(got, want, delta=rel * abs(want))

    def test_slope_posterior_of_rescaled_data(self):
        """``x -> a x`` and ``y, s -> b y, b s`` move the posterior by ``b / a``.

        The prior is moved with the slope. Mean, standard deviation and both
        ends of the interval are compared in units of the standard deviation
        of the unscaled problem.
        """
        ref = cm.origin_line_posterior(X, Y, SD, N, prior_mean=1.2, prior_sd=0.02)
        want = (ref.mean, ref.sd, *ref.interval)
        for a, b in (
            (1e100, 1.0),
            (1e-100, 1.0),
            (1.0, 1e100),
            (1.0, 1e-100),
            (1e150, 1e-150),
            (1e-150, 1e150),
        ):
            with self.subTest(x_factor=a, response_factor=b):
                g = b / a
                res = cm.origin_line_posterior(
                    [v * a for v in X],
                    [v * b for v in Y],
                    [v * b for v in SD],
                    N,
                    prior_mean=1.2 * g,
                    prior_sd=0.02 * g,
                )
                got = (
                    res.mean / g,
                    res.sd / g,
                    res.interval[0] / g,
                    res.interval[1] / g,
                )
                for u, v in zip(got, want, strict=True):
                    self.assertAlmostEqual(u, v, delta=1e-9 * ref.sd)

    def test_logistic_fit_of_rescaled_covariate(self):
        """``x -> s x`` gives ratio ``s r``, slope ``b / s``, variance ``v / s^2``."""
        ref = cm.logistic_ratio_fit(self.LOGISTIC_X, self.LOGISTIC_Y)
        for s in (1e-100, 1e-30, 1e-8, 1e8, 1e30, 1e100, 1e150):
            with self.subTest(scale=s):
                fit = cm.logistic_ratio_fit(
                    [s * v for v in self.LOGISTIC_X], self.LOGISTIC_Y
                )
                self._close(fit.ratio / s, ref.ratio)
                self._close(fit.u_ratio / s, ref.u_ratio)
                self._close(fit.slope * s, ref.slope)
                self._close(fit.covariance[2] * s * s, ref.covariance[2])
                self._close(fit.z_slope, ref.z_slope)
                self._close(fit.log_likelihood, ref.log_likelihood)

    def test_logistic_fit_refuses_by_naming_x(self):
        """Where the covariance leaves the float range the ValueError names ``x``."""
        for s in (1e-160, 1e200, 1e300):
            with self.subTest(scale=s):
                with self.assertRaisesRegex(ValueError, "x has magnitude"):
                    cm.logistic_ratio_fit(
                        [s * v for v in self.LOGISTIC_X], self.LOGISTIC_Y
                    )

    def test_logistic_fit_with_equal_x(self):
        """All covariate values equal: the slope is not identified."""
        with self.assertRaisesRegex(ValueError, "all x are equal"):
            cm.logistic_ratio_fit([2.0] * 6, self.LOGISTIC_Y)

    def test_proportional_eiv_rescaled_x(self):
        """``x, u_x -> s x, s u_x`` gives slope ``s b``, ``S`` and ``u(b) s``."""
        x, ux, r, ur = [1.0, 2.0, 3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
        ref = cm.proportional_eiv_fit(x, ux, r, ur)
        for s in (1e-200, 1e-160, 1e-8, 1e8, 1e100, 1e160, 1e200):
            with self.subTest(scale=s):
                fit = cm.proportional_eiv_fit(
                    [s * v for v in x], [s * v for v in ux], r, ur
                )
                self._close(fit.slope / s, ref.slope)
                self._close(fit.objective, ref.objective)
                self._close(fit.u_slope / s, ref.u_slope)
                for got, want in zip(fit.fitted_x, ref.fitted_x, strict=True):
                    self._close(got / s, want)

    def test_proportional_eiv_rescaled_response(self):
        """``r, u_r -> m r, m u_r`` gives slope ``b / m`` and the same criterion."""
        x, ux, r, ur = [1.0, 2.0, 3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
        ref = cm.proportional_eiv_fit(x, ux, r, ur)
        for m in (1e-150, 1e-8, 1e8, 1e150):
            with self.subTest(scale=m):
                fit = cm.proportional_eiv_fit(
                    x, ux, [m * v for v in r], [m * v for v in ur]
                )
                self._close(fit.slope * m, ref.slope)
                self._close(fit.objective, ref.objective)
                self._close(fit.u_slope * m, ref.u_slope)

    def test_proportional_eiv_common_uncertainty_scale(self):
        """``u -> k u`` leaves the slope and ``k^2 S`` unchanged."""
        x, r = [1.0, 2.0, 3.1], [1.0, 2.0, 3.0]
        ref = cm.proportional_eiv_fit(x, [1.0] * 3, r, [1.0] * 3)
        for k in (1e-100, 1e-8, 1e8, 1e100, 1e150):
            with self.subTest(scale=k):
                fit = cm.proportional_eiv_fit(x, [k] * 3, r, [k] * 3)
                self._close(fit.slope, ref.slope)
                self._close(fit.objective * k * k, ref.objective)
                self._close(fit.u_slope / k, ref.u_slope)

    def test_proportional_eiv_refuses_by_naming_the_range(self):
        """A criterion beyond the float range is a ValueError that gives magnitudes."""
        for k in (1e-160, 1e-200, 1e200):
            with self.subTest(scale=k):
                with self.assertRaisesRegex(ValueError, "floating-point range"):
                    cm.proportional_eiv_fit(
                        [1.0, 2.0, 3.1], [k] * 3, [1.0, 2.0, 3.0], [k] * 3
                    )

    def test_origin_line_fit_rescaled_repeat_sd(self):
        """``s -> k s`` keeps the slope and the dof and scales ``u(beta)`` by ``k``."""
        args = ([1, 2, 3], [1.0, 2.1, 2.9], [0.1] * 3, [4, 5, 6])
        for weighting in ("observations", "inverse-variance"):
            ref = cm.origin_line_fit(*args, weighting=weighting)
            for k in (1e-100, 1e-80, 1e-8, 1e8, 1e80, 1e100, 1e160):
                with self.subTest(weighting=weighting, scale=k):
                    fit = cm.origin_line_fit(
                        args[0],
                        args[1],
                        [k * v for v in args[2]],
                        args[3],
                        weighting=weighting,
                    )
                    self._close(fit.slope, ref.slope)
                    self._close(fit.standard_uncertainty / k, ref.standard_uncertainty)
                    self._close(fit.effective_dof, ref.effective_dof)

    def test_origin_line_fit_rescaled_x(self):
        """``x -> s x`` gives slope ``b / s``, ``u / s`` and the same dof."""
        args = ([1, 2, 3], [1.0, 2.1, 2.9], [0.1, 0.2, 0.3], [4, 5, 6])
        for weighting in ("observations", "inverse-variance"):
            ref = cm.origin_line_fit(*args, weighting=weighting)
            for s in (1e-100, 1e-80, 1e-8, 1e8, 1e80, 1e100, 1e160):
                with self.subTest(weighting=weighting, scale=s):
                    fit = cm.origin_line_fit(
                        [s * v for v in args[0]], *args[1:], weighting=weighting
                    )
                    self._close(fit.slope * s, ref.slope)
                    self._close(fit.standard_uncertainty * s, ref.standard_uncertainty)
                    self._close(fit.effective_dof, ref.effective_dof)

    def test_origin_line_fit_refuses_a_slope_beyond_the_range(self):
        """``x`` of order 1e-310 gives a slope above 1e308: a ValueError names it."""
        with self.assertRaisesRegex(ValueError, "floating-point range"):
            cm.origin_line_fit(
                [1e-310, 2e-310, 3e-310], [1.0, 2.1, 2.9], [0.1] * 3, [4] * 3
            )

    def test_origin_line_fit_closed_form(self):
        """Weights ``n_i``: ``beta = sum n x y / sum n x^2`` on hand-summed data.

        Levels ``x = 1, 2``, means ``1, 3``, four repeats each: ``beta =
        (1 + 6) / (1 + 4) = 1.4``; ``c_i = x_i / 5`` with ``u_i = 0.1 /
        2 = 0.05``: ``u(beta)^2 = (0.2^2 + 0.4^2) 0.05^2 = 0.0005`` and
        ``nu = u^4 / sum (c u)^4 / 3`` with ``(c u)^4`` equal to 1e-8 and
        1.6e-7 over the three degrees of freedom: ``nu = 2.5e-7 / (1.7e-7 / 3)``.
        """
        fit = cm.origin_line_fit([1, 2], [1.0, 3.0], [0.1, 0.1], [4, 4])
        self._close(fit.slope, 1.4)
        self._close(fit.standard_uncertainty, math.sqrt(0.0005))
        self._close(fit.effective_dof, 2.5e-7 / (1.7e-7 / 3.0))


class MonteCarloReportsWhatItDid(unittest.TestCase):
    """The Monte Carlo routines do not hide failed refits."""

    def test_proportional_eiv_monte_carlo_names_the_cause(self):
        """Uncertainties 30 times the data scale leave replicates without a slope."""
        fit = cm.proportional_eiv_fit(
            [1.0, 2.0, 3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
        )
        with self.assertRaisesRegex(ValueError, "simulated data set .* too large"):
            cm.proportional_eiv_monte_carlo(fit, [3.0] * 3, [3.0] * 3, replicates=100)

    def test_proportional_eiv_monte_carlo_still_runs(self):
        """With the fitted uncertainties it returns a positive spread."""
        fit = cm.proportional_eiv_fit(
            [1.0, 2.0, 3.1], [0.1] * 3, [1.0, 2.0, 3.0], [0.1] * 3
        )
        res = cm.proportional_eiv_monte_carlo(fit, [0.1] * 3, [0.1] * 3, replicates=100)
        self.assertEqual(res.replicates, 100)
        self.assertTrue(0.0 < res.standard_deviation < 0.2)

    def test_guenther_possolo_counts_unconverged_refits(self):
        """Refits that stop short are counted, and an easy problem has none."""
        c, uc = [0.1, 0.2, 0.3, 0.4, 0.5], [0.005] * 5
        r = [1.0, 2.1, 2.9, 4.2, 4.9]
        easy = cm.guenther_possolo_fit(c, uc, r, [0.05] * 5, 5.0)
        got = cm.guenther_possolo_monte_carlo(
            easy, uc, [0.05] * 5, 3.0, 0.05, 0.01, replicates=100
        )
        self.assertEqual(got.unconverged_refits, 0)
        hard = cm.guenther_possolo_fit(c, uc, r, [0.01] * 5, 50.0)
        got = cm.guenther_possolo_monte_carlo(
            hard, uc, [0.01] * 5, 3.0, 0.05, 0.01, replicates=100
        )
        self.assertGreater(got.unconverged_refits, 0)
        self.assertLessEqual(got.unconverged_refits, got.replicates)


if __name__ == "__main__":
    unittest.main()
