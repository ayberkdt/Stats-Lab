"""Expert-elicitation routines must keep their documented contracts.

The checks cover the log-uniform bin of the Cooke decision-maker law, the
refusal of a fitted uniform law that does not contain an elicited value, and
the scale limits of the fitting and pooling routines.

Where the expected value is a number it comes from ``mpmath`` at high
precision, from a closed form written in the test, or from the same problem
solved at a scale that already worked (the routines are location-scale or
scale families, so a rescaled copy must give the rescaled answer).

References:
    [EQ-INF-ELICIT-006], [EQ-INF-ELICIT-007]. The log-uniform bin has density
    ``1/(x ln(b/a))`` on ``[a, b]``, mean ``(b - a)/ln(b/a)`` and second
    moment ``(b^2 - a^2)/(2 ln(b/a))``.

"""

from __future__ import annotations

import math
import unittest

import mpmath

from uncertis.stats.distributions import Normal
from uncertis.stats.inference.bayesian.elicitation import (
    _LogUniformBin,
    compare_elicited_fits,
    cooke_decision_maker_law,
    cooke_intrinsic_ranges,
    cooke_weights,
    fit_from_quantiles,
    linear_opinion_pool,
    logarithmic_opinion_pool,
    quantile_average,
)

Z90 = 1.2815515655446004
"""Standard normal quantile at 0.9, from a table of the normal law."""

_PRECISION_DIGITS = 120
_SAVED_DIGITS = mpmath.mp.dps


def setUpModule() -> None:
    """Raise the working precision of mpmath for the reference values."""
    mpmath.mp.dps = _PRECISION_DIGITS


def tearDownModule() -> None:
    """Restore the working precision of mpmath."""
    mpmath.mp.dps = _SAVED_DIGITS


def exact_bin_moments(lower: float, upper: float) -> tuple[mpmath.mpf, mpmath.mpf]:
    """Return the exact mean and variance of the log-uniform law on ``[a, b]``.

    References:
        [EQ-INF-ELICIT-006]. Closed form in ``mpmath`` arithmetic.

    """
    a = mpmath.mpf(lower)
    b = mpmath.mpf(upper)
    span = mpmath.log(b / a)
    mean = (b - a) / span
    second = (b * b - a * a) / (2 * span)
    return mean, second - mean * mean


def relative_error(value: float, exact: mpmath.mpf) -> float:
    """Return ``|value - exact| / |exact|`` as a float."""
    return float(abs(mpmath.mpf(value) - exact) / abs(exact))


class LogUniformBinMoments(unittest.TestCase):
    """The mean and variance of a log-uniform bin hold for every bin shape."""

    LOWERS = (1e-100, 1e-3, 1.0, 1e8, 1e100)
    EXCESSES = (1e-15, 1e-12, 1e-8, 1e-6, 1e-3, 0.5, 1.0, 9.0, 1e10)

    def test_reported_cases(self) -> None:
        """The two bins that gave a negative and a wrong variance are exact."""
        for lower, upper in ((1.0, 1.0 + 1e-8), (1e8, 1e8 * (1 + 1e-6))):
            with self.subTest(lower=lower, upper=upper):
                mean, variance = exact_bin_moments(lower, upper)
                bin_ = _LogUniformBin(lower, upper)
                self.assertLess(relative_error(bin_.mean, mean), 1e-13)
                self.assertGreater(bin_.variance, 0.0)
                self.assertLess(relative_error(bin_.variance, variance), 1e-12)

    def test_sweep_against_high_precision(self) -> None:
        """Mean and variance agree with mpmath from ratio 1+1e-15 to 1e11."""
        for lower in self.LOWERS:
            for excess in self.EXCESSES:
                upper = lower * (1.0 + excess)
                if not upper > lower:
                    continue
                with self.subTest(lower=lower, upper=upper):
                    mean, variance = exact_bin_moments(lower, upper)
                    bin_ = _LogUniformBin(lower, upper)
                    self.assertLess(relative_error(bin_.mean, mean), 1e-13)
                    self.assertGreater(bin_.variance, 0.0)
                    self.assertLess(relative_error(bin_.variance, variance), 1e-12)

    def test_huge_ratio(self) -> None:
        """A bin spanning 300 decades keeps its mean and variance."""
        for lower, upper in ((1e-150, 1e150), (1.0, 1e150), (1e-150, 1.0)):
            with self.subTest(lower=lower, upper=upper):
                mean, variance = exact_bin_moments(lower, upper)
                bin_ = _LogUniformBin(lower, upper)
                self.assertLess(relative_error(bin_.mean, mean), 1e-13)
                self.assertLess(relative_error(bin_.variance, variance), 1e-12)

    def test_both_sides_of_the_series_switch(self) -> None:
        """Spans just below and just above the series switch agree with mpmath."""
        for span in (0.5, 0.9, 0.999, 1.0, 1.001, 1.1, 2.0):
            lower = 3.0
            upper = lower * math.exp(span)
            with self.subTest(span=span):
                mean, variance = exact_bin_moments(lower, upper)
                bin_ = _LogUniformBin(lower, upper)
                self.assertLess(relative_error(bin_.mean, mean), 1e-13)
                self.assertLess(relative_error(bin_.variance, variance), 1e-13)

    def test_narrow_bin_tends_to_the_uniform_law(self) -> None:
        """A narrow bin has the moments of the uniform law on the same interval."""
        for lower in self.LOWERS:
            upper = lower * (1.0 + 1e-8)
            with self.subTest(lower=lower):
                bin_ = _LogUniformBin(lower, upper)
                width = upper - lower
                self.assertAlmostEqual(
                    bin_.mean / ((lower + upper) / 2.0), 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    bin_.variance / (width * width / 12.0), 1.0, delta=1e-6
                )

    def test_density_and_cdf_use_the_accurate_span(self) -> None:
        """The cdf of a narrow bin rises linearly from 0 to 1 over the bin."""
        lower = 1e8
        upper = lower * (1.0 + 1e-6)
        bin_ = _LogUniformBin(lower, upper)
        midpoint = lower + 0.5 * (upper - lower)
        exact_mid = mpmath.log(mpmath.mpf(midpoint) / lower) / mpmath.log(
            mpmath.mpf(upper) / lower
        )
        self.assertLess(relative_error(bin_.cdf(midpoint), exact_mid), 1e-9)


class DecisionMakerLawMoments(unittest.TestCase):
    """The decision-maker law built from log-uniform bins has exact moments."""

    BIN_MASSES = (
        mpmath.mpf("0.05"),
        mpmath.mpf("0.45"),
        mpmath.mpf("0.45"),
        mpmath.mpf("0.05"),
    )

    def exact_mixture(
        self,
        weights: tuple[float, ...],
        rows: tuple[tuple[float, ...], ...],
        bounds: tuple[float, float],
    ) -> tuple[mpmath.mpf, mpmath.mpf]:
        """Return the exact mean and variance of the pooled bin densities.

        References:
            [EQ-INF-ELICIT-007]. Expert ``e`` puts mass ``w_e p_j`` on bin ``j``.

        """
        total = sum(mpmath.mpf(w) for w in weights)
        parts = []
        for weight, row in zip(weights, rows, strict=True):
            edges = (bounds[0], *row, bounds[1])
            for mass, a, b in zip(self.BIN_MASSES, edges, edges[1:], strict=False):
                mean, variance = exact_bin_moments(a, b)
                parts.append((mpmath.mpf(weight) / total * mass, mean, variance))
        mean = sum(w * m for w, m, _ in parts)
        variance = sum(w * (v + (m - mean) ** 2) for w, m, v in parts)
        return mean, variance

    def test_narrow_bins_at_several_scales(self) -> None:
        """Mean and variance of the law match mpmath for narrow bins."""
        for scale in (1.0, 1e8, 1e-8):
            with self.subTest(scale=scale):
                step = scale * 1e-6
                rows = (
                    (scale, scale + step, scale + 2 * step),
                    (scale + 0.5 * step, scale + 1.5 * step, scale + 3 * step),
                )
                bounds = (scale - step, scale + 4 * step)
                weights = (1.0, 3.0)
                law = cooke_decision_maker_law(
                    weights, rows, bounds, background="log-uniform"
                )
                mean, variance = self.exact_mixture(weights, rows, bounds)
                self.assertLess(relative_error(law.mean, mean), 1e-12)
                self.assertGreater(law.variance, 0.0)
                self.assertLess(relative_error(law.variance, variance), 1e-9)

    def test_wide_bins(self) -> None:
        """The wide-bin case keeps agreeing with mpmath."""
        rows = ((2.0, 5.0, 40.0), (1.5, 9.0, 60.0))
        bounds = (1.0, 100.0)
        weights = (2.0, 1.0)
        law = cooke_decision_maker_law(weights, rows, bounds, background="log-uniform")
        mean, variance = self.exact_mixture(weights, rows, bounds)
        self.assertLess(relative_error(law.mean, mean), 1e-13)
        self.assertLess(relative_error(law.variance, variance), 1e-12)


class FittedUniformContainsTheStatements(unittest.TestCase):
    """A uniform law fitted by least squares must contain every elicited value."""

    def test_value_below_the_fitted_interval_is_refused(self) -> None:
        """The reported statements give a fit whose lower end is above 0."""
        with self.assertRaises(ValueError) as caught:
            fit_from_quantiles("uniform", (0.1, 0.5, 0.9), (0.0, 10.0, 10.5))
        self.assertIn("does not contain", str(caught.exception))
        self.assertIn("0.0 at probability 0.1", str(caught.exception))
        self.assertNotIn("10.0 at", str(caught.exception))

    def test_value_above_the_fitted_interval_is_refused(self) -> None:
        """The mirror image is refused and names the upper statement."""
        with self.assertRaises(ValueError) as caught:
            fit_from_quantiles("uniform", (0.1, 0.5, 0.9), (-10.5, -10.0, 0.0))
        self.assertIn("0.0 at probability 0.9", str(caught.exception))

    def test_consistent_statements_still_fit_exactly(self) -> None:
        """Quantiles of Uniform(c, c + s) give back c and c + s at every scale."""
        for shift in (-1e6, -3.0, 0.0, 2.5, 1e6):
            for width in (1e-6, 1.0, 40.0, 1e6):
                probabilities = (0.1, 0.5, 0.9)
                values = tuple(shift + width * p for p in probabilities)
                with self.subTest(shift=shift, width=width):
                    fit = fit_from_quantiles("uniform", probabilities, values)
                    parameters = dict(fit.parameters)
                    self.assertAlmostEqual(
                        parameters["lower"], shift, delta=1e-9 * (abs(shift) + width)
                    )
                    self.assertAlmostEqual(
                        parameters["upper"],
                        shift + width,
                        delta=1e-9 * (abs(shift) + width),
                    )

    def test_comparison_lists_the_refusal_as_skipped(self) -> None:
        """A comparison skips the uniform family with the reason, not silently."""
        comparison = compare_elicited_fits(
            (0.1, 0.5, 0.9), (0.0, 10.0, 10.5), families=("uniform", "normal")
        )
        self.assertEqual([fit.family for fit in comparison.fits], ["normal"])
        skipped = dict(comparison.skipped)
        self.assertIn("does not contain", skipped["uniform"])


class FitsAtEveryMagnitude(unittest.TestCase):
    """Scale families fit a rescaled copy of a problem that works."""

    SCALES = (1e-200, 1e-150, 1e-50, 1.0, 1e50, 1e150, 1e200)
    PROBABILITIES = (0.1, 0.5, 0.9)

    def test_lognormal_recovers_the_generating_law(self) -> None:
        """Quantiles of LogNormal(ln s + 0.3, 0.5) give mu and sigma back."""
        for scale in self.SCALES:
            values = tuple(scale * math.exp(0.3 + 0.5 * z) for z in (-Z90, 0.0, Z90))
            with self.subTest(scale=scale):
                fit = fit_from_quantiles("lognormal", self.PROBABILITIES, values)
                parameters = dict(fit.parameters)
                self.assertAlmostEqual(
                    parameters["mu"], math.log(scale) + 0.3, delta=1e-9
                )
                self.assertAlmostEqual(parameters["sigma"], 0.5, delta=1e-9)

    def test_two_pair_lognormal_closed_form(self) -> None:
        """Two pairs give mu = mean of the logs and sigma = log gap / (2 z)."""
        for scale in self.SCALES:
            low, high = 2.0 * scale, 8.0 * scale
            with self.subTest(scale=scale):
                fit = fit_from_quantiles("lognormal", (0.1, 0.9), (low, high))
                parameters = dict(fit.parameters)
                self.assertAlmostEqual(
                    parameters["mu"],
                    0.5 * (math.log(low) + math.log(high)),
                    delta=1e-12 * max(1.0, abs(math.log(scale))),
                )
                self.assertAlmostEqual(
                    parameters["sigma"], math.log(4.0) / (2.0 * Z90), delta=1e-12
                )

    def test_weibull_recovers_the_generating_law(self) -> None:
        """Quantiles of Weibull(2, s) give shape 2 and scale s back."""
        for scale in self.SCALES:
            values = tuple(
                scale * math.sqrt(-math.log1p(-p)) for p in self.PROBABILITIES
            )
            with self.subTest(scale=scale):
                fit = fit_from_quantiles("weibull", self.PROBABILITIES, values)
                parameters = dict(fit.parameters)
                self.assertAlmostEqual(parameters["shape"], 2.0, delta=1e-6)
                self.assertAlmostEqual(parameters["scale"] / scale, 1.0, delta=1e-6)

    def test_gamma_recovers_the_exponential_law(self) -> None:
        """Quantiles of Exponential(rate 1/s) give shape 1 and rate 1/s back."""
        for scale in self.SCALES:
            values = tuple(-scale * math.log1p(-p) for p in self.PROBABILITIES)
            with self.subTest(scale=scale):
                fit = fit_from_quantiles("gamma", self.PROBABILITIES, values)
                parameters = dict(fit.parameters)
                self.assertAlmostEqual(parameters["shape"], 1.0, delta=1e-6)
                self.assertAlmostEqual(parameters["rate"] * scale, 1.0, delta=1e-6)

    def test_misfit_is_not_lost_to_overflow_or_underflow(self) -> None:
        """A normal fit of inexact statements reports a finite non-zero misfit."""
        for scale in (1e-200, 1.0, 1e200):
            values = (1.0 * scale, 2.2 * scale, 4.0 * scale)
            with self.subTest(scale=scale):
                fit = fit_from_quantiles("normal", self.PROBABILITIES, values)
                reference = fit_from_quantiles(
                    "normal", self.PROBABILITIES, (1.0, 2.2, 4.0)
                )
                self.assertTrue(math.isfinite(fit.misfit))
                self.assertAlmostEqual(
                    fit.misfit / (scale * reference.misfit), 1.0, delta=1e-9
                )

    def test_unrepresentable_law_names_the_magnitude(self) -> None:
        """Statements whose fitted law has quantiles beyond the float range refuse."""
        with self.assertRaises(ValueError) as caught:
            fit_from_quantiles("lognormal", (0.1, 0.9), (1e-300, 1e300))
        self.assertIn("magnitude of values", str(caught.exception))


class PoolsAtEveryMagnitude(unittest.TestCase):
    """Pools are scale free in the spread of the laws and in the weights."""

    def test_normal_pool_of_scaled_laws(self) -> None:
        """Pool of N(0, s) and N(3 s, 2 s), weights 1:3, is N(9/7 s, s/sqrt(7/16))."""
        for sigma in (1e-200, 1e-160, 1e-100, 1.0, 1e100, 1e160, 1e200):
            laws = [Normal(0.0, sigma), Normal(3.0 * sigma, 2.0 * sigma)]
            with self.subTest(sigma=sigma):
                pooled = logarithmic_opinion_pool(laws, [1.0, 3.0])
                self.assertAlmostEqual(
                    pooled.mu / (9.0 / 7.0 * sigma), 1.0, delta=1e-13
                )
                self.assertAlmostEqual(
                    pooled.sigma / (sigma / math.sqrt(0.4375)), 1.0, delta=1e-13
                )

    def test_weights_are_scale_free(self) -> None:
        """Weights 1e308:1e308 and 1e-300:1e-300 mean one half each."""
        laws = [Normal(0.0, 1.0), Normal(1.0, 1.0)]
        for weight in (1e308, 1e-300, 5e-324):
            with self.subTest(weight=weight):
                mixture = linear_opinion_pool(laws, [weight, weight])
                self.assertEqual(mixture.weights, (0.5, 0.5))
                self.assertAlmostEqual(
                    logarithmic_opinion_pool(laws, [weight, weight]).mu,
                    0.5,
                    delta=1e-15,
                )
                self.assertAlmostEqual(
                    quantile_average(laws, [weight, weight]).mu, 0.5, delta=1e-15
                )

    def test_weight_below_the_float_range_of_the_largest(self) -> None:
        """The linear pool refuses a weight that normalises to zero, naming weights."""
        laws = [Normal(0.0, 1.0), Normal(1.0, 1.0)]
        with self.assertRaises(ValueError) as caught:
            linear_opinion_pool(laws, [5e-324, 1e308])
        self.assertIn("weights span more than the float range", str(caught.exception))
        pooled = logarithmic_opinion_pool(laws, [5e-324, 1e308])
        self.assertAlmostEqual(pooled.mu, 1.0, delta=1e-15)

    def test_closed_form_pool_still_validates_its_arguments(self) -> None:
        """The tail and panels_per_law are checked when every law is normal."""
        laws = [Normal(0.0, 1.0), Normal(1.0, 1.0)]
        for kwargs in (
            {"tail": 5.0},
            {"tail": 0.0},
            {"panels_per_law": 1},
            {"panels_per_law": 4.9},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    logarithmic_opinion_pool(laws, **kwargs)
        pooled = logarithmic_opinion_pool(laws, panels_per_law=100.0)
        self.assertAlmostEqual(pooled.mu, 0.5, delta=1e-15)


class CookeAtEveryMagnitude(unittest.TestCase):
    """The Cooke routines are scale free in weights, scores and values."""

    def test_intrinsic_range_beyond_the_float_range(self) -> None:
        """A log-uniform range that overflows is refused naming the arguments."""
        with self.assertRaises(ValueError) as caught:
            cooke_intrinsic_ranges([[(1e300, 1e305, 1e308)]], background="log-uniform")
        self.assertIn("expert_quantiles", str(caught.exception))

    def test_intrinsic_range_at_a_large_scale_that_fits(self) -> None:
        """The same quantiles at a smaller magnitude give the extended range."""
        ((lower, upper),) = cooke_intrinsic_ranges(
            [[(1e100, 1e102, 1e104)]], overshoot=0.1, background="log-uniform"
        )
        self.assertAlmostEqual(math.log10(lower), 100.0 - 0.4, delta=1e-12)
        self.assertAlmostEqual(math.log10(upper), 104.0 + 0.4, delta=1e-12)

    def test_decision_maker_weights_are_scale_free(self) -> None:
        """Weights 1e308:1e308 and 1:1 give the same law."""
        rows = [(1.0, 2.0, 3.0), (1.5, 2.5, 3.5)]
        big = cooke_decision_maker_law([1e308, 1e308], rows, (0.5, 4.0))
        unit = cooke_decision_maker_law([1.0, 1.0], rows, (0.5, 4.0))
        self.assertEqual(big.weights, unit.weights)
        self.assertEqual(big.mean, unit.mean)

    def test_cooke_weights_of_subnormal_calibration(self) -> None:
        """Calibration scores 1:3 near the smallest float keep their ratio."""
        weights = cooke_weights([5e-324, 1.5e-323], [0.25, 0.25], 0.0)
        self.assertAlmostEqual(weights[0], 0.25, delta=1e-15)
        self.assertAlmostEqual(weights[1], 0.75, delta=1e-15)

    def test_cooke_weights_of_tiny_scores(self) -> None:
        """Scores of 1e-200 give the weights of the same scores scaled up."""
        for scale in (1e-200, 1e-100, 1.0):
            with self.subTest(scale=scale):
                weights = cooke_weights([scale, scale], [scale, 3.0 * scale], 0.0)
                self.assertAlmostEqual(weights[0], 0.25, delta=1e-15)
                self.assertAlmostEqual(weights[1], 0.75, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
