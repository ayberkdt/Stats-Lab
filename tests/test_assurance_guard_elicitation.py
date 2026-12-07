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

from uncertis.stats.inference.bayesian.elicitation import (
    _LogUniformBin,
    compare_elicited_fits,
    cooke_decision_maker_law,
    fit_from_quantiles,
)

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


if __name__ == "__main__":
    unittest.main()
