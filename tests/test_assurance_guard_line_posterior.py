"""The posterior of a straight line does not depend on where the abscissae lie.

Moving every abscissa by the same amount changes the intercept and leaves
the slope, the residuals and therefore the variance of the slope as they
were. The expected values are the least-squares quantities in rational
arithmetic, formed from the data as given.
"""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.uq.bayesian.correlated import straight_line_posterior

_X = (0.5, 1.5, 2.25, 3.0, 4.0, 5.25, 6.0, 7.0)
_Y = (1.0, 2.0, 3.25, 3.75, 5.0, 5.75, 7.25, 8.0)
_OFFSETS = (0.0, 2.0**20, 2.0**30, 2.0**40, -(2.0**40), 2.0**45)


def _exact(
    x: Sequence[float], y: Sequence[float]
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return slope, intercept, residual variance and the sum of squares of ``x``."""
    xs = [Fraction(v) for v in x]
    ys = [Fraction(v) for v in y]
    n = len(xs)
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((v - xbar) ** 2 for v in xs)
    slope = sum((u - xbar) * (v - ybar) for u, v in zip(xs, ys, strict=True)) / sxx
    intercept = ybar - slope * xbar
    rss = sum((v - intercept - slope * u) ** 2 for u, v in zip(xs, ys, strict=True))
    return slope, intercept, rss / (n - 2), sxx


class AbscissaOffsetTests(unittest.TestCase):
    """The data are multiples of 1/4, so every shifted abscissa is exact."""

    def test_slope_and_its_variance_do_not_move(self) -> None:
        """The variance of the slope is the residual variance over ``Sxx``."""
        for offset in _OFFSETS:
            with self.subTest(offset=offset):
                x = tuple(v + offset for v in _X)
                slope, _, variance, sxx = _exact(x, _Y)
                posterior = straight_line_posterior(x, _Y)
                self.assertAlmostEqual(
                    posterior.means[1] / float(slope), 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    posterior.covariance[1][1] / float(variance / sxx), 1.0, delta=1e-9
                )

    def test_ordinates_moved_as_well(self) -> None:
        """A common offset of the ordinates changes the intercept alone."""
        reference = straight_line_posterior(_X, _Y).covariance[1][1]
        for offset in _OFFSETS:
            with self.subTest(offset=offset):
                x = tuple(v + offset for v in _X)
                y = tuple(v + offset for v in _Y)
                posterior = straight_line_posterior(x, y)
                self.assertAlmostEqual(
                    posterior.covariance[1][1] / reference, 1.0, delta=1e-9
                )

    def test_intercept_and_cross_terms_follow_the_exact_fit(self) -> None:
        """The intercept and its covariances are those of the shifted data."""
        for offset in _OFFSETS:
            with self.subTest(offset=offset):
                x = tuple(v + offset for v in _X)
                slope, intercept, variance, sxx = _exact(x, _Y)
                n = len(x)
                xbar = sum(Fraction(v) for v in x) / n
                posterior = straight_line_posterior(x, _Y)
                scale = max(1.0, abs(offset))
                self.assertAlmostEqual(
                    posterior.means[0], float(intercept), delta=1e-9 * scale
                )
                expected_cross = float(-variance * xbar / sxx)
                self.assertAlmostEqual(
                    posterior.covariance[0][1], expected_cross, delta=1e-9 * scale
                )
                expected_first = float(variance * (Fraction(1, n) + xbar * xbar / sxx))
                self.assertAlmostEqual(
                    posterior.covariance[0][0] / expected_first, 1.0, delta=1e-9
                )

    def test_known_sigma_is_unaffected(self) -> None:
        """With a stated error deviation the residuals are not used."""
        for offset in _OFFSETS:
            with self.subTest(offset=offset):
                x = tuple(v + offset for v in _X)
                _, _, _, sxx = _exact(x, _Y)
                posterior = straight_line_posterior(x, _Y, sigma=0.5)
                self.assertAlmostEqual(
                    posterior.covariance[1][1] / float(Fraction(1, 4) / sxx),
                    1.0,
                    delta=1e-12,
                )


class OrdinaryRangeTests(unittest.TestCase):
    """Near the origin the result is the textbook fit."""

    def test_exact_line_has_no_residual_variance(self) -> None:
        """Points on ``y = 1 + 2 x`` give a slope of two and a zero variance."""
        x = (0.0, 1.0, 2.0, 3.0)
        posterior = straight_line_posterior(x, tuple(1.0 + 2.0 * v for v in x))
        self.assertEqual(posterior.means, (1.0, 2.0))
        self.assertEqual(posterior.covariance[1][1], 0.0)

    def test_reference_fit(self) -> None:
        """The fit of the test data agrees with rational arithmetic."""
        slope, intercept, variance, sxx = _exact(_X, _Y)
        posterior = straight_line_posterior(_X, _Y)
        self.assertAlmostEqual(posterior.means[0], float(intercept), delta=1e-13)
        self.assertAlmostEqual(posterior.means[1], float(slope), delta=1e-13)
        self.assertAlmostEqual(
            posterior.covariance[1][1], float(variance / sxx), delta=1e-15
        )


if __name__ == "__main__":
    unittest.main()
