"""Moment functions must be right at every scale and refuse a result out of range.

The expected values are exact: the variance, the standard deviation and the
covariance of ten doubles are rational numbers (the sums of squared and
multiplied deviations from the exact mean divided by ``n`` or ``n - 1``), and
multiplying the data by ``2**k`` multiplies them by ``4**k``, ``2**k`` and
``4**k``. ``Fraction`` converts to the nearest double, so a result below the
smallest normal double is compared with that correctly rounded value to within
two units of the smallest subnormal. A result above the largest double must be
refused with a message that names the quantity and says that it exceeds the
largest double.

References:
    [REF-NIST-EDA, Sections 1.3.5.2 and 1.3.5.12] for the definitions.

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.descriptive import (
    covariance,
    mean,
    pearson_correlation,
    standard_deviation,
    variance,
    z_scores,
)

X = [1.5, -0.25, 3.0, 2.25, -1.75, 0.5, 2.0, 3.5, -0.75, 1.0]
Y = [2.0, 0.5, 2.5, 3.75, -1.0, 1.25, 0.75, 4.0, 0.25, 1.5]
SCALES = (0, 66, -66, 332, -332, 500, -500, 511, -511, 531, -531, 664, -664, 997, -997)
SUBNORMAL_STEP = 5e-324
N = len(X)
FX = [Fraction(v) for v in X]
FY = [Fraction(v) for v in Y]
MEAN_X = sum(FX) / N
MEAN_Y = sum(FY) / N
VAR_X = sum((v - MEAN_X) ** 2 for v in FX) / N
VAR_Y = sum((v - MEAN_Y) ** 2 for v in FY) / N
COV_XY = sum((a - MEAN_X) * (b - MEAN_Y) for a, b in zip(FX, FY, strict=True)) / N


def exact_power(value: Fraction, exponent: int) -> float | None:
    """Return ``value * 2**exponent`` as a double, or ``None`` above the range."""
    try:
        return float(value * Fraction(2) ** exponent)
    except OverflowError:
        return None


def close(got: float, want: float) -> bool:
    """Return whether ``got`` matches ``want`` to ``1e-12`` or two subnormal steps."""
    return abs(got - want) <= max(1e-12 * abs(want), 2 * SUBNORMAL_STEP)


class MomentScaleTests(unittest.TestCase):
    """Variance, covariance and friends agree with exact arithmetic."""

    def test_variance_at_every_scale(self) -> None:
        """The variance is ``4**k`` times the unit variance, or refused by name."""
        for k in SCALES:
            with self.subTest(k=k):
                data = [math.ldexp(v, k) for v in X]
                want = exact_power(VAR_X, 2 * k)
                if want is None:
                    with self.assertRaisesRegex(
                        OverflowError, "variance exceeds the largest double"
                    ):
                        variance(data)
                else:
                    self.assertTrue(close(variance(data), want))

    def test_standard_deviation_at_every_scale(self) -> None:
        """The standard deviation has the unit of the data wherever it is finite."""
        want_unit = math.sqrt(float(VAR_X))
        for k in SCALES:
            with self.subTest(k=k):
                data = [math.ldexp(v, k) for v in X]
                got = standard_deviation(data)
                self.assertLess(abs(got - math.ldexp(want_unit, k)), 1e-12 * got)

    def test_standard_deviation_beyond_the_range_is_refused_by_name(self) -> None:
        """A standard deviation above the largest double raises a named error."""
        big = 0.95 * sys.float_info.max
        with self.assertRaisesRegex(
            OverflowError, "standard deviation exceeds the largest double"
        ):
            standard_deviation([-big, big], ddof=1)

    def test_sample_conventions_follow(self) -> None:
        """``ddof=1`` multiplies by ``n/(n-1)`` at any scale."""
        for k in (-997, 997):
            with self.subTest(k=k):
                data = [math.ldexp(v, k) for v in X]
                want = math.sqrt(float(VAR_X * N / (N - 1)))
                got = standard_deviation(data, ddof=1)
                self.assertLess(abs(got - math.ldexp(want, k)), 1e-12 * got)

    def test_covariance_at_every_scale(self) -> None:
        """The covariance is ``2**(kx+ky)`` times the unit value, or refused by name."""
        for k in SCALES:
            for other in (k, 0, -k):
                with self.subTest(kx=k, ky=other):
                    xs = [math.ldexp(v, k) for v in X]
                    ys = [math.ldexp(v, other) for v in Y]
                    want = exact_power(COV_XY, k + other)
                    if want is None:
                        with self.assertRaisesRegex(
                            ValueError, "covariance exceeds the largest double"
                        ):
                            covariance(xs, ys)
                    else:
                        self.assertTrue(close(covariance(xs, ys), want))

    def test_covariance_just_inside_the_range_is_not_lost(self) -> None:
        """A covariance near ``2**1023`` is returned although its sums overflow."""
        data_x = [math.ldexp(v, 510) for v in X]
        data_y = [math.ldexp(v, 511) for v in Y]
        want = exact_power(COV_XY, 1021)
        assert want is not None
        self.assertTrue(close(covariance(data_x, data_y), want))

    def test_scale_free_quantities(self) -> None:
        """Mean, correlation and z-scores are unaffected by the scale."""
        rho = float(COV_XY) / math.sqrt(float(VAR_X) * float(VAR_Y))
        unit_z = [float(v - MEAN_X) / math.sqrt(float(VAR_X)) for v in FX]
        for k in SCALES:
            with self.subTest(k=k):
                xs = [math.ldexp(v, k) for v in X]
                ys = [math.ldexp(v, -k) for v in Y]
                self.assertLess(
                    abs(mean(xs) - math.ldexp(float(MEAN_X), k)), 1e-12 * abs(mean(xs))
                )
                self.assertLess(abs(pearson_correlation(xs, ys) - rho), 1e-12)
                for got, want in zip(z_scores(xs), unit_z, strict=True):
                    self.assertLess(abs(got - want), 1e-12)


if __name__ == "__main__":
    unittest.main()
