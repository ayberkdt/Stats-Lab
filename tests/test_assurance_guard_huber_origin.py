"""The Huber location estimate must follow the origin of the readings.

Moving every reading by one constant moves the estimate by that constant and
leaves the scale, the weights, the standard error and the number of
iterations unchanged. The readings are multiples of 1/1024, so each shifted
copy is an exact double.

The expected estimate does not come from the iteration under test: the Huber
estimate is the root of ``f(mu) = sum psi((x_i - mu) / s)`` with
``psi(r) = max(-k, min(k, r))``, which is continuous and non-increasing, so a
bisection in exact rational arithmetic finds it, and the scale ``s`` is the
scaled MAD ``1.4826 med |x - med x|`` evaluated with exact rationals.

References:
    [EQ-MEAS-QC-004], [REF-HUBER-1964]. The estimating equation of the
    M-estimate of location with known scale.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.data.quality import huber_location

UNITS = [1523, -2210, 3891, -402, 77, 2950, -3120, 1004, -1777, 3302, -655, 8418]
SAMPLE = [v / 1024.0 for v in UNITS]
EPS = 2.0**-52
K = 1.5
MAD_CONSTANT = Fraction("1.4826")


def exact_median(values: list[Fraction]) -> Fraction:
    """Return the median of exact rationals (mean of the middle pair)."""
    ordered = sorted(values)
    n = len(ordered)
    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2


def exact_huber(values: list[float], k: float) -> tuple[Fraction, Fraction]:
    """Return the exact Huber estimate and scale by bisection.

    References:
        [EQ-MEAS-QC-004].

    """
    exact = [Fraction(v) for v in values]
    med = exact_median(exact)
    scale = MAD_CONSTANT * exact_median([abs(v - med) for v in exact])
    bound = Fraction(k)

    def total(mu: Fraction) -> Fraction:
        """Return ``sum psi((x - mu) / s)``."""
        return sum(max(-bound, min(bound, (v - mu) / scale)) for v in exact)

    low, high = min(exact), max(exact)
    for _ in range(200):
        mid = (low + high) / 2
        if total(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2, scale


class HuberOriginTests(unittest.TestCase):
    """``huber_location`` under a common offset and a common unit."""

    def test_unshifted_estimate_is_the_exact_root(self) -> None:
        """The neighbour at the origin, where the old code already worked."""
        root, scale = exact_huber(SAMPLE, K)
        result = huber_location(SAMPLE, k=K)
        self.assertLessEqual(abs(result.estimate - float(root)), 1e-12 * float(scale))
        self.assertAlmostEqual(result.scale / float(scale), 1.0, delta=4 * EPS)

    def test_offsets_move_the_estimate_and_nothing_else(self) -> None:
        """Offsets of either sign up to 2**40 leave everything but the location."""
        base = huber_location(SAMPLE, k=K)
        for shift in (10, 20, 30, 40):
            for sign in (1.0, -1.0):
                offset = sign * 2.0**shift
                values = [offset + v for v in SAMPLE]
                with self.subTest(offset=offset):
                    result = huber_location(values, k=K)
                    root, scale = exact_huber(values, K)
                    tolerance = 2.0 * EPS * abs(offset) + 1e-12 * float(scale)
                    self.assertLessEqual(abs(result.estimate - float(root)), tolerance)
                    self.assertEqual(result.scale, base.scale)
                    self.assertEqual(result.iterations, base.iterations)
                    self.assertEqual(result.weights, base.weights)
                    self.assertEqual(result.standard_error, base.standard_error)

    def test_estimate_satisfies_the_estimating_equation_at_an_offset(self) -> None:
        """Exact ``sum psi`` at the estimate is within the stopping rule."""
        offset = 2.0**40
        values = [offset + v for v in SAMPLE]
        result = huber_location(values, k=K)
        exact = [Fraction(v) for v in values]
        scale = Fraction(result.scale)
        mu = Fraction(result.estimate)
        residual = sum(max(-K, min(K, float((v - mu) / scale))) for v in exact)
        slope = sum(1 for v in exact if abs(float((v - mu) / scale)) <= K)
        self.assertLessEqual(abs(residual), slope * (1e-12 + 2.0 * EPS * offset))

    def test_scale_of_the_unit(self) -> None:
        """Binary scales from 2**-1000 to 2**1000 scale the location and the error."""
        base = huber_location(SAMPLE, k=K)
        for exponent in (-1000, -531, 332, 1000):
            values = [math.ldexp(v, exponent) for v in SAMPLE]
            with self.subTest(exponent=exponent):
                result = huber_location(values, k=K)
                self.assertEqual(result.iterations, base.iterations)
                self.assertAlmostEqual(
                    result.estimate / math.ldexp(base.estimate, exponent),
                    1.0,
                    delta=1e-12,
                )
                self.assertAlmostEqual(
                    result.standard_error / math.ldexp(base.standard_error, exponent),
                    1.0,
                    delta=1e-12,
                )

    def test_values_further_apart_than_the_float_range_are_refused(self) -> None:
        """A spread beyond the largest float gives a ``ValueError`` with its reason."""
        with self.assertRaisesRegex(ValueError, "further apart"):
            huber_location([-1.5e308, -1.5e308, -1.5e308, 1.5e308, 1.5e308])

    def test_zero_scale_is_still_refused(self) -> None:
        """More than half identical values still refuse, at a large offset too."""
        for offset in (0.0, 2.0**40):
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    huber_location([offset + v for v in (1.0, 1.0, 1.0, 2.0, 3.0)])


if __name__ == "__main__":
    unittest.main()
