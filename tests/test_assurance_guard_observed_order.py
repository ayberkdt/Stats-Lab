"""The observed order must be finite wherever the three values are finite.

The expected orders are computed with exact rational arithmetic on the
floating-point inputs themselves: the differences are formed as
``fractions.Fraction`` values, so no overflow or rounding enters, and the
order is ``log(|c - m| / |m - f|) / log(r)`` taken from the exact numerator
and denominator. A triple built by multiplying ``1, 1.75, 1.9375`` (ratio of
differences 4, order 2 for ``r = 2``) by a scale is checked from ``1e-300`` to
``1e300``, and the extreme triple ``-1e308, 1e308, 1.5e308`` has the closed
form ``log2(2e308 / 5e307) = 2``.

References:
    [REF-ROACHE-1998, Chapters 4-5].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.uq import observed_order_of_accuracy

SCALES = (1e-300, 1e-200, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e200, 1e300)


def exact_order(coarse: float, medium: float, fine: float, ratio: float = 2.0) -> float:
    """Return the order from exact differences of the three float inputs."""
    top = abs(Fraction(coarse) - Fraction(medium))
    bottom = abs(Fraction(medium) - Fraction(fine))
    quotient = top / bottom
    log_quotient = math.log(quotient.numerator) - math.log(quotient.denominator)
    return log_quotient / math.log(ratio)


class ObservedOrderAtExtremeScale(unittest.TestCase):
    """The order is the same function of the values at every finite scale."""

    def test_overflowing_difference_gives_order_two(self) -> None:
        """A coarse difference above the largest float no longer gives ``inf``."""
        order = observed_order_of_accuracy(-1e308, 1e308, 1.5e308)
        self.assertAlmostEqual(order, 2.0, places=12)

    def test_overflowing_fine_difference(self) -> None:
        """An overflowing fine difference gives a finite negative order."""
        order = observed_order_of_accuracy(1.5e308, 1e308, -1e308)
        self.assertAlmostEqual(order, -2.0, places=12)

    def test_scale_sweep_matches_exact_arithmetic(self) -> None:
        """The order of a scaled triple equals the exact one at every scale."""
        for sign in (1.0, -1.0):
            for scale in SCALES:
                with self.subTest(scale=scale, sign=sign):
                    triple = tuple(sign * scale * v for v in (1.0, 1.75, 1.9375))
                    got = observed_order_of_accuracy(*triple)
                    self.assertAlmostEqual(got, exact_order(*triple), places=12)

    def test_values_near_the_largest_float(self) -> None:
        """Triples that straddle zero near the top of the range stay finite."""
        for base in (1.7e308, 1e308, 6e307):
            triple = (-base, base, 0.9 * base)
            with self.subTest(base=base):
                got = observed_order_of_accuracy(*triple)
                self.assertAlmostEqual(got, exact_order(*triple), places=12)

    def test_difference_ratio_beyond_float_range(self) -> None:
        """A ratio of differences beyond ``1e308`` is formed through logs."""
        triple = (1e300, 2e-300, 1e-300)
        got = observed_order_of_accuracy(*triple)
        self.assertTrue(math.isfinite(got))
        self.assertAlmostEqual(got / exact_order(*triple), 1.0, places=12)

    def test_subnormal_differences_keep_their_precision(self) -> None:
        """Differences below the normal range are not rounded to few digits."""
        triple = (1e-310, 1.75e-310, 1.9375e-310)
        got = observed_order_of_accuracy(*triple)
        self.assertAlmostEqual(got, exact_order(*triple), places=9)

    def test_values_that_already_worked_are_bit_identical(self) -> None:
        """The plain formula and the routine agree to the last bit."""
        cases = ((1.0, 1.25, 1.3125), (4.0, 2.5, 1.75), (-3.0, 7.0, 9.5))
        for triple in cases:
            for ratio in (2.0, 3.0):
                with self.subTest(triple=triple, ratio=ratio):
                    plain = math.log(
                        abs(triple[0] - triple[1]) / abs(triple[1] - triple[2])
                    ) / math.log(ratio)
                    got = observed_order_of_accuracy(*triple, refinement_ratio=ratio)
                    self.assertEqual(got, plain)

    def test_equal_values_still_refused(self) -> None:
        """A zero difference is still named as the reason."""
        with self.assertRaises(ValueError):
            observed_order_of_accuracy(1e308, 1e308, -1e308)

    def test_oscillating_triple_returns_absolute_ratio_order(self) -> None:
        """Signs are not examined: ``1, 1.5, 1.25`` has order ``log2(2)``."""
        self.assertEqual(observed_order_of_accuracy(1.0, 1.5, 1.25), 1.0)


if __name__ == "__main__":
    unittest.main()
