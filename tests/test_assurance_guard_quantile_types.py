"""Hyndman-Fan quantile types must stay finite for finite data.

The expected values are exact rational arithmetic. For a sorted sample
``x_(1) <= ... <= x_(n)`` the interpolating types 4 to 9 evaluate
``x_(j) + g (x_(j+1) - x_(j))`` at the position ``h = alpha + p (n + 1 - alpha
- beta)``, ``j = floor(h)``, ``g = h - j``, with the order statistics clamped
to ``x_(1)`` and ``x_(n)``; type 2 averages ``x_(j)`` and ``x_(j+1)`` where
``n p`` is an integer. The tests redo this with ``fractions.Fraction`` (the
float ``p`` converted exactly) so that no intermediate can overflow, and
compare the rounded result with the library. Probabilities are chosen so that
no position is within rounding of an integer.

Where the textbook float expression does not overflow, the library must return
the same bits as before, so those cases compare with ``==`` against the plain
expression evaluated on the same exact fraction.

References:
    [REF-HYNDMAN-FAN-1996]. The position formulas are those of the
    docstring of ``quantile``.

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.order import quantile, quantiles

EPS = sys.float_info.epsilon
CONTINUOUS = {
    4: (Fraction(0), Fraction(1)),
    5: (Fraction(1, 2), Fraction(1, 2)),
    6: (Fraction(0), Fraction(0)),
    7: (Fraction(1), Fraction(1)),
    8: (Fraction(1, 3), Fraction(1, 3)),
    9: (Fraction(3, 8), Fraction(3, 8)),
}
PROBABILITIES = (0.0, 0.05, 0.3, 0.37, 0.5, 0.61, 0.7, 0.93, 1.0)
BIG = 1e308
HUGE_SAMPLES = (
    [-BIG, BIG],
    [-BIG, 0.0, BIG],
    [-BIG, -BIG, BIG, BIG],
    [-BIG, -1.0, 2.5, BIG],
    [-BIG, -0.5 * BIG, 0.25 * BIG, BIG, BIG],
)


def exact_interpolation(
    ordered: list[float], p: float, kind: int
) -> tuple[Fraction, Fraction, Fraction]:
    """Return ``(x_(j), x_(j+1), g)`` of type ``kind`` as exact rationals.

    References:
        [REF-HYNDMAN-FAN-1996]. The position formula in the module docstring.

    """
    alpha, beta = CONTINUOUS[kind]
    n = len(ordered)
    h = alpha + Fraction(p) * (n + 1 - alpha - beta)
    j = math.floor(h)
    lower = ordered[min(max(j, 1), n) - 1]
    upper = ordered[min(max(j + 1, 1), n) - 1]
    return Fraction(lower), Fraction(upper), h - j


def exact_value(ordered: list[float], p: float, kind: int) -> Fraction:
    """Return the exact interpolated quantile of type ``kind``.

    References:
        [REF-HYNDMAN-FAN-1996]. The position formula in the module docstring.

    """
    lower, upper, g = exact_interpolation(ordered, p, kind)
    return lower + g * (upper - lower)


class InterpolatingTypesOverflowTest(unittest.TestCase):
    """Types 4 to 9 interpolate between order statistics whose span overflows."""

    def test_every_type_is_finite_and_matches_exact_interpolation(self) -> None:
        """The result is within a few roundings of the exact rational value."""
        for kind in sorted(CONTINUOUS):
            for sample in HUGE_SAMPLES:
                for p in PROBABILITIES:
                    with self.subTest(kind=kind, sample=sample, p=p):
                        value = quantile(sample, p, method=kind)
                        exact = exact_value(sample, p, kind)
                        self.assertTrue(math.isfinite(value))
                        scale = max(abs(sample[0]), abs(sample[-1]))
                        self.assertLessEqual(
                            abs(Fraction(value) - exact), 4 * EPS * scale
                        )

    def test_the_reproducer_values(self) -> None:
        """``[-1e308, 1e308]`` at 0.3: closed-form values per type.

        With ``n = 2`` the position is ``alpha + 0.3 (3 - alpha - beta)``, so
        the weight of the upper end is ``h - 1`` for ``h`` in ``[1, 2]`` and
        the value is ``-1e308 + 2e308 (h - 1)``. Types 4 and 6 have
        ``h < 1`` there and return ``x_(1)``, so they are left to the exact
        comparison of the other test.
        """
        expected = {
            5: 0.3 * 2.0 + 0.5 - 1.0,
            7: 0.3,
            8: (1.0 / 3.0) + 0.3 * (3.0 - 2.0 / 3.0) - 1.0,
            9: 0.375 + 0.3 * (3.0 - 0.75) - 1.0,
        }
        for kind, weight in expected.items():
            with self.subTest(kind=kind):
                value = quantile([-BIG, BIG], 0.3, method=kind)
                self.assertLessEqual(
                    abs(value - (-BIG + 2.0 * weight * BIG)), 1e-9 * BIG
                )

    def test_plural_matches_the_singular(self) -> None:
        """``quantiles`` returns the same finite values as repeated calls."""
        sample = [-BIG, 0.0, BIG]
        for kind in range(1, 10):
            with self.subTest(kind=kind):
                many = quantiles(sample, PROBABILITIES, method=kind)
                self.assertEqual(
                    many, tuple(quantile(sample, p, method=kind) for p in PROBABILITIES)
                )
                self.assertTrue(all(math.isfinite(v) for v in many))

    def test_values_without_overflow_are_unchanged(self) -> None:
        """Where ``upper - lower`` is finite the plain expression is returned.

        Type 7 computes its position in floats and is covered by its own
        tests; the probabilities here keep every position off an integer.
        """
        samples = (
            [0.1, 0.7, 2.3, 9.9, 10.5],
            [-1e300, -1e299, 5e299, 1e300],
            [1e-300, 3e-300, 1e-299],
            [-4.5, -4.5, 0.0, 12.25],
        )
        for kind in sorted(set(CONTINUOUS) - {7}):
            for sample in samples:
                for p in (0.0, 0.05, 0.3, 0.37, 0.5, 0.61, 0.93, 1.0):
                    with self.subTest(kind=kind, sample=sample, p=p):
                        lower, upper, g = exact_interpolation(sample, p, kind)
                        low_f, up_f = float(lower), float(upper)
                        alpha, beta = CONTINUOUS[kind]
                        h = alpha + Fraction(p) * (len(sample) + 1 - alpha - beta)
                        weight = float(h - math.floor(h))
                        if weight == 0.0 or low_f == up_f:
                            textbook = low_f
                        else:
                            textbook = low_f + weight * (up_f - low_f)
                        self.assertEqual(quantile(sample, p, method=kind), textbook)


class AveragingTypeOverflowTest(unittest.TestCase):
    """Type 2 averages two order statistics where ``n p`` is an integer."""

    def test_average_of_two_large_values_is_finite(self) -> None:
        """The mean of ``x_(j)`` and ``x_(j+1)`` never overflows."""
        cases = (
            ([BIG, BIG], 0.0, BIG),
            ([-BIG, -BIG], 1.0, -BIG),
            ([-BIG, BIG], 0.5, 0.0),
            ([BIG, BIG, BIG, BIG], 0.5, BIG),
            ([-BIG, -BIG, BIG, BIG], 0.5, 0.0),
            ([1.5 * 1e308, 1.7e308], 0.5, None),
        )
        for sample, p, expected in cases:
            with self.subTest(sample=sample, p=p):
                value = quantile(sample, p, method=2)
                self.assertTrue(math.isfinite(value))
                exact = (
                    Fraction(sample[len(sample) // 2 - 1])
                    + Fraction(sample[len(sample) // 2])
                ) / 2
                if p in (0.0, 1.0):
                    exact = Fraction(sample[0 if p == 0.0 else -1])
                self.assertLessEqual(abs(Fraction(value) - exact), EPS * BIG)
                if expected is not None:
                    self.assertEqual(value, expected)

    def test_average_without_overflow_is_unchanged(self) -> None:
        """Ordinary data give ``0.5 (a + b)`` exactly as before."""
        sample = [0.1, 0.7, 2.3, 9.9]
        self.assertEqual(quantile(sample, 0.5, method=2), 0.5 * (0.7 + 2.3))
        self.assertEqual(quantile(sample, 0.25, method=2), 0.5 * (0.1 + 0.7))


if __name__ == "__main__":
    unittest.main()
