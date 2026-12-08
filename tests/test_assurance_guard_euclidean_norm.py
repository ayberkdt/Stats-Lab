"""The Euclidean norm of a vector whose squares leave the range of a double.

The norm of a vector is representable whenever its largest component is,
up to a factor of the square root of the length. The squares of the
components are not: they overflow above about ``1.3e154`` and lose their
last bits below about ``1.5e-154``. The expected values here are exact:
the sum of the squares is formed in rational arithmetic and the returned
number is required to be within one unit in the last place of its root.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.core._dense import euclidean_norm

_ORDINARY = (
    (3.0, 4.0),
    (1.0,),
    (0.1, -0.2, 0.3, -0.4, 0.5),
    (1e-3, 2.5e4, -7.0, 0.125),
    (1e100, -2e100, 3e99),
    (1e-100, 2e-100, -3e-101),
    (123456.789, -0.000123, 42.0, 1e7, -1e-7, 5.5),
)

_PATTERN = (0.75, -1.5, 2.25, 0.3125, -3.0, 1.125, 0.5625)


def _within_one_unit(result: float, values: Sequence[float]) -> bool:
    """Return whether ``result`` is within one unit in the last place of the norm."""
    exact = sum(Fraction(v) ** 2 for v in values)
    below = Fraction(math.nextafter(result, 0.0))
    above = Fraction(math.nextafter(result, math.inf))
    return below * below < exact < above * above


def _scaled(exponent: int) -> tuple[float, ...]:
    """Return the test pattern multiplied by ``2**exponent``, which is exact."""
    return tuple(math.ldexp(v, exponent) for v in _PATTERN)


class OrdinaryRangeTests(unittest.TestCase):
    """Where the squares are representable the norm is the root of their exact sum."""

    def test_ordinary_vectors_are_evaluated_from_the_sum_of_squares(self) -> None:
        """The value equals the correctly rounded sum of the squares, then its root."""
        for values in _ORDINARY:
            with self.subTest(values=values):
                expected = math.sqrt(math.fsum(v * v for v in values))
                self.assertEqual(euclidean_norm(values), expected)
                self.assertTrue(_within_one_unit(euclidean_norm(values), values))

    def test_three_four_five(self) -> None:
        """A Pythagorean triple has an exact norm."""
        self.assertEqual(euclidean_norm((3.0, 4.0)), 5.0)
        self.assertEqual(euclidean_norm((-5.0, 12.0)), 13.0)

    def test_zero_and_empty_vectors(self) -> None:
        """A vector without a nonzero component has norm zero."""
        self.assertEqual(euclidean_norm(()), 0.0)
        self.assertEqual(euclidean_norm((0.0, -0.0, 0.0)), 0.0)


class LargeComponentTests(unittest.TestCase):
    """Components whose squares exceed the largest double."""

    def test_the_norm_is_finite_when_it_is_representable(self) -> None:
        """A change of unit by ``2**k`` multiplies the norm by ``2**k``.

        The pattern has a norm near 4.4, so the scaled norm is far inside
        the range for every exponent used.
        """
        reference = euclidean_norm(_PATTERN)
        for exponent in (511, 512, 531, 600, 800, 1000, 1020):
            with self.subTest(exponent=exponent):
                result = euclidean_norm(_scaled(exponent))
                self.assertTrue(math.isfinite(result))
                self.assertEqual(result, math.ldexp(reference, exponent))

    def test_decimal_magnitudes(self) -> None:
        """Vectors of order ``1e160`` to ``1e300`` have a norm of that order."""
        for values in (
            (3e160, 4e160),
            (1e200, -2e200, 2e200),
            (1.5e300, 1e290, -7e299, 2.5e300),
            (1e154, 1e154, 1e154, 1e154),
        ):
            with self.subTest(values=values):
                result = euclidean_norm(values)
                self.assertTrue(math.isfinite(result))
                self.assertTrue(_within_one_unit(result, values))

    def test_a_norm_beyond_the_largest_double_is_infinite(self) -> None:
        """Two components of ``1.5e308`` have a norm of ``2.1e308``: not a double."""
        self.assertEqual(euclidean_norm((1.5e308, 1.5e308)), math.inf)

    def test_an_infinite_component_gives_an_infinite_norm(self) -> None:
        """Infinity is not treated as an overflow of a finite vector."""
        self.assertEqual(euclidean_norm((1.0, math.inf, -2.0)), math.inf)
        self.assertEqual(euclidean_norm((-math.inf,)), math.inf)
        self.assertEqual(euclidean_norm((1e200, math.inf)), math.inf)
        self.assertEqual(euclidean_norm((-math.inf, 1e-200, 1e300)), math.inf)

    def test_not_a_number_is_propagated(self) -> None:
        """A vector with an undefined component has an undefined norm."""
        self.assertTrue(math.isnan(euclidean_norm((1.0, math.nan, 2.0))))
        self.assertTrue(math.isnan(euclidean_norm((1e200, math.nan))))
        self.assertTrue(math.isnan(euclidean_norm((math.nan,))))
        self.assertTrue(math.isnan(euclidean_norm((0.0, math.nan, 0.0))))
        self.assertTrue(math.isnan(euclidean_norm((math.inf, math.nan))))


class SmallComponentTests(unittest.TestCase):
    """Components whose squares are below the smallest normal double."""

    def test_the_norm_keeps_its_digits(self) -> None:
        """The scaled pattern has the scaled norm to the last bit."""
        reference = euclidean_norm(_PATTERN)
        for exponent in (-500, -511, -531, -600, -800, -1000):
            with self.subTest(exponent=exponent):
                self.assertEqual(
                    euclidean_norm(_scaled(exponent)), math.ldexp(reference, exponent)
                )

    def test_squares_that_underflow_to_zero(self) -> None:
        """At ``1e-200`` every square is zero and the norm is not."""
        for values in ((3e-200, 4e-200), (1e-170, -2e-170, 2e-170), (2.5e-300, 1e-300)):
            with self.subTest(values=values):
                result = euclidean_norm(values)
                self.assertGreater(result, 0.0)
                self.assertTrue(_within_one_unit(result, values))

    def test_squares_that_are_subnormal(self) -> None:
        """Near ``1e-158`` the squares are subnormal and hold about thirty bits."""
        for values in (
            (3.3e-158, 4.7e-158, -1.9e-158),
            (1.1e-155, 7.3e-156),
            (2.9e-160, -6.1e-160, 5.3e-160, 1.7e-160),
        ):
            with self.subTest(values=values):
                self.assertTrue(_within_one_unit(euclidean_norm(values), values))

    def test_subnormal_components(self) -> None:
        """The norm of subnormal numbers is formed without a division by zero."""
        smallest = math.ulp(0.0)
        self.assertEqual(
            euclidean_norm((3.0 * smallest, 4.0 * smallest)), 5.0 * smallest
        )


class MixedMagnitudeTests(unittest.TestCase):
    """A large and a small component in one vector."""

    def test_a_negligible_component_does_not_change_the_norm(self) -> None:
        """Next to ``1e200`` a component of one is far below the rounding."""
        self.assertEqual(euclidean_norm((1e200, 1.0)), 1e200)
        self.assertEqual(euclidean_norm((1e-200, 1.0)), 1.0)

    def test_comparable_components_at_the_edge_of_the_squares(self) -> None:
        """Components around ``1e154`` straddle the overflow of the squares."""
        for values in (
            (1.2e154, 1.4e154),
            (9e153, 1.34e154, -1.35e154),
            (1e155, 1e153),
        ):
            with self.subTest(values=values):
                result = euclidean_norm(values)
                self.assertTrue(math.isfinite(result))
                self.assertTrue(_within_one_unit(result, values))


if __name__ == "__main__":
    unittest.main()
