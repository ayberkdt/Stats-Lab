"""Kendall's tau depends on the order of the observations and on nothing else.

A change of the unit of either sample by a positive factor leaves every
comparison between two observations as it was, so the statistic must not
change at all. The expected values are counted here from comparisons of
the observations, without forming a difference or a product.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.uq.modeling.fitting import kendall_tau

_FIRST = (0.5, 1.5, 2.25, 3.0, 4.0, 5.25, 6.0, 7.0)
_SECOND = (1.0, 3.75, 2.0, 3.25, 5.0, 8.0, 7.25, 5.75)
_EXPONENTS = (-1020, -800, -600, -540, -531, -332, 0, 332, 531, 800, 1015)


def _counted_tau(first: Sequence[float], second: Sequence[float]) -> float:
    """Return tau-b from comparisons of the observations alone."""
    concordant = discordant = tied_first = tied_second = 0
    count = len(first)
    for i in range(count):
        for j in range(i + 1, count):
            order_first = (first[j] > first[i]) - (first[j] < first[i])
            order_second = (second[j] > second[i]) - (second[j] < second[i])
            tied_first += order_first == 0
            tied_second += order_second == 0
            if order_first * order_second > 0:
                concordant += 1
            elif order_first * order_second < 0:
                discordant += 1
    pairs = count * (count - 1) // 2
    squared = Fraction(
        (concordant - discordant) ** 2, (pairs - tied_first) * (pairs - tied_second)
    )
    sign = 1.0 if concordant >= discordant else -1.0
    return sign * math.sqrt(squared)


def _scaled(values: Sequence[float], exponent: int) -> tuple[float, ...]:
    """Return the values multiplied by ``2**exponent``, which is exact."""
    return tuple(math.ldexp(v, exponent) for v in values)


class HandCountedTests(unittest.TestCase):
    """Small samples whose pairs can be counted by eye."""

    def test_one_discordant_pair_of_six(self) -> None:
        """``(1,2,3,4)`` against ``(1,3,2,4)``: five pairs agree, one does not."""
        self.assertAlmostEqual(
            kendall_tau((1, 2, 3, 4), (1, 3, 2, 4)), 4.0 / 6.0, delta=1e-15
        )

    def test_ties_in_both_samples(self) -> None:
        """Four concordant pairs, one tie in each sample: ``4 / sqrt(5 * 5)``."""
        self.assertAlmostEqual(
            kendall_tau((1, 1, 2, 3), (1, 2, 2, 4)), 0.8, delta=1e-15
        )

    def test_the_reference_count_agrees_at_scale_one(self) -> None:
        """The second sample has five inversions of 28 pairs: ``(23 - 5) / 28``."""
        self.assertAlmostEqual(
            kendall_tau(_FIRST, _SECOND), _counted_tau(_FIRST, _SECOND), delta=1e-15
        )
        self.assertAlmostEqual(_counted_tau(_FIRST, _SECOND), 18.0 / 28.0, delta=1e-15)


class UnitInvarianceTests(unittest.TestCase):
    """The statistic of rescaled samples is the statistic of the samples."""

    def test_both_samples_rescaled(self) -> None:
        """Products of two differences underflow below about ``1e-162``."""
        reference = kendall_tau(_FIRST, _SECOND)
        for exponent in _EXPONENTS:
            with self.subTest(exponent=exponent):
                result = kendall_tau(
                    _scaled(_FIRST, exponent), _scaled(_SECOND, exponent)
                )
                self.assertEqual(result, reference)

    def test_one_sample_small_and_one_large(self) -> None:
        """The units of the two samples are independent of each other."""
        reference = kendall_tau(_FIRST, _SECOND)
        for small, large in (
            (-1020, 1015),
            (-600, 0),
            (-600, -600),
            (0, -700),
            (900, 100),
        ):
            with self.subTest(small=small, large=large):
                result = kendall_tau(_scaled(_FIRST, small), _scaled(_SECOND, large))
                self.assertEqual(result, reference)

    def test_decimal_units(self) -> None:
        """Samples of order ``1e-200`` are ordered like samples of order one."""
        first = tuple(v * 1e-200 for v in _FIRST)
        second = tuple(v * 1e-180 for v in _SECOND)
        self.assertEqual(kendall_tau(first, second), _counted_tau(first, second))
        self.assertEqual(kendall_tau(first, second), kendall_tau(_FIRST, _SECOND))

    def test_ties_are_kept_at_small_units(self) -> None:
        """Equal observations stay equal; unequal ones do not become ties."""
        first = (1.0, 1.0, 2.0, 3.0, 3.0, 5.0)
        second = (2.0, 1.0, 1.0, 4.0, 6.0, 6.0)
        reference = kendall_tau(first, second)
        self.assertAlmostEqual(reference, _counted_tau(first, second), delta=1e-15)
        for exponent in (-1000, -600, 600):
            with self.subTest(exponent=exponent):
                result = kendall_tau(
                    _scaled(first, exponent), _scaled(second, exponent)
                )
                self.assertEqual(result, reference)

    def test_reversing_one_sample_changes_the_sign(self) -> None:
        """A negative factor turns every concordant pair into a discordant one."""
        reference = kendall_tau(_FIRST, _SECOND)
        for exponent in (-600, 0, 600):
            with self.subTest(exponent=exponent):
                reversed_first = tuple(-v for v in _scaled(_FIRST, exponent))
                self.assertEqual(
                    kendall_tau(reversed_first, _scaled(_SECOND, exponent)), -reference
                )

    def test_perfect_agreement_at_the_smallest_numbers(self) -> None:
        """Subnormal observations in increasing order have a tau of one."""
        smallest = math.ulp(0.0)
        first = tuple(k * smallest for k in (1, 2, 3, 5, 8))
        second = tuple(k * smallest for k in (2, 3, 7, 11, 13))
        self.assertEqual(kendall_tau(first, second), 1.0)
        self.assertEqual(kendall_tau(first, tuple(reversed(second))), -1.0)


if __name__ == "__main__":
    unittest.main()
