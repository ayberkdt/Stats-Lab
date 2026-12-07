"""Inner products and triangular solves at the edge of the double range.

Two routines are tested on finite input whose intermediate quantities leave
the double range: the inner product ``dot`` when one product overflows while
the sum is representable, and the triangular solves ``solve_lower`` and
``solve_upper`` when a row combines components that overflowed or products
that overflow.

Expected values come from exact rational arithmetic. Every factor used for
an overflowing product is a small integer times a power of two, so each
product is exact and the correctly rounded sum of the products is the
correctly rounded inner product: ``float(Fraction)`` of the exact sum, or an
infinity of its sign when that conversion overflows.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.numerics.linalg.dense import dot, lu_solve, solve_lower, solve_upper


def _exact(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    """Return the correctly rounded inner product, or an infinity of its sign."""
    total = sum(
        (Fraction(a) * Fraction(b) for a, b in zip(left, right, strict=True)),
        Fraction(0),
    )
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


class SingleProductOverflow(unittest.TestCase):
    """One product beyond the range does not make the inner product infinite."""

    def test_overflowing_product_cancelled_by_another_term(self) -> None:
        """Two products beyond the range whose sum is ``2**1020``, infinite or zero.

        The first product is ``(3 * 2**510) * (11 * 2**510)``. With the second
        term ``-(4 * 2**510) * (8 * 2**510)`` the sum is ``2**1020``; with
        ``-(4 * 2**510) * 2**510`` it is ``29 * 2**1020``, beyond the range;
        with the first product negated it is zero. In the last two cases only
        one product is beyond the range: ``17 * 2**1020 - 15 * 2**1020`` is
        ``2**1021``.
        """
        three = math.ldexp(3.0, 510)
        four = math.ldexp(4.0, 510)
        eleven = math.ldexp(11.0, 510)
        cases = (
            ((three, -four), (eleven, math.ldexp(8.0, 510))),
            ((-three, four), (eleven, math.ldexp(8.0, 510))),
            ((three, -four), (eleven, math.ldexp(1.0, 510))),
            ((-three, four), (eleven, math.ldexp(1.0, 510))),
            ((three, -three), (eleven, eleven)),
            (
                (math.ldexp(17.0, 510), -three),
                (math.ldexp(1.0, 510), math.ldexp(5.0, 510)),
            ),
            (
                (-math.ldexp(17.0, 510), three),
                (math.ldexp(1.0, 510), math.ldexp(5.0, 510)),
            ),
        )
        for left, right in cases:
            with self.subTest(left=left, right=right):
                self.assertEqual(dot(left, right), _exact(left, right))

    def test_representable_sum_is_finite(self) -> None:
        """The first case above is the double ``2**1020``; the third is infinite."""
        left = (math.ldexp(3.0, 510), -math.ldexp(4.0, 510))
        right = (math.ldexp(11.0, 510), math.ldexp(8.0, 510))
        self.assertEqual(_exact(left, right), math.ldexp(1.0, 1020))
        self.assertEqual(dot(left, right), math.ldexp(1.0, 1020))
        right = (math.ldexp(11.0, 510), math.ldexp(1.0, 510))
        self.assertEqual(dot(left, right), math.inf)

    def test_one_product_beyond_the_range(self) -> None:
        """Only ``17 * 2**1020`` is beyond the range; the sum is ``2**1021``."""
        left = (math.ldexp(17.0, 510), -math.ldexp(3.0, 510))
        right = (math.ldexp(1.0, 510), math.ldexp(5.0, 510))
        self.assertEqual(left[0] * right[0], math.inf)
        self.assertTrue(math.isfinite(left[1] * right[1]))
        self.assertEqual(dot(left, right), math.ldexp(1.0, 1021))
        self.assertEqual(dot(right, left), math.ldexp(1.0, 1021))

    def test_random_small_integer_mantissas(self) -> None:
        """Random exact products around the top of the range match the oracle."""
        rng = random.Random(20261207)
        for index in range(400):
            size = rng.randint(2, 6)
            left = tuple(
                math.ldexp(float(rng.randint(-31, 31)), rng.randint(490, 512))
                for _ in range(size)
            )
            right = tuple(
                math.ldexp(float(rng.randint(-31, 31)), rng.randint(490, 512))
                for _ in range(size)
            )
            with self.subTest(index=index):
                self.assertEqual(dot(left, right), _exact(left, right))

    def test_single_term_keeps_its_infinity(self) -> None:
        """A lone product beyond the range is an infinity of its sign."""
        self.assertEqual(dot((1.5e308,), (1.5e308,)), math.inf)
        self.assertEqual(dot((1.5e308,), (-1.5e308,)), -math.inf)


class TriangularSolveAtTheRangeEdge(unittest.TestCase):
    """A row of a triangular solve never raises on finite input."""

    def test_difference_of_two_overflowed_components_is_nan(self) -> None:
        """``x3`` and ``x2`` overflow with opposite signs; ``x1`` has no stated value.

        The exact solution of the system has ``x1 = 0``, but the two
        components it is formed from are not doubles, so no value can be
        stated for it: it is ``nan``, and the other two are the infinities of
        their signs. No exception is raised.
        """
        upper = ((1.0, 1.0, 1.0), (0.0, 1e-310, 0.0), (0.0, 0.0, 1e-310))
        solution = solve_upper(upper, (0.0, 1.0, -1.0))
        self.assertTrue(math.isnan(solution[0]))
        self.assertEqual(solution[1:], (math.inf, -math.inf))

    def test_same_system_through_the_lower_solve(self) -> None:
        """The transposed system gives the mirrored answer by forward substitution."""
        lower = ((1e-310, 0.0, 0.0), (0.0, 1e-310, 0.0), (1.0, 1.0, 1.0))
        solution = solve_lower(lower, (1.0, -1.0, 0.0))
        self.assertEqual(solution[:2], (math.inf, -math.inf))
        self.assertTrue(math.isnan(solution[2]))

    def test_partial_sum_beyond_the_range(self) -> None:
        """``x3 = -(1.5e308 + 1.5e308)`` is no double: minus infinity, not an error."""
        lower = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 1.0))
        solution = solve_lower(lower, (1.5e308, 1.5e308, 0.0))
        self.assertEqual(solution, (1.5e308, 1.5e308, -math.inf))

    def test_partial_sum_beyond_the_range_of_a_representable_sum(self) -> None:
        """``x4 = -(a + a - a) = -a``, ``a = 1.5e308``: only a partial sum overflows."""
        a = 1.5e308
        lower = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (1.0, 1.0, -1.0, 1.0),
        )
        self.assertEqual(solve_lower(lower, (a, a, a, 0.0)), (a, a, a, -a))
        upper = tuple(tuple(reversed(row)) for row in reversed(lower))
        self.assertEqual(solve_upper(upper, (0.0, a, a, a)), (-a, a, a, a))

    def test_products_beyond_the_range_that_cancel(self) -> None:
        """Row three is ``c x1 - c x2 + x3 = 0`` with ``c = 3 * 2**520``.

        ``x1 = 5 * 2**510`` and ``x2 = x1 - 2**470``; both products overflow
        and their difference is ``c * 2**470 = 3 * 2**990``, so
        ``x3 = -3 * 2**990`` exactly.
        """
        c = math.ldexp(3.0, 520)
        x1 = math.ldexp(5.0, 510)
        x2 = x1 - math.ldexp(1.0, 470)
        lower = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (c, -c, 1.0))
        expected = -float(Fraction(c) * (Fraction(x1) - Fraction(x2)))
        self.assertEqual(expected, -math.ldexp(3.0, 990))
        self.assertEqual(solve_lower(lower, (x1, x2, 0.0)), (x1, x2, expected))

    def test_overflowed_component_through_a_nonzero_coefficient(self) -> None:
        """An overflowed component enters a later row by the sign of its coefficient."""
        upper = ((1.0, -2.0), (0.0, 1e-310))
        self.assertEqual(solve_upper(upper, (0.0, 1.0)), (math.inf, math.inf))
        self.assertEqual(solve_upper(upper, (0.0, -1.0)), (-math.inf, -math.inf))

    def test_ordinary_systems_are_unchanged(self) -> None:
        """Small integer systems are solved exactly, as before."""
        lower = ((2.0, 0.0, 0.0), (1.0, 4.0, 0.0), (3.0, -1.0, 8.0))
        self.assertEqual(solve_lower(lower, (2.0, 9.0, 17.0)), (1.0, 2.0, 2.0))
        upper = ((2.0, 1.0, 3.0), (0.0, 4.0, -1.0), (0.0, 0.0, 8.0))
        self.assertEqual(solve_upper(upper, (10.0, 6.0, 16.0)), (1.0, 2.0, 2.0))

    def test_general_solve_with_two_overflowing_components(self) -> None:
        """A diagonal system with two components beyond the range has no nan.

        The diagonal is ``(t, 2 t, t)`` with ``t = 2**-1030``, so the middle
        component of ``b = (1, 6 t, -1)`` is exactly 3 and the outer ones are
        ``+-2**1030``, beyond the range.
        """
        tiny = math.ldexp(1.0, -1030)
        matrix = ((tiny, 0.0, 0.0), (0.0, 2.0 * tiny, 0.0), (0.0, 0.0, tiny))
        self.assertEqual(
            lu_solve(matrix, (1.0, 6.0 * tiny, -1.0)), (math.inf, 3.0, -math.inf)
        )


if __name__ == "__main__":
    unittest.main()
