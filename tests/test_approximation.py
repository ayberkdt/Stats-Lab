"""Chebyshev series and boundary value problems against closed forms."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics import admath
from uncertis.numerics.approximation import (
    ApproximationError,
    ChebyshevSeries,
    approximate,
    solve_boundary_value_problem,
)
from uncertis.numerics.verified import Interval


class ChebyshevSeriesTests(unittest.TestCase):
    """Calculus with functions."""

    def setUp(self) -> None:
        """Prepare a function with a known integral."""
        self.function = lambda x: math.exp(x) * math.sin(5.0 * x)
        self.integral = lambda x: (
            math.exp(x) * (math.sin(5.0 * x) - 5.0 * math.cos(5.0 * x)) / 26.0
        )
        self.series = approximate(self.function, -1.0, 2.0)

    def test_values(self) -> None:
        """The series agrees with the function to rounding."""
        self.assertLess(self.series.degree, 40)
        for k in range(101):
            x = -1.0 + 0.03 * k
            self.assertAlmostEqual(self.series(x), self.function(x), delta=1e-13)

    def test_calculus(self) -> None:
        """Derivative and integrals agree with the closed forms."""
        slope, area = self.series.derivative(), self.series.antiderivative()
        whole = self.integral(2.0) - self.integral(-1.0)
        self.assertAlmostEqual(self.series.integral(), whole, delta=1e-13)
        for x in (-1.0, -0.3, 0.77, 2.0):
            exact = math.exp(x) * (math.sin(5.0 * x) + 5.0 * math.cos(5.0 * x))
            self.assertAlmostEqual(slope(x), exact, delta=1e-10)
            exact = self.integral(x) - self.integral(-1.0)
            self.assertAlmostEqual(area(x), exact, delta=1e-13)

    def test_arithmetic(self) -> None:
        """Sums, products and scalars act on the function."""
        other = approximate(lambda x: 1.0 / (2.0 + x), -1.0, 2.0)
        mixed = 3.0 - 2.0 * self.series * other + other - 0.5
        for x in (-0.9, 0.1, 1.4):
            exact = 2.5 - 2.0 * self.function(x) / (2.0 + x) + 1.0 / (2.0 + x)
            self.assertAlmostEqual(mixed(x), exact, delta=1e-12)
        with self.assertRaisesRegex(ValueError, "different intervals"):
            self.series + approximate(math.sin, 0.0, 1.0)

    def test_another_arithmetic(self) -> None:
        """A series accepts intervals and gives an enclosure of its range."""
        box = self.series(Interval(0.5, 0.501))
        self.assertTrue(box.lo <= self.function(0.5005) <= box.hi)

    def test_all_roots(self) -> None:
        """Every root in the interval is found, also in a dense cluster."""
        series = approximate(lambda x: math.sin(x * x), 0.0, 12.0)
        roots = series.roots()
        self.assertEqual(len(roots), 1 + math.floor(144.0 / math.pi))
        for k, x in enumerate(roots):
            self.assertAlmostEqual(x, math.sqrt(math.pi * k), delta=1e-10)

    def test_random_polynomials(self) -> None:
        """Prescribed roots come back for factors of very different size."""
        draw = random.Random(5)
        for _ in range(60):
            exact = sorted(draw.uniform(-1.0, 1.0) for _ in range(draw.randint(1, 11)))
            lead = draw.choice((1.0, 1e6, 1e-6))

            def product(x: float, exact=exact, lead=lead) -> float:
                """Return the polynomial with these roots."""
                return lead * math.prod(x - r for r in exact)

            found = approximate(product, -1.0, 1.0).roots()
            self.assertEqual(len(found), len(exact))
            for a, b in zip(found, exact, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-6)

    def test_roots_without_a_change_of_sign(self) -> None:
        """Double roots are found, flat parts are not taken for roots."""
        touching = approximate(lambda x: (x - 0.3) ** 2 * (x + 0.5), -1.0, 1.0)
        self.assertEqual([round(x, 9) for x in touching.roots()], [-0.5, 0.3])
        waves = approximate(lambda x: 1.0 - math.cos(2.0 * math.pi * x), 0.0, 3.0)
        self.assertEqual([round(x, 6) for x in waves.roots()], [0.0, 1.0, 2.0, 3.0])
        bump = approximate(lambda x: math.exp(-200.0 * (x - 0.3) ** 2), 0.0, 1.0)
        self.assertEqual(bump.roots(), ())

    def test_extrema(self) -> None:
        """The largest value is the global one."""
        low, high = approximate(lambda x: x * math.cos(3.0 * x), 0.0, 6.0).extrema()
        grid = [(0.0005 * k) * math.cos(0.0015 * k) for k in range(12001)]
        self.assertAlmostEqual(high[1], max(grid), delta=1e-5)
        self.assertGreaterEqual(high[1], max(grid) - 1e-12)
        self.assertLessEqual(low[1], min(grid) + 1e-12)

    def test_errors(self) -> None:
        """Kinks, poles and empty intervals are refused."""
        with self.assertRaisesRegex(ApproximationError, "split the interval"):
            approximate(abs, -1.0, 1.0, max_degree=256)
        with self.assertRaisesRegex(ValueError, "not finite"):
            approximate(lambda x: math.inf, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "empty"):
            approximate(math.sin, 1.0, 1.0)
        with self.assertRaisesRegex(ArithmeticError, "zero everywhere"):
            ChebyshevSeries(0.0, 1.0, [0.0]).roots()


class BoundaryValueTests(unittest.TestCase):
    """Problems with known solutions."""

    def test_two_solutions_of_one_problem(self) -> None:
        """Both solutions of the problem of Bratu are found from two guesses."""
        lower, upper = [], []
        for start, limit, target in ((1.0, 4.0, lower), (12.0, 8.0, upper)):
            a, b = sorted((start, limit))
            for _ in range(200):
                m = 0.5 * (a + b)
                inside = m - math.sqrt(2.0) * math.cosh(m / 4.0)
                if (inside > 0.0) == (start < limit):
                    b = m
                else:
                    a = m
            target.append(2.0 * math.log(math.cosh(a / 4.0)))
        for guess, exact in (
            ([0.0, 0.0], lower[0]),
            (lambda x: [16.0 * x * (1.0 - x), 16.0 * (1.0 - 2.0 * x)], upper[0]),
        ):
            found = solve_boundary_value_problem(
                lambda x, y: [y[1], -admath.exp(y[0])],
                lambda a, b: [a[0], b[0]],
                0.0,
                1.0,
                guess,
            )
            self.assertAlmostEqual(found(0.5)[0], exact, delta=1e-11)
            self.assertLess(found.residual, 1e-10)
        self.assertGreater(upper[0], 4.0)

    def test_boundary_layer_of_blasius(self) -> None:
        """The wall shear of the flat plate has its known value."""
        found = solve_boundary_value_problem(
            lambda x, y: [y[1], y[2], -0.5 * y[0] * y[2]],
            lambda a, b: [a[0], a[1], b[1] - 1.0],
            0.0,
            12.0,
            lambda x: [x, 1.0 - math.exp(-x), math.exp(-x)],
        )
        self.assertAlmostEqual(found(0.0)[2], 0.332057336215196, delta=1e-11)

    def test_frequency_of_a_cantilever(self) -> None:
        """An unknown parameter gives the first natural frequency of a beam."""
        found = solve_boundary_value_problem(
            lambda x, y, p: [y[1], y[2], y[3], p[0] * y[0]],
            lambda a, b, p: [a[0], a[1], b[2], b[3], b[0] - 1.0],
            0.0,
            1.0,
            lambda x: [x * x, 2.0 * x, 2.0 * (1.0 - x), -2.0],
            parameters=[10.0],
        )
        k = found.parameters[0] ** 0.25
        self.assertAlmostEqual(math.cos(k) * math.cosh(k), -1.0, delta=1e-10)
        self.assertAlmostEqual(k, 1.8751, delta=1e-4)

    def test_layer(self) -> None:
        """A layer of the width one hundredth is resolved by more points."""
        found = solve_boundary_value_problem(
            lambda x, y: [y[1], 100.0 * (y[1] - 1.0)],
            lambda a, b: [a[0], b[0]],
            0.0,
            1.0,
            [0.0, 0.0],
        )
        self.assertGreater(found.degree, 16)
        exact = 0.95 - (math.exp(-5.0) - math.exp(-100.0)) / (1.0 - math.exp(-100.0))
        self.assertAlmostEqual(found(0.95)[0], exact, delta=1e-11)

    def test_errors(self) -> None:
        """Problems without a solution and wrong counts are refused."""
        with self.assertRaises(ArithmeticError):
            solve_boundary_value_problem(
                lambda x, y: [y[1], -4.0 * admath.exp(y[0])],
                lambda a, b: [a[0], b[0]],
                0.0,
                1.0,
                [0.0, 0.0],
            )
        with self.assertRaisesRegex(ValueError, "3 conditions"):
            solve_boundary_value_problem(
                lambda x, y, p: [y[1], -p[0] * y[0]],
                lambda a, b, p: [a[0], b[0]],
                0.0,
                1.0,
                [0.0, 1.0],
                parameters=[9.0],
            )
        with self.assertRaisesRegex(ApproximationError, "not resolved"):
            solve_boundary_value_problem(
                lambda x, y: [y[1], 1e6 * (y[1] - 1.0)],
                lambda a, b: [a[0], b[0]],
                0.0,
                1.0,
                [0.0, 0.0],
                max_degree=32,
            )


if __name__ == "__main__":
    unittest.main()
