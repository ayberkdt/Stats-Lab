"""Chebyshev series with a proved error against interval arithmetic."""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.numerics import admath
from uncertis.numerics.verified import Interval, smallest_value, verified_series


def exact_sum(coefficients, y) -> Fraction:
    """Return a sum of Chebyshev polynomials with fractions."""
    last, value, total = y, Fraction(1), Fraction(0)
    for c in coefficients:
        total += Fraction(c) * value
        last, value = value, 2 * y * value - last
    return total


FUNCTIONS = {
    "exponential": (admath.exp, -3.0, 2.0),
    "wave": (lambda x: admath.sin(5 * x) * admath.cos(x), -1.0, 2.0),
    "reciprocal": (lambda x: 1 / x, 0.02, 1.0),
    "logarithm": (admath.log, 0.05, 4.0),
    "root": (admath.sqrt, 0.1, 3.0),
    "bell": (lambda x: 1 / (1 + 25 * x * x), -1.0, 1.0),
    "steep": (lambda x: admath.tanh(8 * x), -1.0, 1.0),
}


class SeriesTests(unittest.TestCase):
    """The bounds of a series."""

    def test_the_error_is_a_bound_and_close_to_the_true_one(self) -> None:
        """The sum with fractions, the function in interval arithmetic."""
        rng = random.Random(1)
        for name, (function, a, b) in FUNCTIONS.items():
            for tolerance in (1e-4, 1e-10):
                series = verified_series(
                    function, a, b, tolerance=tolerance, max_degree=200
                )
                centre, radius = Fraction(series.centre), Fraction(series.radius)
                worst, steepest, size = 0.0, 0.0, 0.0
                h = 1e-6 * (b - a)
                for number in range(120):
                    x = Fraction(a) + Fraction(rng.randrange(1025), 1024) * (
                        Fraction(b) - Fraction(a)
                    )
                    value = function(Interval(x))
                    total = exact_sum(series.coefficients, (x - centre) / radius)
                    gap = abs(Fraction(value.midpoint) - total) - Fraction(value.radius)
                    worst = max(worst, float(gap))
                    size = max(size, value.mignitude)
                    if number < 40:
                        x = min(float(x), b - h)
                        rise = (function(Interval(x + h)) - function(Interval(x))) / h
                        steepest = max(steepest, rise.mignitude)
                with self.subTest(name=name, tolerance=tolerance):
                    self.assertLessEqual(worst, series.error)
                    self.assertGreater(worst, series.error / 8)
                    self.assertLess(series.error, 3 * tolerance * series.largest)
                    self.assertLessEqual(size, series.largest)
                    # Difference quotients are values of the derivative.
                    self.assertLessEqual(steepest, series.slope)
                    self.assertGreater(steepest, series.slope / 20)

    def test_enclosures_at_points_and_on_intervals(self) -> None:
        """An enclosure contains the function; outside of the interval it is refused."""
        series = verified_series(admath.exp, 0.0, 1.0)
        for x in (0.0, 0.3, 1.0):
            found = series.enclosure(x)
            self.assertIn(math.exp(x), found + Interval(-1e-15, 1e-15))
            self.assertLess(found.width, 1e-9)
        wide = series.enclosure(Interval(0.5, 0.51))
        self.assertLessEqual(wide.lo, math.exp(0.5))
        self.assertGreaterEqual(wide.hi, math.exp(0.51))
        for wrong in (1.1, Interval(0.5, 2.0)):
            with self.assertRaises(ValueError):
                series.enclosure(wrong)
        with self.assertRaises(TypeError):
            series.enclosure("x")

    def test_a_limit_of_the_degree_is_part_of_the_error(self) -> None:
        """Three terms for an exponential leave an error that is not hidden."""
        series = verified_series(admath.exp, -1.0, 1.0, max_degree=2)
        self.assertEqual(len(series.coefficients), 3)
        # The first term that is missing is 0.0443, the next one 0.0055. Interpolation
        # adds them once more at the ends.
        self.assertGreater(series.error, 0.045)
        self.assertLess(series.error, 0.065)

    def test_functions_without_a_bound_are_refused(self) -> None:
        """Poles, roots of negative numbers, and empty intervals."""
        for function, a, b in (
            (lambda x: 1 / x, -1.0, 1.0),
            (admath.log, 0.0, 1.0),
            (lambda x: x**0.5, -1.0, 1.0),
            (admath.sqrt, 0.0, 1.0),
        ):
            with self.assertRaises((ArithmeticError, ValueError)):
                verified_series(function, a, b)
        for wrong in ((1.0, 1.0), (0.0, math.inf), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                verified_series(admath.exp, *wrong)
        with self.assertRaises(ValueError):
            verified_series(admath.exp, 0.0, 1.0, tolerance=0.0)
        with self.assertRaises(ValueError):
            verified_series(admath.exp, 0.0, 1.0, max_degree=0)


class SmallestValueTests(unittest.TestCase):
    """The proved minimum of a sum."""

    def test_the_bound_is_below_all_values_and_near_the_smallest(self) -> None:
        """Random sums on the whole interval and on parts of it."""
        rng = random.Random(2)
        for number in range(40):
            n = rng.randint(1, 25)
            numbers = [rng.gauss(0, 1) for _ in range(n)]
            a, b = sorted(rng.uniform(-1, 1) for _ in range(2))
            if number % 2:
                a, b = -1.0, 1.0
            floor, places = smallest_value(numbers, a, b)
            values = [
                math.fsum(
                    c * math.cos(k * math.acos(max(-1.0, min(1.0, y))))
                    for k, c in enumerate(numbers)
                )
                for y in [a + (b - a) * i / 2000 for i in range(2001)]
                + [y for _, y in places]
            ]
            size = math.fsum(map(abs, numbers))
            with self.subTest(number=number):
                self.assertLessEqual(floor, min(values) + 1e-13 * size)
                self.assertGreater(floor, min(values) - 1e-8 * (1 + size))
                self.assertTrue(all(a <= y <= b for _, y in places))

    def test_known_minima(self) -> None:
        """Single polynomials, constants, and a double zero."""
        self.assertAlmostEqual(smallest_value([0.0, 0.0, 0.0, 1.0])[0], -1.0, 9)
        self.assertAlmostEqual(smallest_value([3.0])[0], 3.0, 9)
        # (y - 0.3)^2 = 0.59 - 0.6 T_1 + 0.5 T_2.
        floor, places = smallest_value([0.59, -0.6, 0.5])
        self.assertLessEqual(floor, 0.0)
        self.assertGreater(floor, -1e-9)
        self.assertAlmostEqual(places[0][1], 0.3, 4)
        for wrong in ((-1.5, 0.0), (0.5, 0.2), (0.0, 1.5)):
            with self.assertRaises(ValueError):
                smallest_value([1.0, 1.0], *wrong)


if __name__ == "__main__":
    unittest.main()
