"""Tests of outward rounded intervals and their elementary functions (ADR-0619).

The statement under test is containment, so every reference is exact or far more
precise than the result: ``Fraction`` for the four operations and powers,
``mpmath`` with 400 bits for the functions. The sharpness is checked as well,
because the interval ``[-inf, inf]`` contains everything.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import mpmath

from uncertis.numerics import admath
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError
from uncertis.numerics.verified import (
    Interval,
    UndecidedComparisonError,
    evaluate_enclosure,
)
from uncertis.numerics.verified import _elementary as elementary
from uncertis.numerics.verified.interval import extended_quotient

LARGEST = 1.7976931348623157e308
TINY = 5e-324
HARD = (0.0, TINY, 1e-310, 1e-160, 1.0, 1.0 + 2**-52, 3.0, 1e16, 1e160, LARGEST)


def _steps(lo: float, hi: float) -> int:
    """Count the doubles between two bounds, at most three."""
    count = 0
    while lo < hi and count < 3:
        lo = math.nextafter(lo, math.inf)
        count += 1
    return count


def _random_interval(rng: random.Random) -> Interval:
    a, b = (
        rng.choice((-1, 1))
        * (
            rng.choice(HARD)
            if rng.random() < 0.3
            else rng.random() * 10 ** rng.uniform(-12, 12)
        )
        for _ in range(2)
    )
    return Interval(min(a, b), max(a, b))


class Arithmetic(unittest.TestCase):
    """The four operations against exact rational arithmetic."""

    def test_containment_and_sharpness(self) -> None:
        """Containment and sharpness."""
        rng = random.Random(5)
        operations = {
            "add": (lambda a, b: a + b),
            "sub": (lambda a, b: a - b),
            "mul": (lambda a, b: a * b),
            "div": (lambda a, b: a / b),
        }
        for _ in range(4000):
            x, y = _random_interval(rng), _random_interval(rng)
            for name, f in operations.items():
                if name == "div" and y.contains(0.0):
                    continue
                z = f(x, y)
                corners = [
                    f(Fraction(a), Fraction(b))
                    for a in (x.lo, x.hi)
                    for b in (y.lo, y.hi)
                ]
                low, high = min(corners), max(corners)
                where = (name, x, y)
                self.assertTrue(z.lo == -math.inf or Fraction(z.lo) <= low, where)
                self.assertTrue(z.hi == math.inf or Fraction(z.hi) >= high, where)
                # Sums are at most one step outside, products and quotients two.
                inner_lo, inner_hi = z.lo, z.hi
                for _ in range(1 if name in ("add", "sub") else 2):
                    inner_lo = math.nextafter(inner_lo, math.inf)
                    inner_hi = math.nextafter(inner_hi, -math.inf)
                if math.isfinite(z.lo) and abs(z.lo) < LARGEST:
                    self.assertGreaterEqual(Fraction(inner_lo), low, where)
                if math.isfinite(z.hi) and abs(z.hi) < LARGEST:
                    self.assertLessEqual(Fraction(inner_hi), high, where)

    def test_exact_sums_stay_points(self) -> None:
        """Exact sums stay points."""
        self.assertEqual(Interval(0.5) + 0.25, Interval(0.75))
        self.assertEqual(Interval(1e15) - 1, Interval(999999999999999.0))
        self.assertEqual((Interval(1e16) + 1).width, 2.0)

    def test_sums_beside_the_largest_double(self) -> None:
        """The error of a sum is unknown when a step of its computation overflows."""
        for a in (4.4357292792600015e306, 2.05047675357847e307, 1e300, 1.0, 5e-324):
            for b in (LARGEST, math.nextafter(LARGEST, 0.0), 0.75 * LARGEST):
                for x in (a, -a):
                    for y in (b, -b):
                        exact = Fraction(x) + Fraction(y)
                        for z in (
                            Interval(x) + Interval(y),
                            Interval(y) + Interval(x),
                            Interval(x) - Interval(-y),
                        ):
                            self.assertTrue(z.lo <= exact <= z.hi, (x, y, z))
        top = Interval(LARGEST) + LARGEST
        self.assertEqual((top.lo, top.hi), (LARGEST, math.inf))
        half_line = Interval(0.0, math.inf) - Interval(0.0, math.inf)
        self.assertEqual((half_line.lo, half_line.hi), (-math.inf, math.inf))

    def test_decimal_text_and_fractions(self) -> None:
        """Decimal text and fractions."""
        tenth = Interval.parse("0.1")
        self.assertLess(Fraction(tenth.lo), Fraction(1, 10))
        self.assertGreater(Fraction(tenth.hi), Fraction(1, 10))
        self.assertEqual(_steps(tenth.lo, tenth.hi), 1)
        # The double 0.1 is not the number 1/10.
        self.assertEqual(Interval(0.1).width, 0.0)
        third = Interval(Fraction(1, 3))
        self.assertTrue(third.lo < third.hi and third.contains(1 / 3))

    def test_powers(self) -> None:
        """Powers."""
        rng = random.Random(6)
        for _ in range(400):
            x = _random_interval(rng)
            for n in (0, 1, 2, 3, 6, 7, -1, -2, -3):
                if n < 0 and x.contains(0.0):
                    continue
                z = x**n
                points = [Fraction(x.lo), Fraction(x.hi)]
                if n > 0 and n % 2 == 0 and x.contains(0.0):
                    points.append(Fraction(0))
                values = [p**n for p in points]
                self.assertTrue(z.lo == -math.inf or Fraction(z.lo) <= min(values))
                self.assertTrue(z.hi == math.inf or Fraction(z.hi) >= max(values))
        self.assertEqual((Interval(-2, 3) ** 2).lo, 0.0)
        self.assertLess((Interval(-2, 3) * Interval(-2, 3)).lo, -5.9)

    def test_division_by_an_interval_with_zero(self) -> None:
        """Division by an interval with zero."""
        with self.assertRaises(ZeroDivisionError):
            Interval(1) / Interval(-1, 1)
        pieces = extended_quotient(Interval(1, 2), Interval(-1, 4))
        self.assertEqual([p.lo for p in pieces][0], -math.inf)
        self.assertEqual([p.hi for p in pieces][1], math.inf)
        self.assertAlmostEqual(pieces[0].hi, -1.0, delta=1e-15)
        self.assertAlmostEqual(pieces[1].lo, 0.25, delta=1e-15)
        self.assertTrue(pieces[0].contains(-1.0) and pieces[1].contains(0.25))
        self.assertEqual(extended_quotient(Interval(1, 2), Interval(0, 0)), [])

    def test_invalid_bounds(self) -> None:
        """Invalid bounds."""
        for bad in ((2.0, 1.0), (math.nan, 1.0), (0.0, math.nan)):
            with self.assertRaises(ValueError):
                Interval(*bad)
        with self.assertRaises(TypeError):
            Interval("0.1")


class Functions(unittest.TestCase):
    """The elementary functions against ``mpmath`` with 400 bits."""

    RANGES = {
        "exp": (-745.0, 709.0),
        "expm1": (-40.0, 700.0),
        "log": (1e-300, 1e300),
        "log1p": (-0.999, 1e10),
        "sqrt": (0.0, 1e300),
        "sin": (-1e5, 1e5),
        "cos": (-1e5, 1e5),
        "asin": (-1.0, 1.0),
        "acos": (-1.0, 1.0),
        "atan": (-1e6, 1e6),
        "sinh": (-700.0, 700.0),
        "cosh": (-700.0, 700.0),
        "tanh": (-25.0, 25.0),
        "erf": (-6.0, 6.0),
        "erfc": (-6.0, 26.0),
    }

    def test_point_bounds_are_neighbours(self) -> None:
        """Point bounds are neighbours."""
        rng = random.Random(7)
        with mpmath.workprec(400):
            for name, (low, high) in self.RANGES.items():
                bounds = getattr(elementary, f"{name}_bounds")
                exact = getattr(mpmath, name)
                for k in range(120):
                    x = rng.uniform(low, high)
                    if k % 3 == 0:
                        x = max(min(x * 10.0 ** rng.uniform(-9, 0), high), low)
                    with self.subTest(name=name, x=x):
                        lo, hi = bounds(x)
                        value = exact(mpmath.mpf(x))
                        self.assertLessEqual(mpmath.mpf(lo), value)
                        self.assertGreaterEqual(mpmath.mpf(hi), value)
                        self.assertLessEqual(_steps(lo, hi), 1)

    def test_large_arguments_of_the_circular_functions(self) -> None:
        """Large arguments of the circular functions."""
        with mpmath.workprec(1400):
            for x in (1e22, 6.0221e23, 1e100, 1.5e300, LARGEST):
                for name in ("sin", "cos", "tan"):
                    lo, hi = getattr(elementary, f"{name}_bounds")(x)
                    value = getattr(mpmath, name)(mpmath.mpf(x))
                    self.assertTrue(lo <= value <= hi, (name, x))
                    self.assertLessEqual(_steps(lo, hi), 1)

    def test_interval_images(self) -> None:
        """Interval images."""
        rng = random.Random(8)
        names = [n for n in self.RANGES if n not in ("log", "sqrt")]
        with mpmath.workprec(200):
            for name in [*names, "log", "sqrt", "tan"]:
                low, high = self.RANGES.get(name, (-1.5, 1.5))
                low, high = max(low, -30.0), min(high, 30.0)
                for _ in range(60):
                    a, b = sorted(rng.uniform(low, high) for _ in range(2))
                    image = getattr(admath, name)(Interval(a, b))
                    for t in (0.0, 0.31, 0.5, 0.77, 1.0):
                        x = mpmath.mpf(a) + (mpmath.mpf(b) - a) * t
                        value = getattr(mpmath, name)(x)
                        self.assertTrue(image.lo <= value <= image.hi, (name, a, b))

    def test_extremes_inside_the_interval(self) -> None:
        """Extremes inside the interval."""
        self.assertEqual(admath.sin(Interval(1, 2)).hi, 1.0)
        self.assertEqual(admath.cos(Interval(3, 4)).lo, -1.0)
        self.assertEqual(admath.sin(Interval(0, 7)), Interval(-1, 1))
        self.assertEqual(admath.cosh(Interval(-1, 2)).lo, 1.0)
        with self.assertRaises((ValueError, ZeroDivisionError)):
            admath.tan(Interval(1, 2))

    def test_domain_errors(self) -> None:
        """Domain errors."""
        for name, x in (("log", Interval(-1, 1)), ("sqrt", Interval(-1, 1))):
            with self.assertRaises(ValueError):
                getattr(admath, name)(x)
        with self.assertRaises(ValueError):
            admath.asin(Interval(0.5, 1.5))
        with self.assertRaises(AutodiffUnsupportedError):
            admath.gamma(Interval(1, 2)) if hasattr(admath, "gamma") else (
                Interval(1)._admath("gamma", (Interval(1),))
            )

    def test_angle_of_a_point(self) -> None:
        """Angle of a point."""
        with mpmath.workprec(200):
            rng = random.Random(9)
            for _ in range(200):
                y, x = rng.uniform(-3, 3), rng.uniform(-3, 3)
                angle = admath.atan2(Interval(y), Interval(x))
                value = mpmath.atan2(y, x)
                self.assertTrue(angle.lo <= value <= angle.hi)
        self.assertTrue(admath.atan2(Interval(-1, 1), Interval(1)).contains(0.0))

    def test_circle_constant(self) -> None:
        """Circle constant."""
        with mpmath.workprec(200):
            pi = Interval.pi()
            self.assertTrue(pi.lo < mpmath.pi < pi.hi)
            self.assertEqual(_steps(pi.lo, pi.hi), 1)


class Comparisons(unittest.TestCase):
    """A comparison is answered only when it is true for all points."""

    def test_decided_and_undecided(self) -> None:
        """Decided and undecided."""
        self.assertTrue(Interval(1, 2) < 3)
        self.assertFalse(Interval(4, 5) < 3)
        for undecided in (
            lambda: Interval(1, 4) < 3,
            lambda: Interval(1, 4) >= Interval(2, 3),
            lambda: Interval(0, 1) > 0,
        ):
            with self.assertRaises(UndecidedComparisonError):
                undecided()

    def test_a_branch_cannot_be_taken_silently(self) -> None:
        """A branch cannot be taken silently."""
        def clipped(x):
            return x[0] if x[0] > 0 else 0 * x[0]

        self.assertEqual(clipped([Interval(1, 2)]), Interval(1, 2))
        with self.assertRaises(UndecidedComparisonError):
            clipped([Interval(-1, 2)])

    def test_sets(self) -> None:
        """Sets."""
        x = Interval(1, 3)
        self.assertEqual(x.intersection(Interval(2, 5)), Interval(2, 3))
        self.assertIsNone(x.intersection(Interval(4, 5)))
        self.assertEqual(x.hull(7), Interval(1, 7))
        self.assertTrue(x.interior_contains(Interval(1.5, 2)))
        self.assertFalse(x.interior_contains(Interval(1, 2)))
        left, right = x.bisect()
        self.assertEqual((left.lo, left.hi, right.hi), (1.0, right.lo, 3.0))
        self.assertGreaterEqual(x.midpoint + x.radius, x.hi)


class Enclosures(unittest.TestCase):
    """A function on a box."""

    def test_enclosure_contains_all_values(self) -> None:
        """Enclosure contains all values."""
        def f(x):
            return admath.exp(-x[0] * x[1]) * admath.sin(3 * x[0]) / (2 + x[1] ** 2)

        rng = random.Random(10)
        with mpmath.workprec(120):
            for _ in range(100):
                a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
                box = [(a, a + 0.3), (b, b + 0.2)]
                image = evaluate_enclosure(f, box)
                for _ in range(5):
                    x = [mpmath.mpf(rng.uniform(*side)) for side in box]
                    value = (
                        mpmath.exp(-x[0] * x[1])
                        * mpmath.sin(3 * x[0])
                        / (2 + x[1] ** 2)
                    )
                    self.assertTrue(image.lo <= value <= image.hi)

    def test_overestimation_by_dependence(self) -> None:
        """Overestimation by dependence."""
        # x - x is [-1, 1] on [0, 1] in interval arithmetic; that is not an error.
        image = evaluate_enclosure(lambda x: x[0] - x[0] ** 1, [(0, 1)])
        self.assertEqual(image, Interval(-1, 1))


if __name__ == "__main__":
    unittest.main()
