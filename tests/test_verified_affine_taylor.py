"""Tests of affine forms, zonotopes and Taylor models (ADR-0619).

Containment is tested with values of the functions computed by ``mpmath`` with
200 bits at random points and corners, and for reachable sets with solutions
that are integrated separately for switching disturbances.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import mpmath

from uncertis.numerics import admath
from uncertis.numerics.differential_algebra import TruncatedSeries, monomial_basis
from uncertis.numerics.verified import (
    AffineForm,
    Interval,
    TaylorModel,
    Zonotope,
    linear_reachable_sets,
    taylor_model,
)


class _Precise:
    """``mpmath`` with the names of ``admath``."""

    def __getattr__(self, name):
        if name == "hypot":
            return lambda *v: mpmath.sqrt(sum(x * x for x in v))
        if name == "fsum":
            return lambda v: mpmath.fsum(v)
        return getattr(mpmath, name)


PRECISE = _Precise()
FUNCTIONS = (
    lambda m, x, y: (x - y) * (x + y) - x * x + y * y + x * y,
    lambda m, x, y: m.exp(x * y) / (3 + x) - m.sin(x - y),
    lambda m, x, y: m.sqrt(4 + x + y) * m.log(3 + x) - (x * y) ** 3 + m.tanh(x),
    lambda m, x, y: m.hypot(x, y, 2.0) - m.atan2(y, 2 + x) + abs(5 + x) - 1 / (4 - y),
    lambda m, x, y: 2.5 * x - 0.1 + m.fsum([x, y, -x]) - m.erf(y) * m.cos(3 * x),
)


def _boxes(rng: random.Random, count: int):
    for _ in range(count):
        radius = 10 ** rng.uniform(-7, -0.5)
        yield [
            Interval(c - radius, c + radius)
            for c in (rng.uniform(-1, 1), rng.uniform(-1, 1))
        ]


class AffineForms(unittest.TestCase):
    """Enclosures that keep linear dependence."""

    def test_containment(self) -> None:
        """Values at random points of the box lie inside."""
        rng = random.Random(21)
        with mpmath.workprec(200):
            for f in FUNCTIONS:
                for x, y in _boxes(rng, 60):
                    a, b = AffineForm.from_interval(x), AffineForm.from_interval(y)
                    image = f(admath, a, b).to_interval()
                    for _ in range(4):
                        u = rng.choice((x.lo, x.hi, rng.uniform(x.lo, x.hi)))
                        v = rng.choice((y.lo, y.hi, rng.uniform(y.lo, y.hi)))
                        value = f(PRECISE, mpmath.mpf(u), mpmath.mpf(v))
                        self.assertTrue(image.lo <= value <= image.hi)

    def test_dependence_cancels(self) -> None:
        """``x - x`` and ``x + y - x`` lose nothing."""
        x = AffineForm.from_interval(Interval(1, 2))
        y = AffineForm.from_interval(Interval(-1, 1))
        self.assertEqual((x - x).to_interval(), Interval(0, 0))
        self.assertEqual(((x + y) - x).to_interval(), y.to_interval())

    def test_width_for_small_boxes(self) -> None:
        """The error is quadratic, that of intervals is linear."""
        def f(x):
            return x * x - 2 * x * admath.exp(x - 1) + admath.exp(2 * x - 2)

        widths = []
        for radius in (1e-2, 1e-3):
            box = Interval(1 - radius, 1 + radius)
            widths.append(f(AffineForm.from_interval(box)).to_interval().width)
        self.assertGreater(widths[0] / widths[1], 80)

    def test_private_error_is_not_shared(self) -> None:
        """The rounding part never cancels against itself."""
        x = AffineForm(1.0, {}, 0.5)
        difference = (x - x).to_interval()
        self.assertTrue(difference.contains(Interval(-1, 1)))
        self.assertLess(difference.width, 2.0 + 1e-14)

    def test_products_that_vanish(self) -> None:
        """A product below the smallest double keeps an error of its own."""
        tiny = 5e-324
        for form, exact in (
            (AffineForm.from_interval(Interval(-tiny, tiny)), Fraction(tiny) / 2),
            (AffineForm(tiny), Fraction(tiny) / 2),
            (AffineForm(0.0, {}, tiny), Fraction(tiny) / 2),
            (AffineForm(3 * tiny), Fraction(tiny) * 3 / 2),
        ):
            for image in (form * 0.5, 0.5 * form, form * AffineForm(0.5)):
                self.assertTrue(image.to_interval().contains(exact))
        self.assertEqual((AffineForm(0.0) * 0.5).to_interval(), Interval(0, 0))
        self.assertEqual((AffineForm(tiny) * 0.0).to_interval(), Interval(0, 0))

    def test_quotient_by_itself(self) -> None:
        """It is one, unless the form can be zero."""
        x = AffineForm.from_interval(Interval(1, 2))
        self.assertEqual((x / x).to_interval(), Interval(1, 1))
        y = AffineForm.from_interval(Interval(-1, 2))
        with self.assertRaises(ZeroDivisionError):
            y / y

    def test_invalid_coefficients(self) -> None:
        """Infinite coefficients and negative errors are refused."""
        for bad in ((math.inf, {}, 0.0), (0.0, {1: math.nan}, 0.0), (0.0, {}, -1.0)):
            with self.assertRaises(ValueError):
                AffineForm(*bad)


class Zonotopes(unittest.TestCase):
    """Linear maps, sums, support and order reduction."""

    def test_operations_against_vertices(self) -> None:
        """Images of points lie in the image, sums in the sum."""
        rng = random.Random(22)
        z = Zonotope((0.1, -0.2), ((1.0, 0.3), (0.2, -0.5), (0.0, 0.1)))
        w = Zonotope.from_box([(-0.1, 0.3), (0.0, 0.2)])
        matrix = [[0.7, -1.1], [0.4, 0.9]]
        image, total = z.linear_map(matrix), z.minkowski_sum(w)
        for _ in range(200):
            e = [rng.choice((-1, 1)) for _ in range(3)]
            parts = list(zip(z.generators, e, strict=True))
            p = [z.centre[i] + sum(g[i] * s for g, s in parts) for i in (0, 1)]
            q = [rng.uniform(-0.1, 0.3), rng.uniform(0.0, 0.2)]
            d = [rng.gauss(0, 1), rng.gauss(0, 1)]
            moved = [row[0] * p[0] + row[1] * p[1] for row in matrix]
            self.assertLessEqual(
                d[0] * moved[0] + d[1] * moved[1], image.support(d).hi + 1e-15
            )
            both = [p[0] + q[0], p[1] + q[1]]
            self.assertLessEqual(
                d[0] * both[0] + d[1] * both[1], total.support(d).hi + 1e-15
            )

    def test_reduction_contains_the_set(self) -> None:
        """The reduced set has fewer generators and a larger support."""
        rng = random.Random(23)
        z = Zonotope(
            (0.0, 0.0, 0.0),
            tuple(tuple(rng.gauss(0, 1) for _ in range(3)) for _ in range(20)),
        )
        small = z.reduce(3)
        self.assertLessEqual(len(small.generators), 9)
        self.assertEqual(small.interval_hull(), small.reduce(5).interval_hull())
        for _ in range(100):
            d = [rng.gauss(0, 1) for _ in range(3)]
            self.assertGreaterEqual(small.support(d).hi, z.support(d).lo)

    def test_linear_reachability(self) -> None:
        """Solutions with switching disturbances stay in the tubes."""
        rng = random.Random(24)
        matrix = [[0.0, 1.0], [-4.0, -0.4]]
        step, count = 0.05, 60
        sets, tubes = linear_reachable_sets(
            matrix,
            Zonotope.from_box([(0.9, 1.1), (-0.1, 0.1)]),
            [(0.0, 0.0), (-0.1, 0.1)],
            step=step,
            count=count,
        )
        self.assertEqual((len(sets), len(tubes)), (count + 1, count))
        ends = []
        for _ in range(40):
            x = [rng.choice((0.9, 1.1)), rng.choice((-0.1, 0.1))]
            phase = rng.uniform(0, math.tau)
            for k in range(count):
                hull = tubes[k].interval_hull()
                for j in range(5):
                    push = math.copysign(0.1, math.sin(2 * (k + j / 5) * step + phase))
                    x = _oscillator_step(x, push, step / 5)
                    self.assertTrue(_inside(hull, x))
            self.assertTrue(_inside(sets[-1].interval_hull(), x))
            ends.append(x)
        # The set is not much wider than what the disturbances reach.
        width = sets[-1].interval_hull()[0].width
        reached = max(x[0] for x in ends) - min(x[0] for x in ends)
        self.assertLess(width, 1.6 * reached)

    def test_disturbance_during_a_step(self) -> None:
        """A state that only the disturbance moves leaves the ends of the step."""
        start = Zonotope((0.0,), ())
        sets, tubes = linear_reachable_sets(
            [[0.0]], start, [(-1.0, 2.0)], step=0.25, count=3
        )
        for k, (end, tube) in enumerate(zip(sets[1:], tubes, strict=True)):
            low, high = -0.25 * (k + 1), 0.5 * (k + 1)
            for part in (end, tube):
                (side,) = part.interval_hull()
                self.assertTrue(side.contains(low) and side.contains(high), k)

    def test_undisturbed_system_is_the_exponential(self) -> None:
        """Without input the final set is the image under ``exp(A t)``."""
        sets, _ = linear_reachable_sets(
            [[0.0, 1.0], [-1.0, 0.0]], Zonotope((1.0, 0.0), ()), step=0.1, count=10
        )
        hull = sets[-1].interval_hull()
        self.assertTrue(hull[0].contains(math.cos(1.0)))
        self.assertTrue(hull[1].contains(-math.sin(1.0)))
        self.assertLess(hull[0].width, 1e-13)


def _inside(box, point) -> bool:
    """Tell whether every coordinate lies in its interval."""
    return all(b.contains(v) for b, v in zip(box, point, strict=True))


def _oscillator_step(x, push, h):
    """Advance ``x'' = -4 x - 0.4 x' + push`` exactly for a constant push."""
    w = math.sqrt(4 - 0.04)
    a, v = x[0] - push / 4, x[1]
    decay = math.exp(-0.2 * h)
    c, s = math.cos(w * h), math.sin(w * h)
    b = (v + 0.2 * a) / w
    position = decay * (a * c + b * s)
    speed = -0.2 * position + decay * w * (b * c - a * s)
    return [position + push / 4, speed]


class TaylorModels(unittest.TestCase):
    """A polynomial with a proved remainder."""

    def test_containment_for_several_orders(self) -> None:
        """Values lie in the evaluated model and in both bounds."""
        rng = random.Random(25)
        with mpmath.workprec(200):
            for order in (1, 3, 6):
                for f in FUNCTIONS:
                    for x, y in _boxes(rng, 12):
                        model = taylor_model(
                            lambda v, g=f: g(admath, *v), [x, y], order
                        )
                        whole, tight = model.bound(), model.tight_bound()
                        self.assertTrue(whole.contains(tight))
                        for _ in range(4):
                            s = [
                                rng.choice((-1.0, 1.0, rng.uniform(-1, 1)))
                                for _ in range(2)
                            ]
                            point = [
                                mpmath.mpf(v.midpoint) + mpmath.mpf(v.radius) * t
                                for v, t in zip((x, y), s, strict=True)
                            ]
                            value = f(PRECISE, *point)
                            here = model.evaluate(s)
                            self.assertTrue(here.lo <= value <= here.hi)
                            self.assertTrue(tight.lo <= value <= tight.hi)

    def test_remainder_falls_with_the_order(self) -> None:
        """Halving the box divides the remainder by about ``2**(p + 1)``."""
        def f(v):
            return admath.exp(v[0]) * admath.sin(v[0] + 1)

        for order in (2, 4):
            widths = [
                taylor_model(f, [(-r, r)], order).remainder.width for r in (0.2, 0.1)
            ]
            rate = math.log2(widths[0] / widths[1])
            self.assertAlmostEqual(rate, order + 1, delta=0.3)

    def test_range_of_a_cancelling_function(self) -> None:
        """The Bernstein form bounds a range that intervals overestimate."""
        def f(v):
            return (1 - 5 * v[0] + v[0] ** 3 / 3) * admath.exp(-v[0] ** 2)

        values = [f([k / 500]) for k in range(-250, 251)]
        tight = taylor_model(f, [(-0.5, 0.5)], 8).tight_bound()
        self.assertLessEqual(tight.lo, min(values))
        self.assertGreaterEqual(tight.hi, max(values))
        self.assertLess(tight.width, 1.001 * (max(values) - min(values)))

    def test_exact_polynomials_have_no_remainder_beyond_rounding(self) -> None:
        """A cubic is reproduced by a model of order three."""
        model = taylor_model(
            lambda v: v[0] ** 3 - 2 * v[0] * v[1] + 1, [(0, 2), (1, 3)], 3
        )
        self.assertLess(model.remainder.width, 1e-13)
        self.assertIsInstance(model, TaylorModel)
        # x = 1 + s, y = 2 + t: the coefficient of s t is -2.
        self.assertAlmostEqual(float(model.polynomial.coefficients()[(1, 1)]), -2.0)

    def test_basis_with_limits_for_single_variables(self) -> None:
        """Its products drop terms that no bound would cover."""
        boxed = monomial_basis(2, 3, max_degrees=(1, 3))
        with self.assertRaises(ValueError):
            TaylorModel(TruncatedSeries(boxed, {(1, 0): 1.0}), Interval(0))

    def test_order_too_low_for_the_function(self) -> None:
        """Terms above the order are inside the remainder."""
        model = taylor_model(lambda v: v[0] ** 4, [(-1, 1)], 2)
        self.assertTrue(model.bound().contains(Interval(0, 1)))
        self.assertTrue(model.evaluate([1.0]).contains(1.0))

    def test_domain(self) -> None:
        """A divisor with a zero and a point outside the box are refused."""
        with self.assertRaises(ZeroDivisionError):
            taylor_model(lambda v: 1 / v[0], [(-1, 1)], 3)
        with self.assertRaises(ValueError):
            taylor_model(lambda v: v[0], [(-1, 1)], 3).evaluate([1.5])
        with self.assertRaises(ValueError):
            taylor_model(lambda v: abs(v[0]), [(-1, 1)], 3)
        with self.assertRaises(ValueError):
            taylor_model(lambda v: v[0], [(0, math.inf)], 3)


if __name__ == "__main__":
    unittest.main()
