"""Translated enclosures against the interval class."""

import math
import random
import unittest
from fractions import Fraction

from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.verified import Interval, compiled_enclosure
from uncertis.numerics.verified.interval import enclose_constant

CONSTANTS = [
    0.5,
    2,
    -1.5,
    3,
    0.1,
    Fraction(1, 3),
    Interval(0.1, 0.2),
    0.0,
    1e-300,
    -4.0,
]


def _formula(rng, depth, x):
    """Return a random formula of the entries of x."""
    if depth == 0:
        return rng.choice(x) if rng.random() < 0.7 else rng.choice(CONSTANTS)
    kind = rng.randrange(16)
    a = _formula(rng, depth - 1, x)
    if kind < 6:
        b = _formula(rng, depth - 1, x)
        if kind < 2:
            return a + b
        if kind == 2:
            return a - b
        return a * b if kind < 5 else a / (b * b + 1)
    return [
        lambda: -a,
        lambda: a**2,
        lambda: a**3,
        lambda: (a * a + 0.5) ** 0.7,
        lambda: admath.exp(-a * a),
        lambda: admath.sin(a),
        lambda: abs(a),
        lambda: admath.sqrt(a * a + 1),
        lambda: admath.atan2(a, 1.0 + a * a),
        lambda: 1 / a,
    ][kind - 6]()


def _box(rng):
    """Return a box with points, zeros at the border and wide sides."""
    box = []
    for _ in range(3):
        a = rng.choice((rng.gauss(0.0, 1.0), 0.0, float(rng.randint(-2, 2))))
        width = 10.0 ** rng.uniform(-3.0, 1.0)
        box.append(Interval(a, a + rng.choice((0.0, width))))
    return box


def _run(function):
    """Return bounds or the type of an error."""
    try:
        return [(v.lo, v.hi) for v in function()]
    except (ArithmeticError, ValueError) as error:
        return type(error)


class CompiledEnclosureTests(unittest.TestCase):
    """The translated program performs the same operations."""

    def test_random_formulas(self):
        """Values, slopes and errors equal those of the class to the last bit."""
        rng = random.Random(1)
        errors = 0
        for _ in range(150):
            try:
                program = trace_program(lambda x: _formula(rng, 4, x) + 0 * x[0], 3)
            except (ArithmeticError, ValueError):
                continue  # constants alone leave the domain of a function
            for one in (program, program.gradient()):
                fast = compiled_enclosure(one)
                boxes = [_box(rng) for _ in range(14)]
                for box in boxes:
                    expected = _run(
                        lambda box=box, one=one: [
                            enclose_constant(v)
                            for v in one.evaluate(box, constant=enclose_constant)
                        ]
                    )
                    self.assertEqual(
                        _run(lambda box=box, fast=fast: fast(box)), expected
                    )
                    pairs = [(v.lo, v.hi) for v in box]
                    if isinstance(expected, type):
                        errors += 1
                    else:
                        self.assertEqual(fast.bounds(pairs), expected)
        self.assertGreater(errors, 20)

    def test_infinite_and_huge_bounds(self):
        """Overflow and infinite ends are treated as in the class."""
        program = trace_program(
            lambda x: [x[0] + x[1], x[0] * x[1], x[0] - x[1], x[0] ** 2, 3.0 * x[0]], 2
        )
        fast = compiled_enclosure(program)
        ends = [-math.inf, -1.7e308, -1.0, 0.0, 5e-324, 1.0, 1.7e308, math.inf]
        checked = 0
        for a in ends:
            for b in ends:
                if a > b or a == math.inf or b == -math.inf:
                    continue
                for other in (
                    Interval(-1.7e308, 1.7e308),
                    Interval(0.0),
                    Interval(-2, 3),
                ):
                    box = [Interval(a, b), other]
                    expected = [
                        (v.lo, v.hi)
                        for v in program.evaluate(box, constant=enclose_constant)
                    ]
                    self.assertEqual([(v.lo, v.hi) for v in fast(box)], expected)
                    checked += 1
        self.assertGreater(checked, 80)

    def test_formula_and_program(self):
        """A formula needs the number of its variables."""

        def f(x):
            return x[0] * x[1]

        found = compiled_enclosure(f, 2)
        self.assertEqual((found.dimension, found.outputs), (2, 1))
        for _ in range(12):
            value = found([Interval(1.0, 2.0), Interval(3.0)])[0]
            self.assertEqual((value.lo < 3.0, value.hi > 6.0), (True, True))
        with self.assertRaises(ValueError):
            compiled_enclosure(f)
        with self.assertRaises(ValueError):
            found([Interval(1.0)])


if __name__ == "__main__":
    unittest.main()
