"""Models of functions in train form against exact arithmetic and closed forms."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest
from fractions import Fraction
from unittest.mock import patch

from uncertis.numerics import admath
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError
from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import (
    TensorTrain,
    enclosures,
    train_model,
    train_model_from_coefficients,
    train_model_variables,
)
from uncertis.numerics.verified import Interval

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def random_tree(rng, depth, d) -> tuple:
    """Return a random expression in ``d`` variables."""
    if depth == 0 or rng.random() < 0.12:
        if rng.random() < 0.8:
            return ("x", rng.randrange(d))
        return ("c", rng.randint(-128, 128) / 64)
    kind = rng.choice("+ - * * / exp sin tanh sqrt log square cube power".split())
    if kind in "+-*/":
        return (kind, random_tree(rng, depth - 1, d), random_tree(rng, depth - 1, d))
    if kind == "power":
        return (kind, random_tree(rng, depth - 1, d), rng.choice((1.5, -0.75, 2.25)))
    return (kind, random_tree(rng, depth - 1, d))


def evaluated(tree, x):
    """Return the value of an expression for intervals or models."""
    kind = tree[0]
    if kind == "x":
        return x[tree[1]]
    if kind == "c":
        # Constants stay exact also if two of them meet.
        return Interval(tree[1])
    a = evaluated(tree[1], x)
    if kind in "+-*/":
        b = evaluated(tree[2], x)
        return {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "/": lambda: a / (b * b + 0.75),
        }[kind]()
    return {
        "exp": lambda: admath.exp(a * 0.5),
        "sin": lambda: admath.sin(a),
        "tanh": lambda: admath.tanh(a),
        "sqrt": lambda: admath.sqrt(a * a + 0.25),
        "log": lambda: admath.log(a * a + 0.5),
        "square": lambda: a * a,
        "cube": lambda: a**3,
        "power": lambda: (a * a + 0.5) ** tree[2],
    }[kind]()


def exact_polynomial(train, s) -> Fraction:
    """Return the Chebyshev sum with fractions, without library code."""
    row = [Fraction(1)]
    for core, y in zip(train.cores, s, strict=True):
        waves = [Fraction(1), y]
        while len(waves) < len(core):
            waves.append(2 * y * waves[-1] - waves[-2])
        row = [
            sum(
                (
                    p * t * Fraction(core[j][a][b])
                    for a, p in enumerate(row)
                    for j, t in enumerate(waves[: len(core)])
                ),
                Fraction(0),
            )
            for b in range(len(core[0][0]))
        ]
    return row[0]


def chebyshev(n, y):
    """Return ``T_n(y)`` by the recurrence."""
    last, value = y, 1
    for _ in range(n):
        last, value = value, 2 * y * value - last
    return value


def flat_moments(count) -> list[Interval]:
    """Return the mean values of Chebyshev polynomials for the uniform law."""
    return [
        Interval(Fraction(1, 1 - j * j)) if j % 2 == 0 else Interval(0.0)
        for j in range(count)
    ]


class ErrorTests(unittest.TestCase):
    """The bound of the error."""

    def test_random_expressions_stay_within_the_error(self) -> None:
        """The distance to the exact polynomial is at most the reported error.

        The polynomial is evaluated with fractions, the function in interval
        arithmetic at the same point.
        """
        rng = random.Random(1)
        done = tight = 0
        for number in range(90):
            d = rng.randint(1, 3)
            tree = random_tree(rng, rng.randint(2, 4), d)
            box = []
            for _ in range(d):
                a = rng.randint(-96, 64) / 64
                box.append((a, a + rng.choice((1, 8, 64, 100)) / 64))
            options = {
                "tolerance": 10 ** rng.uniform(-12, -3),
                "max_rank": rng.choice((1, 3, 30)),
                "max_degree": rng.choice((4, 12, 30)),
            }
            try:
                with use_backend(rng.choice(BACKENDS)):
                    model = train_model(
                        lambda x, t=tree: evaluated(t, x), box, **options
                    )
            except (ArithmeticError, ValueError):
                continue
            done += 1
            train, whole = model.coefficients, model.bound()
            limit, largest = Fraction(model.error.total), Fraction(0)
            for _ in range(6):
                s = [Fraction(rng.randint(-16, 16), 16) for _ in range(d)]
                x = [
                    Interval(Fraction(a) + (Fraction(b) - Fraction(a)) * (v + 1) / 2)
                    for (a, b), v in zip(box, s, strict=True)
                ]
                value = evaluated(tree, x)
                p = exact_polynomial(train, s)
                low, high = Fraction(value.lo) - p, Fraction(value.hi) - p
                with self.subTest(number=number, tree=tree, s=s):
                    # The interval of the value has a width of some units of rounding.
                    self.assertLessEqual(max(low, -high), limit)
                    self.assertLessEqual(whole.lo, value.hi)
                    self.assertGreaterEqual(whole.hi, value.lo)
                largest = max(largest, min(abs(low), abs(high)))
            tight += largest > limit / 20
        self.assertGreater(done, 70)
        # The bound is not far above what is seen at six points.
        self.assertGreater(tight, done // 2)

    def test_rank_and_degree_limits_make_the_error_larger(self) -> None:
        """What a limit cuts off is part of the error, and nothing is hidden."""

        def function(x):
            return admath.exp(x[0] * x[1]) + admath.sin(2 * x[1] * x[2])

        box = [(-1.0, 1.0)] * 3
        full = train_model(function, box)
        self.assertLess(full.error.total, 1e-7)
        for options in ({"max_rank": 1}, {"max_degree": 2}):
            short = train_model(function, box, **options)
            with self.subTest(options=options):
                self.assertGreater(short.error.truncation + short.error.series, 0.01)
                worst = 0.0
                rng = random.Random(3)
                for _ in range(60):
                    x = [rng.uniform(-1, 1) for _ in box]
                    p = short.polynomial_part().enclosure(x).midpoint
                    f = math.exp(x[0] * x[1]) + math.sin(2 * x[1] * x[2])
                    worst = max(worst, abs(p - f))
                self.assertLess(worst, short.error.total)
                self.assertGreater(worst, short.error.total / 40)

    def test_the_bound_does_not_grow_with_the_number_of_variables(self) -> None:
        """Sums and products of functions of one variable have sharp bounds."""
        for d in (2, 6, 14):
            box = [(0.0, 1.0)] * d
            total = train_model(lambda x: admath.fsum([v * v for v in x]), box)
            with self.subTest(d=d, kind="sum"):
                self.assertLess(total.error.total, 1e-7 * d)
                self.assertGreaterEqual(total.bound().hi, d)
                self.assertLess(total.bound().hi, 1.03 * d)
                self.assertGreater(total.bound().lo, -0.03 * d)

            def product(x):
                found = 1.0
                for v in x:
                    found = found * (1.0 + 0.1 * v)
                return found

            model = train_model(product, [(-1.0, 1.0)] * d)
            with self.subTest(d=d, kind="product"):
                self.assertEqual(max(model.ranks), 1)
                self.assertGreaterEqual(model.bound().hi, 1.1**d)
                self.assertLess(model.bound().hi, 1.1**d * 1.1)
                self.assertLess(model.error.total, 1e-7)

    def test_quotients_roots_and_logarithms_over_wide_ranges(self) -> None:
        """The proof with the inverse function works where a series is long."""
        box = [(0.05, 1.0), (0.5, 2.0)]
        rng = random.Random(4)
        for name, function, reference in (
            ("reciprocal", lambda x: 1 / (x[0] * x[1]), lambda x: 1 / (x[0] * x[1])),
            ("sqrt", lambda x: admath.sqrt(x[0] * x[1]), None),
            ("log", lambda x: admath.log(x[0] * x[1]), None),
            ("power", lambda x: (x[0] * x[1]) ** 0.3, None),
        ):
            for backend in BACKENDS:
                with use_backend(backend):
                    model = train_model(function, box, tolerance=1e-6, max_degree=50)
                size = model.bound().magnitude
                with self.subTest(name=name, backend=backend):
                    self.assertLess(model.error.total, 1e-5 * size)
                    for _ in range(20):
                        x = [rng.uniform(a, b) for a, b in box]
                        points = [Interval(v) for v in x]
                        value = (reference or function)(points)
                        found = model.enclosure(x)
                        self.assertLessEqual(found.lo, value.hi)
                        self.assertGreaterEqual(found.hi, value.lo)

    def test_a_model_is_never_worse_than_an_interval(self) -> None:
        """If the degrees are far too low, the error is that of a constant.

        A reciprocal over a range with the factor 4000 needs several hundred degrees.
        """
        box = [(0.001, 1.0), (0.5, 2.0)]
        for backend in BACKENDS:
            with use_backend(backend):
                model = train_model(lambda x: 1 / (x[0] * x[1]), box, max_degree=8)
            with self.subTest(backend=backend):
                self.assertLessEqual(model.error.total, 1000.0)
                self.assertGreater(model.error.total, 100.0)
                self.assertLess(model.bound().hi, 2000.0 + 1e-9)
                for x in ((0.001, 0.5), (1.0, 2.0), (0.01, 1.0)):
                    self.assertIn(1 / (x[0] * x[1]), model.enclosure(x))

    def test_two_kernels_give_the_same_model(self) -> None:
        """The polynomials differ by no more than the sum of both errors."""

        def function(x):
            return admath.exp(x[0] * x[1]) / (2.0 + x[2] * x[0])

        box = [(-1.0, 1.0), (0.0, 0.5), (0.0, 1.0)]
        models = []
        for backend in BACKENDS:
            with use_backend(backend):
                models.append(train_model(function, box))
        for x in ((0.5, 0.25, 0.75), (-1.0, 0.5, 1.0), (1.0, 0.0, 0.0)):
            found = [m.polynomial_part().enclosure(x).midpoint for m in models]
            limit = math.fsum(m.error.total for m in models)
            self.assertLessEqual(max(found) - min(found), limit + 1e-15)


class RangeTests(unittest.TestCase):
    """Enclosures of all values."""

    def test_functions_of_single_variables_have_exact_ranges(self) -> None:
        """Main effects are bounded one after the other."""
        model = train_model(
            lambda x: x[0] ** 3 - x[0] + admath.exp(x[1]) - 3 * x[2],
            [(-1.0, 1.0), (0.0, 1.0), (1.0, 2.0)],
        )
        top = 2 / 3 / math.sqrt(3)
        low, high = -top + 1 - 6, top + math.e - 3
        whole = model.bound()
        self.assertLessEqual(whole.lo, low)
        self.assertGreaterEqual(whole.hi, high)
        self.assertLess(whole.width - (high - low), 0.03 * (high - low))

    def test_products_are_bounded_by_their_size(self) -> None:
        """The part with two variables has a bound near its largest value."""
        model = train_model(
            lambda x: x[0] * x[1] + x[2] * x[3], [(-1.0, 1.0)] * 4, tolerance=1e-12
        )
        whole = model.bound()
        self.assertGreaterEqual(whole.hi, 2.0)
        self.assertLess(whole.hi, 2.0 * math.sqrt(math.e))
        # x y + z on a box: the natural extension is exact and is used.
        model = train_model(lambda x: x[0] * x[1], [(0.0, 1.0), (0.0, 2.0)])
        self.assertLessEqual(whole.lo, -2.0)
        self.assertLess(model.bound().hi, 2.0 + 1e-9)
        self.assertGreater(model.bound().lo, -1e-9)

    def test_signs_and_comparisons_are_decided_or_refused(self) -> None:
        """``abs``, ``<`` and ``>`` need one answer for all points."""
        x, y = train_model_variables([(1.0, 2.0), (-1.0, 1.0)])
        self.assertTrue(x + y > -0.5)
        self.assertTrue(x < 2.5)
        with self.assertRaises(ValueError):
            _ = x > 1.5
        with self.assertRaises(ValueError):
            abs(y)
        self.assertLess(abs(-x).enclosure([1.5, 0.0]).midpoint - 1.5, 1e-9)

    def test_products_of_few_variables_have_exact_ranges(self) -> None:
        """A function that is linear in each variable is largest at a corner.

        The way from ``x`` to ``x r`` never goes back, although ``x`` appears twice.
        """

        def way(p):  # type: ignore[no-untyped-def]
            """Return ``x - (1 + (x - 1) r)`` for ``x`` from one to four."""
            return p[0] - (1.0 + (p[0] - 1.0) * p[1])

        model = train_model(way, [(1.0, 4.0), (0.0, 1.0)], tolerance=1e-12)
        found = model.bound()
        self.assertLessEqual(found.lo, 0.0)
        self.assertGreaterEqual(found.hi, 3.0)
        self.assertAlmostEqual(found.lo, 0.0, delta=1e-11)
        self.assertAlmostEqual(found.hi, 3.0, delta=1e-11)
        # Four variables, compared with all corners.
        box = [(-1.0, 2.0), (0.5, 3.0), (-2.0, -1.0), (0.0, 1.0)]

        def mixed(p):  # type: ignore[no-untyped-def]
            """Return a function with interactions of all orders."""
            return p[0] * p[1] * p[2] * p[3] - 2.0 * p[0] * p[2] + p[1] * p[3] - p[2]

        found = train_model(mixed, box, tolerance=1e-12).bound()
        exact = [mixed(corner) for corner in itertools.product(*box)]
        self.assertAlmostEqual(found.lo, min(exact), delta=1e-10)
        self.assertAlmostEqual(found.hi, max(exact), delta=1e-10)
        self.assertLessEqual(found.lo, min(exact))
        self.assertGreaterEqual(found.hi, max(exact))


class MeanTests(unittest.TestCase):
    """Mean values against closed forms."""

    def test_mean_values_and_products(self) -> None:
        """Integrals of exponentials and polynomials over a box."""
        rows = [flat_moments(81)] * 3
        for backend in BACKENDS:
            with use_backend(backend):
                x, y, z = train_model_variables([(0.0, 1.0)] * 3)
                f = admath.exp(x + y) * z
                g = x * x + z
                mean = f.integral(rows)
                both = f.product_integral(g, rows)
                square = f.product_integral(f, rows)
                alone = f.product_integral(f, rows, alone=[1])
            e = math.e
            # E e^x = e - 1, E e^x x^2 = e - 2, E z = 1/2, E z^2 = 1/3.
            for name, found, value in (
                ("mean", mean, (e - 1) ** 2 / 2),
                ("both", both, (e - 2) * (e - 1) / 2 + (e - 1) ** 2 / 3),
                ("square", square, ((e * e - 1) / 2) ** 2 / 3),
                ("alone", alone, (e * e - 1) / 2 * (e - 1) ** 2 / 3),
            ):
                with self.subTest(name=name, backend=backend):
                    self.assertLessEqual(found.lo, value + 1e-15)
                    self.assertGreaterEqual(found.hi, value - 1e-15)
                    self.assertLess(found.width, 1e-6)

    def test_an_error_enters_the_mean_values(self) -> None:
        """A model with a known error has wider mean values, by that error."""
        ones = TensorTrain([[[[1.0]], [[0.5]]], [[[1.0]]]])
        box = [(-1.0, 1.0)] * 2
        rows = [flat_moments(9)] * 2
        exact = train_model_from_coefficients(ones, box)
        wrong = train_model_from_coefficients(ones, box, error=0.01)
        self.assertAlmostEqual(wrong.integral(rows).radius, 0.01, 9)
        self.assertLess(exact.integral(rows).radius, 1e-12)
        # E (1 + s / 2)^2 = 1 + 1/12, and 2 e |f| + e^2.
        size = math.sqrt(13 / 12)
        found = wrong.product_integral(wrong, rows)
        self.assertAlmostEqual(found.midpoint, 13 / 12, 12)
        self.assertAlmostEqual(found.radius, 0.02 * size + 1e-4, 9)
        other = wrong.product_integral(exact, rows)
        # E |1 + s / 2| <= 1.5, and the largest value is known up to its bound.
        self.assertGreaterEqual(other.radius, 0.01)
        self.assertLess(other.radius, 0.016)

    def test_moments_of_the_values(self) -> None:
        """``E T_k((f - c) / r)`` for a sum of two uniform variables.

        With the loose tolerance something is dropped in every step, and the
        intervals still contain the exact values.
        """
        rows = [flat_moments(161)] * 2
        for backend in BACKENDS:
            for tolerance, width in ((1e-9, 1e-6), (5e-3, 1.0)):
                with use_backend(backend):
                    model = train_model(lambda x: x[0] + 2 * x[1], [(0.0, 1.0)] * 2)
                    law = model.value_moments(rows, 6, tolerance=tolerance)
                self.assertEqual(len(law.means), 13)
                for k, found in enumerate(law.means):
                    value = trapezium_moment(k, law.centre, law.radius)
                    with self.subTest(k=k, backend=backend, tolerance=tolerance):
                        self.assertLessEqual(Fraction(found.lo), value)
                        self.assertGreaterEqual(Fraction(found.hi), value)
                        self.assertLess(found.width, width)

    def test_moments_for_a_law_that_is_not_uniform(self) -> None:
        """The law with the density ``1 / (pi sqrt(1 - s^2))`` in both variables.

        Its moments ``E s^(2m)`` are ``binom(2m, m) / 4^m``. The coordinates belong to a
        mixture with the uniform law, and the mean values must not.
        """
        rows = [[Interval(1.0), *[Interval(0.0)] * 160]] * 2
        for backend in BACKENDS:
            with use_backend(backend):
                model = train_model(lambda x: x[0] + 2 * x[1], [(-1.0, 1.0)] * 2)
                law = model.value_moments(rows, 5, tolerance=1e-10)
            for k, found in enumerate(law.means):
                value = arcsine_moment(k, law.centre, law.radius)
                with self.subTest(k=k, backend=backend):
                    self.assertLessEqual(Fraction(found.lo), value)
                    self.assertGreaterEqual(Fraction(found.hi), value)
                    self.assertLess(found.width, 1e-6)

    def test_the_first_shortening_is_part_of_the_error(self) -> None:
        """A small term is dropped, and its mean square is in ``scatter``.

        ``g = P_2(2x - 1) P_2(2y - 1)`` has the mean square ``1 / 25``. Without it the
        law of the values is that of ``x + 2 y``.
        """
        rows, share = [flat_moments(241)] * 2, 1e-3

        def function(x):
            """Return the sum with a small interaction."""
            first, second = (1 - 6 * v + 6 * v * v for v in x)
            return x[0] + 2 * x[1] + share * first * second

        for backend in BACKENDS:
            with use_backend(backend):
                model = train_model(function, [(0.0, 1.0)] * 2)
                law = model.value_moments(rows, 5, scatter=5e-3)
                plain = model.value_moments(rows, 5)
            self.assertEqual(plain.scatter, 0.0)
            self.assertGreaterEqual(law.scatter, 0.2 * share)
            self.assertLess(law.scatter, 0.3 * share)
            self.assertLess(law.distance, 1e-9)
            for k, found in enumerate(law.means):
                value = trapezium_moment(k, law.centre, law.radius)
                with self.subTest(k=k, backend=backend):
                    self.assertLessEqual(Fraction(found.lo), value)
                    self.assertGreaterEqual(Fraction(found.hi), value)
                    self.assertLess(found.width, 1e-4)
            # All values of the shorter train are in the range that is stated.
            self.assertLessEqual(law.centre - law.radius, 0.0)
            self.assertGreaterEqual(law.centre + law.radius, 3.0)

    def test_many_variables_after_the_first_shortening(self) -> None:
        """The shorter train is written anew without a loss at any point.

        The mean square has no weights for the degrees. With equal weights the bound of
        the largest value grows with every variable, here to twenty times the function.
        """
        model = train_model(
            lambda x: admath.cos(sum(x) / 4), [(-1.0, 1.0)] * 16, tolerance=1e-3
        )
        law = model.value_moments([flat_moments(200)] * 16, 1, scatter=1e-6)
        self.assertGreater(law.scatter, 0.0)
        self.assertLess(law.distance, 1.01 * model.error.total)
        # Half of the length of an interval with all values of the cosine.
        self.assertLess(law.radius, 1.0 + 2.0 * model.error.total)

    def test_a_limit_of_the_ranks_ends_the_recurrence(self) -> None:
        """``T_k(x + 2 y)`` has the rank ``k + 1``: with rank three it stops early."""
        rows = [flat_moments(161)] * 2
        model = train_model(lambda x: x[0] + 2 * x[1], [(0.0, 1.0)] * 2)
        law = model.value_moments(rows, 8, max_rank=3)
        self.assertGreaterEqual(len(law.means), 5)
        self.assertLess(len(law.means), 17)
        self.assertEqual(len(model.value_moments(rows, 8, max_rank=9).means), 17)
        for k, found in enumerate(law.means):
            value = trapezium_moment(k, law.centre, law.radius)
            with self.subTest(k=k):
                self.assertLessEqual(Fraction(found.lo), value)
                self.assertGreaterEqual(Fraction(found.hi), value)
                self.assertLess(found.width, 0.1)
        # The same happens if a train would need too many numbers.
        with patch.dict(enclosures._LARGEST_STEP, dict.fromkeys(BACKENDS, 500)):
            short = model.value_moments(rows, 8)
        self.assertGreaterEqual(len(short.means), 5)
        self.assertLess(len(short.means), 17)
        for own, whole in zip(short.means, law.means, strict=False):
            self.assertLessEqual(max(own.lo, whole.lo), min(own.hi, whole.hi))

    def test_moments_that_do_not_fit_are_refused(self) -> None:
        """Too few moments, and settings that make no sense."""
        model = train_model(lambda x: x[0] ** 4, [(0.0, 1.0)])
        with self.assertRaises(ValueError):
            model.integral([flat_moments(4)])
        with self.assertRaises(ValueError):
            model.product_integral(model, [flat_moments(8)])
        with self.assertRaises(ValueError):
            model.value_moments([flat_moments(200)], 0)
        with self.assertRaises(ValueError):
            model.value_moments([flat_moments(200)], 3, tolerance=0.1)
        with self.assertRaises(ValueError):
            model.value_moments([flat_moments(200)], 3, scatter=0.1)
        with self.assertRaises(ValueError):
            model.value_moments([flat_moments(200)], 3, max_rank=0)
        other = train_model(lambda x: x[0], [(0.0, 2.0)])
        with self.assertRaises(ValueError):
            model.product_integral(other, [flat_moments(200)])


def arcsine_moment(k, centre, radius) -> Fraction:
    """Return ``E T_k((x + 2 y - centre) / radius)`` for the law of a cosine."""

    def power(j) -> Fraction:
        """Return the mean value of ``x^j``."""
        return Fraction(math.comb(j, j // 2), 2**j) if j % 2 == 0 else Fraction(0)

    # Mean values of the powers of x + 2 y, then of y = (x + 2 y - c) / r.
    sums = [
        sum(
            math.comb(j, i) * power(i) * 2 ** (j - i) * power(j - i)
            for i in range(j + 1)
        )
        for j in range(k + 1)
    ]
    middle, size = Fraction(centre), Fraction(radius)
    shifted = [
        sum(math.comb(j, i) * sums[i] * (-middle) ** (j - i) for i in range(j + 1))
        / size**j
        for j in range(k + 1)
    ]
    # Powers in T_k from the recurrence.
    last, found = [Fraction(1)], [Fraction(0), Fraction(1)]
    if k == 0:
        return shifted[0]
    for _ in range(k - 1):
        fresh = [Fraction(0), *(2 * v for v in found)]
        for i, v in enumerate(last):
            fresh[i] -= v
        last, found = found, fresh
    return sum((a * b for a, b in zip(found, shifted, strict=True)), Fraction(0))


def trapezium_moment(k, centre, radius) -> Fraction:
    """Return ``E T_k((x + 2 y - centre) / radius)`` for uniform ``x`` and ``y``."""
    middle, size = Fraction(centre), Fraction(radius)
    # The density of x + 2 y on (0, 3) is a trapezium.
    pieces = (
        (0, 1, lambda t: t / 2),
        (1, 2, lambda t: Fraction(1, 2)),
        (2, 3, lambda t: (3 - t) / 2),
    )
    return sum(
        (
            exact_integral(
                lambda t, density=density: (
                    chebyshev(k, (t - middle) / size) * density(t)
                ),
                Fraction(a),
                Fraction(b),
                k + 1,
            )
            for a, b, density in pieces
        ),
        Fraction(0),
    )


def exact_integral(function, a, b, degree) -> Fraction:
    """Return the integral of a polynomial by interpolation at fractions."""
    n = degree + 1
    nodes = [a + (b - a) * Fraction(i, degree) for i in range(n)]
    values = [function(t) for t in nodes]
    # Coefficients of Newton, then powers of (t - a).
    table = list(values)
    for order in range(1, n):
        for i in range(n - 1, order - 1, -1):
            table[i] = (table[i] - table[i - 1]) / (nodes[i] - nodes[i - order])
    powers = [Fraction(0)]
    for i in range(n - 1, -1, -1):
        shift = nodes[i] - a
        fresh = [Fraction(0)] * (len(powers) + 1)
        for j, v in enumerate(powers):
            fresh[j + 1] += v
            fresh[j] -= shift * v
        fresh[0] += table[i]
        powers = fresh
    return sum(
        (v * (b - a) ** (j + 1) / (j + 1) for j, v in enumerate(powers)), Fraction(0)
    )


class ConstructionTests(unittest.TestCase):
    """Models from trains, and what is refused."""

    def test_a_train_of_legendre_coefficients(self) -> None:
        """Normalized Legendre polynomials are converted without a loss."""
        rng = random.Random(6)
        train = TensorTrain(
            [
                [[[rng.gauss(0, 1) for _ in range(2)]] for _ in range(6)],
                [[[rng.gauss(0, 1)] for _ in range(2)] for _ in range(4)],
            ]
        )
        model = train_model_from_coefficients(
            train, [(-1.0, 1.0)] * 2, polynomials="legendre"
        )

        def legendre(n, x):
            last, value = 0.0, 1.0
            for k in range(n):
                last, value = value, ((2 * k + 1) * x * value - k * last) / (k + 1)
            return value * math.sqrt(2 * n + 1)

        for x in ((0.3, -0.7), (-1.0, 1.0), (0.0, 0.1)):
            value = math.fsum(
                train.cores[0][i][0][a]
                * legendre(i, x[0])
                * train.cores[1][j][a][0]
                * legendre(j, x[1])
                for i in range(6)
                for j in range(4)
                for a in range(2)
            )
            self.assertAlmostEqual(model.enclosure(x).midpoint, value, 8)
            self.assertIn(value, model.enclosure(x) + Interval(-1e-12, 1e-12))

    def test_values_at_many_points(self) -> None:
        """The polynomial at many points at once, with its rounding error."""
        for backend in BACKENDS:
            with use_backend(backend):
                model = train_model(
                    lambda x: admath.sin(3 * x[0]) * x[1], [(0.0, 1.0), (-1.0, 1.0)]
                )
                points = [[-1.0, 0.5], [0.25, -0.75], [1.0, 1.0]]
                values, slip = model.values(points)
            for (s, t), value in zip(points, values, strict=True):
                true = math.sin(1.5 * (s + 1)) * t
                self.assertLessEqual(
                    abs(value - true), model.error.total + slip + 1e-15
                )
            self.assertLess(slip, 1e-10)
            with self.assertRaises(ValueError):
                model.values([[0.0, 1.5]])

    def test_what_has_no_model_is_refused(self) -> None:
        """Poles, wrong arguments and foreign models raise."""
        box = [(-1.0, 1.0), (0.0, 1.0)]
        for function in (
            lambda x: 1 / x[0],
            lambda x: x[1] / (x[0] + x[1]),
            lambda x: admath.log(x[0]),
            lambda x: admath.sqrt(x[0] - 2),
            lambda x: (x[0] - 0.5) ** 0.5,
        ):
            with self.assertRaises((ArithmeticError, ValueError)):
                train_model(function, box)
        x, _ = train_model_variables(box)
        other, _ = train_model_variables([(-1.0, 1.0), (0.0, 2.0)])
        with self.assertRaises(ValueError):
            _ = x + other
        with self.assertRaises(ValueError):
            x.enclosure([1.5, 0.0])
        with self.assertRaises(ValueError):
            x.enclosure([0.0])
        with self.assertRaises(ValueError):
            _ = x + math.nan
        with self.assertRaises(AutodiffUnsupportedError):
            _ = x.value
        with self.assertRaises(TypeError):
            _ = x ** (1 + 1j)
        for wrong in (
            {"box": []},
            {"box": [(1.0, 1.0)]},
            {"box": [(0.0, math.inf)]},
            {"box": [(0.0, 1.0)], "tolerance": 0.0},
            {"box": [(0.0, 1.0)], "max_rank": 0},
            {"box": [(0.0, 1.0)], "max_degree": 0},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                train_model_variables(**wrong)
        ones = TensorTrain([[[[1.0]]], [[[1.0]]]])
        for wrong in (
            {"polynomials": "hermite"},
            {"error": -1.0},
            {"error": math.nan},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                train_model_from_coefficients(ones, box, **wrong)
        with self.assertRaises(ValueError):
            train_model_from_coefficients(ones, [(0.0, 1.0)])

    def test_numbers_of_every_size(self) -> None:
        """Scales far from one keep the relative error, and overflow is reported."""
        for scale in (1e-120, 1e120):
            model = train_model(
                lambda x, c=scale: (c * x[0]) * (1 + x[1]), [(0.0, 1.0)] * 2
            )
            with self.subTest(scale=scale):
                self.assertLess(model.error.total, 1e-8 * scale)
                self.assertAlmostEqual(model.bound().hi / scale, 2.0, 1)
        with self.assertRaises(ArithmeticError):
            train_model(lambda x: (1e200 * x[0]) * (1e200 * x[1]), [(0.5, 1.0)] * 2)


if __name__ == "__main__":
    unittest.main()
