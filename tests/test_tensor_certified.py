"""Proved statements about responses with many inputs against closed forms."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
from statistics import NormalDist
from unittest.mock import patch

from uncertis.numerics import admath
from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import TensorTrain
from uncertis.numerics.verified import Interval
from uncertis.stats.distributions import Exponential, LogNormal, Normal, Uniform
from uncertis.uq.modeling import IntervalInput
from uncertis.uq.propagation import (
    CertifiedResponse,
    ErrorBudget,
    ErrorPart,
    certify_response,
    response_from_coefficients,
)
from uncertis.uq.propagation.tensor_certified import _scattered

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)
STANDARD = NormalDist()

# The weight of a wing: area, fuel, aspect ratio, sweep in degrees, dynamic pressure,
# taper, thickness, load factor, gross weight, paint.
WING = [
    (150.0, 200.0),
    (220.0, 300.0),
    (6.0, 10.0),
    (-10.0, 10.0),
    (16.0, 45.0),
    (0.5, 1.0),
    (0.08, 0.18),
    (2.5, 6.0),
    (1700.0, 2500.0),
    (0.025, 0.08),
]


def wing(x):
    """Return the weight of a wing in pounds."""
    s, fuel, aspect, sweep, q, taper, thick, load, gross, paint = x
    cosine = admath.cos(sweep * (math.pi / 180.0))
    return (
        0.036
        * s**0.758
        * fuel**0.0035
        * (aspect / cosine**2) ** 0.6
        * q**0.006
        * taper**0.04
        * (100.0 * thick / cosine) ** -0.3
        * (load * gross) ** 0.49
        + s * paint
    )


def wing_factors(k, x) -> tuple[float, float]:
    """Return the factors of both terms that belong to one input."""
    first = [
        lambda v: 0.036 * 100.0**-0.3 * v**0.758,
        lambda v: v**0.0035,
        lambda v: v**0.6,
        lambda v: math.cos(math.radians(v)) ** -0.9,
        lambda v: v**0.006,
        lambda v: v**0.04,
        lambda v: v**-0.3,
        lambda v: v**0.49,
        lambda v: v**0.49,
        lambda v: 1.0,
    ][k](x)
    return first, x if k in (0, 9) else 1.0


def gauss(count) -> list[tuple[float, float]]:
    """Return points and weights on (0, 1)."""
    found = []
    for i in range(count):
        x = math.cos(math.pi * (i + 0.75) / (count + 0.5))
        for _ in range(50):
            last, value = 0.0, 1.0
            for k in range(count):
                last, value = value, ((2 * k + 1) * x * value - k * last) / (k + 1)
            slope = count * (x * value - last) / (x * x - 1.0)
            x -= value / slope
        found.append((0.5 * (x + 1.0), 1.0 / ((1.0 - x * x) * slope**2)))
    return found


def product_moments(order) -> list[list[float]]:
    """Return ``E g_1^i g_2^(order - i)`` for every input of the wing."""
    rule = gauss(24)
    table = []
    for k, (a, b) in enumerate(WING):
        values = [(wing_factors(k, a + (b - a) * t), w) for t, w in rule]
        table.append(
            [
                math.fsum(w * p**i * q ** (order - i) for (p, q), w in values)
                for i in range(order + 1)
            ]
        )
    return table


def wing_moment(order) -> float:
    """Return ``E W^order`` from integrals over single inputs."""
    table = product_moments(order)
    return math.fsum(
        math.comb(order, i) * math.prod(row[i] for row in table)
        for i in range(order + 1)
    )


def conditional_variance(inputs) -> float:
    """Return the variance of the mean of the wing weight for some known inputs."""
    second, first = product_moments(2), product_moments(1)
    total = 0.0
    for i, factor in ((2, 1.0), (1, 2.0), (0, 1.0)):
        # The indices of the two factors of the product.
        a, b = {2: (1, 1), 1: (1, 0), 0: (0, 0)}[i]
        total += factor * math.prod(
            row[i] if k in inputs else means[a] * means[b]
            for k, (row, means) in enumerate(zip(second, first, strict=True))
        )
    return total - wing_moment(1) ** 2


class StatisticsTests(unittest.TestCase):
    """Mean value, standard deviation, moments and indices."""

    def test_a_wing_with_ten_inputs(self) -> None:
        """Every statement against integrals over single inputs."""
        mean, square = wing_moment(1), wing_moment(2)
        variance = square - mean**2
        third = wing_moment(3) - 3 * mean * square + 2 * mean**3
        fourth = (
            wing_moment(4)
            - 4 * mean * wing_moment(3)
            + 6 * mean**2 * square
            - 3 * mean**4
        )
        laws = [Uniform(a, b) for a, b in WING]
        for backend in BACKENDS:
            with use_backend(backend):
                found = certify_response(wing, laws, tolerance=1e-6)
                self.assertTrue(found.converged)
                self.assertEqual(found.outside, 0.0)
                for name, value, exact, width in (
                    ("mean", found.mean(), mean, 1e-3),
                    ("deviation", found.standard_deviation(), variance**0.5, 1e-3),
                    ("third", found.central_moment(3), third, 1e-4 * variance**1.5),
                    ("fourth", found.central_moment(4), fourth, 1e-4 * variance**2),
                ):
                    with self.subTest(name=name, backend=backend):
                        self.assertEqual(value.kind, "proved")
                        # The reference has rounding errors of its own.
                        slack = 1e-13 * mean ** {"third": 3, "fourth": 4}.get(name, 1)
                        self.assertLessEqual(value.lower, exact + slack)
                        self.assertGreaterEqual(value.upper, exact - slack)
                        self.assertLess(value.width, width)
                every = set(range(10))
                for k, (first, total) in enumerate(found.sensitivity_indices()):
                    with self.subTest(k=k, backend=backend):
                        exact = conditional_variance({k}) / variance
                        self.assertLessEqual(first.lower, exact + 1e-9)
                        self.assertGreaterEqual(first.upper, exact - 1e-9)
                        exact = 1.0 - conditional_variance(every - {k}) / variance
                        self.assertLessEqual(total.lower, exact + 1e-9)
                        self.assertGreaterEqual(total.upper, exact - 1e-9)
                        self.assertLess(total.width + first.width, 1e-4)
                whole = found.bounds()
                corner = [
                    wing([a if (k in high) else b for k, (a, b) in enumerate(WING)])
                    for high in ({6}, {0, 1, 2, 4, 5, 7, 8, 9})
                ]
                self.assertGreaterEqual(whole.upper, corner[0])
                self.assertLessEqual(whole.lower, corner[1])

    def test_the_law_is_that_on_the_box(self) -> None:
        """Truncated normal and exponential laws have closed forms."""
        laws = [Normal(1.0, 0.5), Exponential(2.0), LogNormal(0.0, 0.25)]
        found = certify_response(
            lambda x: x[0] * x[0] + x[1] + x[2], laws, tolerance=1e-10, outside=1e-3
        )
        (_, a), (_, end), (_, b) = found.model.box
        spread = 1 - 2 * a * STANDARD.pdf(a) / (2 * STANDARD.cdf(a) - 1)
        short = 1 - end * math.exp(-end) / (1 - math.exp(-end))
        shifted = STANDARD.cdf(b - 0.25) - STANDARD.cdf(-b - 0.25)
        bell = math.exp(0.25**2 / 2) * shifted / (2 * STANDARD.cdf(b) - 1)
        exact = 1.0 + 0.25 * spread + short / 2.0 + bell
        self.assertLessEqual(found.mean().lower, exact + 1e-14)
        self.assertGreaterEqual(found.mean().upper, exact - 1e-14)
        self.assertLess(found.mean().width, 1e-7)
        lost = 2 * STANDARD.cdf(-a) + math.exp(-end) + 2 * STANDARD.cdf(-b)
        self.assertGreaterEqual(found.outside, lost * (1 - 1e-9))
        self.assertLess(found.outside, 1e-3)

    def test_an_error_of_the_model_widens_every_statement(self) -> None:
        """Further errors are added, and their kind goes into the result."""

        def model(x):
            return x[0] + 2.0 * x[1]

        laws = [Uniform(0.0, 1.0)] * 2
        sharp = certify_response(model, laws)
        parts = [ErrorPart("time step", 0.01), ErrorPart("data", 0.02, "estimated")]
        rough = certify_response(model, laws, known_errors=parts)
        for name in ("mean", "standard_deviation", "bounds"):
            a, b = getattr(sharp, name)(), getattr(rough, name)()
            with self.subTest(name=name):
                self.assertEqual((a.kind, b.kind), ("proved", "estimated"))
                self.assertAlmostEqual(b.width - a.width, 0.06, 9)
                self.assertAlmostEqual(b.budget.size("data"), 0.02)
        # A shift of the model by 0.03 is possible and is contained.
        self.assertIn(1.53, rough.mean())
        self.assertNotIn(1.53, sharp.mean())
        deviation = math.sqrt(5 / 12)
        self.assertIn(deviation, sharp.standard_deviation())
        moment = rough.central_moment(4)
        # Fourth central moment of x + 2 y: 1/80 + 6 (1/12) (4/12) + 16/80.
        exact = 1 / 80 + 6 / 36 + 16 / 80
        self.assertIn(exact, moment)
        # The worst case of the inequality is 8 e s m_4^(1/2) and smaller terms.
        self.assertGreater(moment.width, 16 * 0.03 * deviation * math.sqrt(exact))
        first, _ = rough.sensitivity_indices()[0]
        self.assertIn(1 / 5, first)
        self.assertGreater(first.width, 0.02)

    @unittest.skipUnless("numpy" in BACKENDS, "needs NumPy")
    def test_functions_whose_series_need_many_ranks(self) -> None:
        """Four inputs in two pairs: the series passes through ranks above 32.

        With NumPy the usual limit is high enough. With a lower one the result says
        that it has not converged, and a smaller tolerance does not make it worse.
        """
        laws = [Uniform(-1.0, 1.0)] * 4

        def function(x):
            """Return a wave whose phase is a sum of products."""
            return admath.exp(x[0] * x[2] + x[1] * x[3])

        # E exp(x z + y w) = (integral of sinh(x) / x from 0 to 1)^2.
        exact = (
            math.fsum(
                1.0 / ((2 * k + 1) * math.factorial(2 * k + 1)) for k in range(12)
            )
            ** 2
        )
        with use_backend("numpy"):
            whole = certify_response(function, laws, tolerance=1e-4)
            low = [
                certify_response(function, laws, tolerance=t, max_rank=32)
                for t in (1e-2, 1e-4, 1e-6, 1e-8)
            ]
        self.assertTrue(whole.converged)
        self.assertIn(exact, whole.mean())
        self.assertLess(whole.mean().width, 1e-3)
        for found in low:
            self.assertFalse(found.converged)
            self.assertIn(exact, found.mean())
            self.assertLess(found.model.error.total, 0.2)
        # Here larger steps have a larger error, and the better train is kept.
        with use_backend("numpy"):
            kept = certify_response(
                lambda x: admath.cos(2 * (x[0] + x[1] * x[2] + x[3])),
                laws,
                tolerance=1e-5,
                max_rank=32,
            )
        self.assertLess(kept.model.error.total, 0.03)

    @unittest.skipUnless("numpy" in BACKENDS, "needs NumPy")
    def test_moments_of_a_function_with_many_ranks(self) -> None:
        """The square of a train with fifty ranks would have 2,500 of them.

        It is formed from a shorter train. ``E exp(k (x z + y w))`` is the square of a
        series, and the central moments follow from it.
        """

        def raw(k: int) -> float:
            """Return the mean value of the power ``k`` of the function."""
            return (
                math.fsum(
                    k ** (2 * j) / ((2 * j + 1) * math.factorial(2 * j + 1))
                    for j in range(30)
                )
                ** 2
            )

        one, two, three, four = map(raw, (1, 2, 3, 4))
        exact = {
            3: three - 3 * one * two + 2 * one**3,
            4: four - 4 * one * three + 6 * one**2 * two - 3 * one**4,
        }
        own = CertifiedResponse._law

        def coarse(response, count, tolerance, _, max_rank):
            """Return the moments after a shortening by a hundredth of the range."""
            return own(response, count, tolerance, 0.01, max_rank)

        with use_backend("numpy"):
            found = certify_response(
                lambda x: admath.exp(x[0] * x[2] + x[1] * x[3]),
                [Uniform(-1.0, 1.0)] * 4,
                tolerance=1e-4,
            )
            self.assertGreater(max(found.model.ranks), 50)
            for order, value in exact.items():
                sharp = found.central_moment(order)
                self.assertIn(value, sharp)
                self.assertLess(sharp.width, 2e-4)
                with patch.object(CertifiedResponse, "_law", coarse):
                    rough = found.central_moment(order)
                self.assertIn(value, rough)
                # Without the part for the shortening the bounds would be wrong.
                gap = abs(rough.middle - value)
                self.assertGreater(gap, 10 * rough.budget.size("errors of the model"))

    def test_moments_of_a_function_that_is_too_steep(self) -> None:
        """The square needs a degree that is not allowed: range and deviation remain."""
        with use_backend(BACKENDS[-1]):
            found = certify_response(
                lambda x: admath.tanh(100.0 * x[0]), [Uniform(-1.0, 1.0)]
            )
            self.assertFalse(found.converged)
            # The integral of the fourth power from zero to one.
            for order, value in ((3, 0.0), (4, 1.0 - 4.0 / 300.0)):
                moment = found.central_moment(order)
                self.assertIn(value, moment)
                self.assertEqual(moment.kind, "proved")
                self.assertGreater(moment.budget.size("polynomials up to degree 2"), 1)
            self.assertGreaterEqual(moment.lower, 0.0)

    def test_functions_that_hardly_vary(self) -> None:
        """A change in the twelfth digit, and none at all.

        Relative to their range such functions are known badly. The bounds stay right,
        and every statement can still be made.
        """
        laws = [Uniform(-1.0, 1.0)] * 2
        # E exp(t x) = sinh(t) / t, and 1 + t^2 / 6 for a small t.
        cases = (
            (lambda x: 2.5 + 0.0 * x[0], 2.5, 0.0),
            (lambda x: admath.exp(0.5 + 1e-12 * x[1]), math.exp(0.5), 1e-12),
            (lambda x: 1.0 / (4.0 + 1e-10 * x[0] * x[1]), 0.25, 1e-10 / 16),
            (lambda x: 1e6 + 0.01 * x[0] * x[1], 1e6, 0.01),
        )
        for k, (function, mean, size) in enumerate(cases):
            with self.subTest(k=k):
                found = certify_response(function, laws)
                self.assertIn(mean, found.mean())
                self.assertLess(found.mean().width, 1e-13 * mean + 4 * size)
                for order, value in ((3, 0.0), (4, size**4 / 25.0)):
                    moment = found.central_moment(order)
                    if k > 1:
                        self.assertIn(value, moment)
                    self.assertLess(abs(moment.upper), 1e-6 * mean**order)
                step = 1e-3 * mean
                self.assertGreater(found.probability_above(mean - step).lower, 0.99)
                self.assertLess(found.probability_above(mean + step).upper, 0.01)
                self.assertIn(0.5, found.probability_above(mean))

    def test_a_limit_that_is_too_small_is_reported(self) -> None:
        """Without the rank that is needed the bounds hold, but are wide."""
        found = certify_response(
            lambda x: admath.exp(x[0] * x[1]) * x[2],
            [Uniform(-1.0, 1.0), Uniform(-1.0, 1.0), Uniform(0.0, 1.0)],
            max_rank=1,
        )
        self.assertFalse(found.converged)
        # E exp(x y) = sum_k 1 / ((2 k)! (2 k + 1)^2).
        exact = 0.5 * math.fsum(
            1 / (math.factorial(2 * k) * (2 * k + 1) ** 2) for k in range(12)
        )
        self.assertIn(exact, found.mean())
        self.assertGreater(found.mean().budget.size("truncation"), 0.01)


class ProbabilityTests(unittest.TestCase):
    """Bounds of the probability of an event."""

    def test_events_with_closed_forms(self) -> None:
        """Sums and products of inputs with laws that are known exactly."""
        cases = (
            (
                "sum of uniform inputs",
                lambda x: x[0] + x[1],
                [Uniform(0.0, 1.0)] * 2,
                1.6,
                0.08,
            ),
            (
                "sum of exponential inputs",
                lambda x: x[0] + x[1] + x[2],
                [Exponential(1.0)] * 3,
                6.0,
                math.exp(-6.0) * (1 + 6 + 18),
            ),
            (
                "exponential of normal inputs",
                lambda x: admath.exp(0.3 * x[0] - 0.4 * x[1]),
                [Normal(0.0, 1.0)] * 2,
                2.0,
                1.0 - STANDARD.cdf(math.log(2.0) / 0.5),
            ),
        )
        for name, model, laws, level, exact in cases:
            found = certify_response(model, laws, tolerance=1e-7, outside=1e-6)
            with self.subTest(name=name):
                value = found.probability_above(level, count=6)
                self.assertEqual(value.kind, "proved")
                self.assertLessEqual(value.lower, exact)
                self.assertGreaterEqual(value.upper, exact)
                self.assertLess(value.upper, 5 * exact)
                # The opposite event.
                below = found.probability_above(level - 1e-3, count=6)
                self.assertGreaterEqual(below.upper, value.lower)
                sampled = found.sampled_probability(level, samples=4000, seed=5)
                self.assertEqual(sampled.kind, "statistical")
                self.assertEqual(sampled.confidence, 0.999)
                self.assertIn(exact, sampled)
                self.assertLess(sampled.width, 0.05)

    def test_an_error_moves_the_threshold(self) -> None:
        """A model that is 0.1 larger than its train is contained."""
        error = [ErrorPart("offset", 0.1)]
        found = certify_response(
            lambda x: x[0] + x[1], [Uniform(0.0, 1.0)] * 2, known_errors=error
        )
        for value in (
            found.probability_above(1.6, count=10),
            found.sampled_probability(1.6, samples=20_000),
        ):
            self.assertLessEqual(value.lower, 0.5 * 0.3**2)
            self.assertGreaterEqual(value.upper, 0.5 * 0.5**2)
            self.assertLess(value.upper, 0.2)

    def test_an_error_in_the_mean_square(self) -> None:
        """The worst function with a given mean square is contained.

        ``H = x`` is uniform on (-1, 1). ``Q = H + s`` where ``t - s < H <= t`` has an
        error with the mean square ``s^3 / 2`` and moves the event by ``s``, far more
        than the size of the error.
        """
        size, level = 1e-3, 0.8
        s = (2.0 * size**2) ** (1 / 3)
        exact = 0.5 * (1.0 - level + s)
        train = TensorTrain([[[[0.0]], [[1.0 / math.sqrt(3.0)]]]])
        found = response_from_coefficients(
            train, mean_square_error=ErrorPart("equation", size)
        )
        value = found.probability_above(level, count=12)
        self.assertEqual(value.kind, "proved")
        self.assertGreaterEqual(value.upper, exact)
        self.assertGreater(value.budget.size("mean square error"), 0.0)
        # An error of this size at every point would not reach the exact value.
        self.assertLess(0.5 * (1.0 - level + size), exact)
        # Mean value and standard deviation change by at most the error.
        self.assertAlmostEqual(found.mean().width, 2 * size, 9)
        self.assertIn(math.sqrt(1 / 3), found.standard_deviation())
        self.assertAlmostEqual(found.standard_deviation().width, 2 * size, 9)
        for refused in (
            found.bounds,
            lambda: found.central_moment(3),
            lambda: found.sampled_probability(level),
        ):
            with self.assertRaises(ValueError):
                refused()
        # The same train with an error at every point has the smaller bound.
        plain = response_from_coefficients(train, error=ErrorPart("equation", size))
        self.assertLess(plain.probability_above(level, count=12).upper, value.upper)

    def test_given_coefficients_are_not_cut(self) -> None:
        """Forty ranks are kept, and a limit that cuts them is reported."""
        rng = random.Random(5)
        ranks, shape = (1, 7, 40, 7, 1), (7, 7, 7, 7)
        train = TensorTrain(
            [
                [
                    [[rng.gauss(0.0, 1.0) for _ in range(b)] for _ in range(a)]
                    for _ in range(n)
                ]
                for a, n, b in zip(ranks, shape, ranks[1:], strict=False)
            ]
        ).scaled(1e-3)
        exact, size = train[0, 0, 0, 0], train.norm
        whole = response_from_coefficients(train)
        self.assertTrue(whole.converged)
        self.assertEqual(max(whole.model.ranks), 40)
        self.assertIn(exact, whole.mean())
        self.assertLess(whole.mean().width, 1e-9 * size)
        cut = response_from_coefficients(train, max_rank=5)
        self.assertFalse(cut.converged)
        self.assertIn(exact, cut.mean())
        self.assertGreater(cut.mean().width, 0.1 * size)

    def test_a_shorter_train_is_counted(self) -> None:
        """A term that is dropped before the moments has a part in the budget.

        ``P(x + y z / 100 > t) = (1 - t) / 2``, because the product has the mean zero
        and does not move the event out of the interval of ``x``.
        """
        laws = [Uniform(-1.0, 1.0)] * 3
        found = certify_response(lambda x: x[0] + 0.01 * x[1] * x[2], laws)
        exact = 0.5 * (1.0 - 0.8)
        whole = found.probability_above(0.8, count=12, scatter=0.0)
        short = found.probability_above(0.8, count=12, scatter=0.02)
        for value in (whole, short):
            self.assertEqual(value.kind, "proved")
            self.assertLessEqual(value.lower, exact)
            self.assertGreaterEqual(value.upper, exact)
        name = "mean square error"
        self.assertNotIn(name, [part.name for part in whole.budget.parts])
        # The term has the mean square (0.01 / 3)^2, which costs a few per cent here.
        self.assertGreater(short.budget.size(name), 0.01)
        self.assertGreater(short.upper, whole.upper)

    def test_the_degree_that_was_reached_is_stated(self) -> None:
        """``P(x + y + z > 2) = 1 / 48`` with ranks for few polynomials."""
        found = certify_response(sum, [Uniform(-1.0, 1.0)] * 3)
        whole = found.probability_above(2.0, count=9)
        few = found.probability_above(2.0, count=9, max_rank=3)
        for value in (whole, few):
            self.assertLessEqual(value.lower, 1 / 48)
            self.assertGreaterEqual(value.upper, 1 / 48)
        self.assertEqual(whole.budget.parts[0].name, "polynomials up to degree 18")
        name = few.budget.parts[0].name
        self.assertRegex(name, "^polynomials up to degree [4-9]$")
        self.assertGreater(few.upper, whole.upper)

    def test_the_shift_for_an_error_in_the_mean_square(self) -> None:
        """With the exact law of the train the worst function is still contained."""
        level = 0.8

        def tail(t):
            """Return ``P(H > t)`` for ``H`` uniform on (-1, 1)."""
            return min(1.0, max(0.0, 0.5 * (1.0 - t)))

        for size in (1e-6, 1e-4, 1e-3, 1e-2):
            s = (2.0 * size**2) ** (1 / 3)
            found, chance = _scattered(
                tail, level, -1.0, ErrorPart("equation", size, "proved"), 3**-0.5
            )
            # The smallest value of f s + (e / s)^2 for the density f = 1/2.
            least = 3.0 * (0.25 * size) ** (2 / 3)
            with self.subTest(size=size):
                self.assertGreaterEqual(found, 0.5 * (1.0 - level + s))
                self.assertGreaterEqual(found, tail(level) + least)
                self.assertLess(found, tail(level) + 1.3 * least)
                self.assertGreater(chance, 0.0)
        self.assertEqual(_scattered(tail, level, -1.0, None, 1.0), (tail(level), 0.0))


class ReportTests(unittest.TestCase):
    """Budgets and refusals."""

    def test_the_weakest_part_decides(self) -> None:
        """A sum is proved only if every part is."""
        budget = ErrorBudget(
            (
                ErrorPart("a", 0.1),
                ErrorPart("b", 0.2, "statistical"),
                ErrorPart("c", 0.0, "assumed"),
                ErrorPart("a", 0.3),
            )
        )
        self.assertGreaterEqual(budget.total, 0.6)
        self.assertAlmostEqual(budget.total, 0.6)
        self.assertEqual(budget.kind, "statistical")
        self.assertAlmostEqual(budget.size("a"), 0.4)
        self.assertEqual(ErrorBudget(()).kind, "proved")
        for wrong in ({"size": -1.0}, {"size": math.nan}, {"kind": "certain"}):
            with self.assertRaises(ValueError):
                ErrorPart(**{"name": "x", "size": 1.0, **wrong})

    def test_what_cannot_be_certified_is_refused(self) -> None:
        """Inputs without a law, poles, and settings out of range."""
        laws = [Uniform(-1.0, 1.0)] * 2
        with self.assertRaises(TypeError):
            certify_response(lambda x: x[0], [IntervalInput("x", 0.0, 1.0)])
        with self.assertRaises(ArithmeticError):
            certify_response(lambda x: 1 / (x[0] + x[1]), laws)
        with self.assertRaises(ValueError):
            certify_response(lambda x: 1.0, [])
        for wrong in ({"tolerance": 0.0}, {"outside": 0.0}, {"outside": 0.7}):
            with self.assertRaises(ValueError):
                certify_response(lambda x: x[0], laws, **wrong)
        found = certify_response(lambda x: x[0] * x[1], laws)
        with self.assertRaises(ValueError):
            found.central_moment(5)
        with self.assertRaises(ValueError):
            found.probability_above(math.nan)
        with self.assertRaises(ValueError):
            found.sampled_probability(0.1, samples=0)
        with self.assertRaises(ValueError):
            found.sampled_probability(0.1, confidence=1.0)
        constant = certify_response(lambda x: Interval(2.0) + 0.0 * x[0], laws)
        with self.assertRaises(ArithmeticError):
            constant.sensitivity_indices()
        train = TensorTrain([[[[0.1]] for _ in range(9)]])
        with self.assertRaises(ValueError):
            response_from_coefficients(train, max_degree=4)


if __name__ == "__main__":
    unittest.main()
