"""Proved bounds of probabilities, quantiles and mean values."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction
from statistics import NormalDist

from uncertis.numerics import admath
from uncertis.numerics.verified import Interval, verified_flow_map
from uncertis.stats.distributions import (
    Exponential,
    Gamma,
    LogNormal,
    Normal,
    Uniform,
)
from uncertis.uq.modeling import IntervalInput
from uncertis.uq.propagation import (
    certify_mean,
    certify_probability,
    certify_quantile,
)
from uncertis.uq.propagation.certified import _Certifier, half_space_share

STANDARD = NormalDist()


class ShareTests(unittest.TestCase):
    """The part of a cube below a plane."""

    def test_known_shares(self) -> None:
        """Triangles, tetrahedra and cut cubes have their exact size."""
        for slopes, level, exact in (
            ([1.0, 1.0], 0.0, Fraction(1, 2)),
            ([1.0, 1.0], -1.0, Fraction(1, 8)),
            ([1.0, -2.0, 3.0], -5.0, Fraction(1, 288)),
            ([0.5, 0.0], 0.25, Fraction(3, 4)),
            ([1.0, 1e-9], 0.5, Fraction(3, 4)),
        ):
            low, high = half_space_share(slopes, level)
            self.assertLessEqual(low, exact)
            self.assertGreaterEqual(high, exact)
            self.assertLess(high - low, 1e-15)
        self.assertEqual(half_space_share([1.0], 2.0), (1.0, 1.0))
        self.assertEqual(half_space_share([1.0], -1.0), (0.0, 0.0))
        self.assertEqual(half_space_share([0.0], 0.0), (1.0, 1.0))

    def test_complement(self) -> None:
        """Both sides of a plane together fill the cube."""
        draw = random.Random(4)
        for _ in range(50):
            slopes = [
                draw.gauss(0.0, 1.0) * 10.0 ** draw.randint(-6, 3) for _ in range(4)
            ]
            level = draw.uniform(-1.0, 1.0) * sum(map(abs, slopes))
            below = half_space_share(slopes, level)
            above = half_space_share([-a for a in slopes], -level)
            self.assertLessEqual(below[0] + above[0], 1.0)
            self.assertGreaterEqual(below[1] + above[1], 1.0)
            self.assertAlmostEqual(below[0] + above[1], 1.0, places=14)


class ProbabilityTests(unittest.TestCase):
    """Bounds that must contain probabilities with a closed form."""

    def check(self, model, inputs, threshold, exact, tolerance, **options) -> None:
        """Require a proved interval of the wanted width around the exact value."""
        found = certify_probability(
            model, inputs, threshold, tolerance=tolerance, **options
        )
        self.assertTrue(found.converged)
        self.assertIn(exact, found)
        self.assertLessEqual(found.width, tolerance * (1.0 + 1e-9))

    def test_closed_forms(self) -> None:
        """Sums, squares, products and quotients of all supported laws."""
        normal, both = Normal(0.0, 1.0), [Normal(0.0, 1.0)] * 2
        self.check(lambda x: x[0], [Normal(1.0, 2.0)], 2.0, STANDARD.cdf(0.5), 1e-6)
        self.check(lambda x: x[0] + x[1], both, 1.0, STANDARD.cdf(math.sqrt(0.5)), 1e-4)
        self.check(
            lambda x: x[0] ** 2 + x[1] ** 2, both, 2.0, 1.0 - math.exp(-1.0), 1e-4
        )
        self.check(
            lambda x: x[0] ** 2 + x[1] ** 2 + x[2] ** 2,
            [normal] * 3,
            2.0,
            math.erf(1.0) - 2.0 * math.exp(-1.0) / math.sqrt(math.pi),
            1e-2,
        )
        self.check(
            lambda x: x[0] - x[1],
            [Exponential(1.0), Exponential(0.5)],
            0.0,
            2.0 / 3.0,
            1e-3,
        )
        self.check(
            lambda x: x[0] * x[1],
            [Uniform(0.0, 1.0)] * 2,
            0.2,
            0.2 - 0.2 * math.log(0.2),
            1e-4,
        )
        self.check(
            lambda x: x[0] * x[1],
            [LogNormal(0.1, 0.3), LogNormal(-0.2, 0.4)],
            1.5,
            STANDARD.cdf((math.log(1.5) + 0.1) / 0.5),
            1e-3,
        )

    def test_rare_event(self) -> None:
        """A probability of the order 1e-9 is bounded with a relative error."""
        exact = 2.0 * STANDARD.cdf(-6.0)
        found = certify_probability(
            lambda x: 36.0 - x[0] ** 2, [Normal(0.0, 1.0)], tolerance=1e-12
        )
        self.assertIn(exact, found)
        self.assertLess(found.width, 1e-3 * exact)

    def test_random_polynomials(self) -> None:
        """No bound is violated for random models with two uniform inputs."""
        draw = random.Random(7)
        n = 400
        for _ in range(12):
            c = [draw.gauss(0.0, 1.0) for _ in range(6)]

            def model(x, c=c):
                """Return a quadratic function with a sine."""
                return (
                    c[0]
                    + c[1] * x[0]
                    + c[2] * x[1]
                    + c[3] * x[0] * x[1]
                    + c[4] * x[0] ** 2
                    + c[5] * admath.sin(2.0 * x[1])
                )

            found = certify_probability(model, [Uniform(-1.0, 1.0)] * 2, tolerance=2e-3)
            grid = [(2 * k + 1) / n - 1.0 for k in range(n)]
            inside = sum(model((a, b)) <= 0.0 for a, b in itertools.product(grid, grid))
            # The error of the count is below the length of the boundary times h.
            self.assertGreater(inside / n**2, found.lower - 2e-3)
            self.assertLess(inside / n**2, found.upper + 2e-3)

    def test_halving_a_box_keeps_the_enclosure(self) -> None:
        """The polynomial of a part agrees with the one of the whole box."""
        certifier = _Certifier(
            lambda x: admath.exp(x[0] * x[1]) - x[1] ** 3,
            [Uniform(0.0, 1.0), Uniform(-1.0, 1.0)],
            6,
            1e-3,
            100,
        )
        part = whole = certifier.enclosed(certifier.root)
        for axis, side in ((0, 1), (1, 0), (0, 0), (1, 1)):
            part = certifier.half(part, axis, side)
        exponents = certifier.tables.exponents

        def value(piece, z) -> float:
            """Evaluate a polynomial at a point of the standard variables."""
            s = [
                (2.0 * v - low - high) / (high - low)
                for v, (low, high) in zip(z, piece.box, strict=True)
            ]
            return math.fsum(
                c * math.prod(t**k for t, k in zip(s, alpha, strict=True))
                for c, alpha in zip(piece.coefficients, exponents, strict=True)
            )

        for z in ((0.1, -0.4), (0.3, -0.1), (0.49, -0.26)):
            self.assertAlmostEqual(value(part, z), value(whole, z), delta=1e-13)
        self.assertGreater(part.rest[1] - part.rest[0], whole.rest[1] - whole.rest[0])

    def test_coarse_model(self) -> None:
        """A model with a wide interval gives wide bounds, not wrong ones."""
        exact = 2.0 * STANDARD.cdf(1.0) - 1.0
        for models in (1, 8, 60):
            found = certify_probability(
                lambda x: x[0] ** 2,
                [Normal(0.0, 1.0)],
                1.0,
                order=1,
                max_models=models,
                max_boxes=2000,
            )
            self.assertIn(exact, found)
            self.assertLessEqual(found.models, models)
        self.assertLess(found.width, 0.05)

    def test_interval_inputs(self) -> None:
        """An unknown offset gives the probabilities for both of its ends."""
        for offset in ((0.0, 0.2), Interval(0.0, 0.2), IntervalInput("b", 0.0, 0.2)):
            found = certify_probability(
                lambda x: x[0] + x[1], [Normal(0.0, 1.0), offset], 1.0, tolerance=1e-4
            )
            self.assertTrue(found.converged)
            self.assertLessEqual(found.lower, STANDARD.cdf(0.8))
            self.assertGreaterEqual(found.upper, STANDARD.cdf(1.0))
            self.assertAlmostEqual(found.lower, STANDARD.cdf(0.8), delta=2e-4)
            self.assertAlmostEqual(found.upper, STANDARD.cdf(1.0), delta=2e-4)
            self.assertLess(found.open, 1e-4)

    def test_interval_input_and_a_small_probability(self) -> None:
        """The width from an interval does not hide what boxes would remove."""
        found = certify_probability(
            lambda x: x[0] - x[2] - 0.4 * x[1],
            [Normal(4.0, 0.3), Normal(0.0, 1.0), (1.8, 2.2)],
            tolerance=1e-6,
        )
        self.assertTrue(found.converged)
        least, most = STANDARD.cdf(-4.4), STANDARD.cdf(-3.6)
        self.assertLessEqual(found.lower, least)
        self.assertGreaterEqual(found.upper, most)
        self.assertLess((least - found.lower) + (found.upper - most), 1e-6)
        # The nonlinear case: the interval multiplies a random input.
        found = certify_probability(
            lambda x: x[0] * x[1] - 1.0, [Normal(0.0, 1.0), (0.5, 0.8)], tolerance=1e-5
        )
        self.assertAlmostEqual(found.lower, STANDARD.cdf(1.0 / 0.8), delta=2e-5)
        self.assertAlmostEqual(found.upper, STANDARD.cdf(1.0 / 0.5), delta=2e-5)

    def test_model_with_a_pole(self) -> None:
        """Boxes on which the model fails stay undecided and become small."""
        self.check(
            lambda x: 1.0 / x[0],
            [Normal(0.0, 1.0)],
            1.0,
            0.5 + STANDARD.cdf(-1.0),
            1e-4,
        )

    def test_differential_equation(self) -> None:
        """A growth law with uncertain start and rate has a closed form."""

        def final(x):
            """Return the state of the logistic equation at the time two."""
            flow = verified_flow_map(
                lambda t, y: [y[1] * y[0] * (1.0 - y[0]), 0.0 * y[0]],
                [x[0], x[1]],
                2.0,
                order=10,
                tolerance=1e-9,
            )
            return flow.models[0]

        found = certify_probability(
            final, [Uniform(0.1, 0.3), Uniform(0.8, 1.2)], 0.5, tolerance=2e-3, order=5
        )
        # y(2) <= 1/2 holds for y0 <= 1 / (1 + exp(2 r)).
        n = 20000
        exact = math.fsum(
            min(max((1.0 / (1.0 + math.exp(2.0 * r)) - 0.1) / 0.2, 0.0), 1.0)
            for r in (0.8 + 0.4 * (k + 0.5) / n for k in range(n))
        )
        self.assertTrue(found.converged)
        self.assertIn(exact / n, found)
        self.assertLess(found.models, 40)

    def test_errors(self) -> None:
        """Other laws, missing laws and wrong numbers are refused."""
        with self.assertRaisesRegex(TypeError, "input 1"):
            certify_probability(lambda x: x[0], [Normal(0.0, 1.0), Gamma(2.0, 1.0)])
        with self.assertRaisesRegex(ValueError, "needs a law"):
            certify_probability(lambda x: x[0], [(0.0, 1.0)])
        with self.assertRaisesRegex(ValueError, "tolerance"):
            certify_probability(lambda x: x[0], [Normal(0.0, 1.0)], tolerance=0.0)
        few = certify_probability(
            lambda x: x[0] * x[1], [Normal(0.0, 1.0)] * 2, tolerance=1e-5, max_boxes=20
        )
        self.assertFalse(few.converged)
        self.assertIn(0.5, few)


class QuantileAndMeanTests(unittest.TestCase):
    """Bounds of other numbers."""

    def test_quantiles(self) -> None:
        """Quantiles of a lognormal and of a sum of squares."""
        found = certify_quantile(
            lambda x: admath.exp(x[0]), [Normal(0.0, 1.0)], 0.99, tolerance=1e-5
        )
        exact = math.exp(STANDARD.inv_cdf(0.99))
        self.assertIn(exact, found)
        self.assertLess(found.width / exact, 5e-4)
        found = certify_quantile(
            lambda x: x[0] ** 2 + x[1] ** 2,
            [Normal(0.0, 1.0)] * 2,
            0.95,
            tolerance=1e-3,
        )
        self.assertIn(-2.0 * math.log(0.05), found)
        self.assertLess(found.width, 0.05)
        with self.assertRaisesRegex(ValueError, "probability"):
            certify_quantile(lambda x: x[0], [Normal(0.0, 1.0)], 1.0)

    def test_means(self) -> None:
        """Smooth models are integrated with many digits."""
        found = certify_mean(
            lambda x: admath.exp(0.3 * x[0]) * x[1] ** 2,
            [Normal(0.0, 1.0), Uniform(0.0, 1.0)],
            tolerance=1e-8,
        )
        self.assertTrue(found.converged)
        self.assertIn(math.exp(0.045) / 3.0, found)
        found = certify_mean(
            lambda x: admath.cos(x[0]),
            [Exponential(1.0)],
            tolerance=1e-8,
            limits=(-1.0, 1.0),
        )
        self.assertIn(0.5, found)
        self.assertLess(found.width, 2e-8)

    def test_mean_with_an_interval_input(self) -> None:
        """The bounds are the means for the ends of the interval."""
        found = certify_mean(
            lambda x: x[1] * x[0] ** 2, [Normal(0.0, 2.0), (1.0, 1.5)], tolerance=1e-8
        )
        self.assertAlmostEqual(found.lower, 4.0, delta=1e-7)
        self.assertAlmostEqual(found.upper, 6.0, delta=1e-7)
        self.assertLess(found.open, 1e-8)

    def test_model_that_cannot_be_enclosed(self) -> None:
        """A mean that does not exist is not invented."""
        with self.assertRaises(ArithmeticError):
            certify_mean(
                lambda x: 1.0 / x[0], [Normal(0.0, 1.0)], tolerance=1e-3, max_models=50
            )


if __name__ == "__main__":
    unittest.main()
