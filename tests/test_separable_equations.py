"""Elliptic equations on boxes: closed forms, bounds and uncertain coefficients."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest

from uncertis.numerics.linalg import use_backend
from uncertis.numerics.pde import BoxProblem, solve_box_problem
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


class ClosedFormTests(unittest.TestCase):
    """Solutions that are known, and the bounds next to the true errors."""

    def test_polynomial_solutions(self) -> None:
        """A product of parabolas is found exactly, in four dimensions."""
        sides = (1.0, 2.0, 0.5, 1.5)
        parabolas = [lambda x, s=s: x * (s - x) for s in sides]
        source = [
            [2.0 if i == j else p for j, p in enumerate(parabolas)] for i in range(4)
        ]
        for backend in BACKENDS:
            with use_backend(backend):
                found = solve_box_problem(
                    BoxProblem([(0.0, s) for s in sides], source, data_degree=2),
                    tolerance=1e-8,
                )
                self.assertTrue(found.converged and found.bounded)
                point = [0.3 * s for s in sides]
                exact = math.prod(p(x) for p, x in zip(parabolas, point, strict=True))
                self.assertAlmostEqual(found(point) / exact, 1.0, delta=1e-8)
                self.assertEqual(max(found.coefficients.round(1e-9).ranks), 1)

    def test_bounds_against_a_series(self) -> None:
        """A constant source on a square: energy, mean square and a mean value."""
        for backend in BACKENDS:
            with use_backend(backend):
                found = solve_box_problem(
                    BoxProblem([(0.0, 1.0)] * 2, [[1.0, 1.0]], data_degree=0),
                    tolerance=0.05,
                )
                odd = range(1, 400, 2)
                exact = math.fsum(
                    64 / (math.pi**6 * (m * n) ** 2 * (m * m + n * n))
                    for m in odd
                    for n in odd
                )
                # The energy of the solution is the integral of u for this source.
                gap = math.sqrt(max(0.0, exact - found.energy**2))
                self.assertGreater(gap, 0.0)
                self.assertLess(gap, found.energy_error)
                self.assertLess(found.energy_error, 60.0 * gap)
                goal = found.goal([[1.0, 1.0]])
                self.assertTrue(goal.bounded)
                self.assertLess(goal.interval[0], exact)
                self.assertGreater(goal.interval[1], exact)
                self.assertLess(goal.radius, 1e-3 * exact)

    def test_a_goal_with_a_single_polynomial(self) -> None:
        """A poor solution has an interval of the right size around the true value."""
        problem = BoxProblem([(0.0, 1.0)], [[lambda x: x]], data_degree=1)
        rough = solve_box_problem(problem, degree=1, max_degree=1)
        self.assertFalse(rough.converged)
        goal = rough.goal([[lambda x: x]])
        exact = 1.0 / 45.0
        self.assertLess(abs(goal.value - exact), goal.radius)
        self.assertLess(goal.radius, 10.0 * abs(goal.value - exact))
        gap = math.sqrt(exact - rough.energy**2)
        self.assertLess(gap, rough.energy_error)
        self.assertLess(rough.energy_error, 3.0 * gap)

    def test_smooth_data_that_are_no_polynomials(self) -> None:
        """The bound holds as an estimate and is not called proved."""
        wave = [lambda x: math.sin(math.pi * x)] * 3
        source = [[lambda x: (3 * math.pi**2 + 2) * math.sin(math.pi * x), *wave[1:]]]
        found = solve_box_problem(
            BoxProblem([(0.0, 1.0)] * 3, source, reaction=2.0), tolerance=1e-4
        )
        self.assertTrue(found.converged)
        self.assertFalse(found.bounded)
        exact = math.sin(0.4 * math.pi) ** 3
        self.assertAlmostEqual(found([0.4] * 3), exact, delta=1e-6)
        whole = solve_box_problem(
            BoxProblem(
                [(0.0, 1.0)] * 2,
                lambda x: (
                    2 * math.pi**2 * math.sin(math.pi * x[0]) * math.sin(math.pi * x[1])
                ),
            ),
            tolerance=1e-3,
        )
        self.assertAlmostEqual(
            whole([0.4, 0.3]),
            math.sin(0.4 * math.pi) * math.sin(0.3 * math.pi),
            delta=1e-4,
        )

    def test_failures_and_wrong_data(self) -> None:
        """A small degree is reported; wrong statements are refused."""
        rough = solve_box_problem(
            BoxProblem([(0.0, 1.0)] * 2, [[1.0, 1.0]], data_degree=0),
            tolerance=1e-6,
            max_degree=6,
        )
        self.assertFalse(rough.converged)
        self.assertGreater(rough.energy_error, 1e-6 * rough.energy)
        with self.assertRaises(ValueError):
            solve_box_problem(
                BoxProblem([(0.0, 1.0)], [[lambda x: x**4]], data_degree=2)
            )
        with self.assertRaises(ValueError):
            solve_box_problem(BoxProblem([(0.0, 1.0)] * 2, [[1.0]]))
        for wrong in (
            {"box": []},
            {"box": [(1.0, 1.0)]},
            {"box": [(0.0, 1.0)], "smallest": 0.0},
            {"box": [(0.0, 1.0)], "reaction": -1.0},
            {"box": [(0.0, 1.0)], "smallest": 2.0},
        ):
            with self.assertRaises(ValueError):
                BoxProblem(source=[[1.0]], **wrong)
        plain = solve_box_problem(BoxProblem([(0.0, 1.0)], [[1.0]], data_degree=0))
        self.assertAlmostEqual(plain([0.25]), 0.09375, delta=1e-12)
        with self.assertRaises(ValueError):
            plain([1.5])
        with self.assertRaises(ValueError):
            plain.quantity([[1.0]])


class UncertainCoefficientTests(unittest.TestCase):
    """The solution as a function of parameters."""

    def test_mean_deviation_and_single_values(self) -> None:
        """A rod with two uncertain parts of its conductivity."""
        shares = (0.4, 0.15)

        def conductivity(x: float, y) -> float:
            return 1.0 + shares[0] * y[0] * (2 * x - 1) + shares[1] * y[1] * x * x

        problem = BoxProblem(
            box=[(0.0, 1.0)],
            parameters=[(-1.0, 1.0)] * 2,
            source=[[1.0, 1.0, 1.0]],
            coefficient=[
                [1.0, 1.0, 1.0],
                [lambda x: shares[0] * (2 * x - 1), lambda y: y, 1.0],
                [lambda x: shares[1] * x * x, 1.0, lambda y: y],
            ],
            smallest=0.45,
            data_degree=2,
        )
        nodes, weights = uniform_gauss_rule(30, 0.0, 1.0)

        def exact(y) -> float:
            parts = [
                (w / conductivity(x, y), x) for x, w in zip(nodes, weights, strict=True)
            ]
            a, b, c = (math.fsum(v * x**k for v, x in parts) for k in range(3))
            return c - b * b / a

        rule = uniform_gauss_rule(14, -1.0, 1.0)
        table = [
            (rule[1][i] * rule[1][j], exact((rule[0][i], rule[0][j])))
            for i, j in itertools.product(range(14), repeat=2)
        ]
        mean = math.fsum(w * v for w, v in table)
        spread = math.sqrt(math.fsum(w * (v - mean) ** 2 for w, v in table))
        rng = random.Random(3)
        for backend in BACKENDS:
            with use_backend(backend):
                found = solve_box_problem(problem, tolerance=1e-3)
                self.assertTrue(found.converged and found.bounded)
                quantity = found.quantity([[1.0]])
                self.assertLess(abs(quantity.mean - mean), quantity.error)
                self.assertLess(
                    abs(quantity.standard_deviation - spread), quantity.error
                )
                gaps = []
                for _ in range(100):
                    y = [rng.uniform(-1.0, 1.0) for _ in range(2)]
                    gaps.append((quantity(y) - exact(y)) ** 2)
                self.assertLess(math.sqrt(math.fsum(gaps) / 100), quantity.error)
                goal = found.goal([[1.0, 1.0, 1.0]])
                self.assertLess(abs(goal.value - mean), goal.radius + 1e-12)
                self.assertLess(goal.radius, 1e-3 * quantity.error)


if __name__ == "__main__":
    unittest.main()
