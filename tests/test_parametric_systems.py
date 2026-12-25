"""Linear systems with uncertain parameters: bounds against dense solutions."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest

from uncertis.numerics.linalg import lu_solve, symmetric_eigen, use_backend
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import ParametricSystem, solve_parametric_system
from uncertis.uq.propagation import ErrorPart, response_from_coefficients

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def square(n, rank, rng):
    """Return a random matrix without negative eigenvalues."""
    a = [[rng.gauss(0, 1) for _ in range(rank)] for _ in range(n)]
    return [
        [math.fsum(x * y for x, y in zip(a[i], a[j], strict=True)) for j in range(n)]
        for i in range(n)
    ]


def dense(system, p):
    """Return the solution for given parameters."""
    matrix, right = system.at(p)
    return lu_solve(matrix, right)


def grid(system, nodes):
    """Return points and weights of a product rule for uniform parameters."""
    rules = [
        list(zip(*uniform_gauss_rule(nodes, a, b), strict=True))
        for a, b in system.ranges
    ]
    for places in itertools.product(*rules):
        yield [p for p, _ in places], math.prod(w for _, w in places)


def bridge():
    """Return five conductors between two poles, one of them the bridge."""
    # Node 0 is the pole with unit current, nodes 1 and 2 are between, 3 is ground.
    parts = []
    for i, j in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3)):
        matrix = [[0.0] * 3 for _ in range(3)]
        for a, b, v in ((i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)):
            if a < 3 and b < 3:
                matrix[a][b] += v
        parts.append(matrix)
    nothing = [[0.0] * 3 for _ in range(3)]
    return ParametricSystem([nothing, *parts], [1.0, 0.0, 0.0], [(0.5, 1.5)] * 5)


def resistance(g):
    """Return the resistance of the bridge from the rule for spanning trees."""
    a, b, c, d, e = g
    trees = a * b * (d + e) + d * e * (a + b) + c * (a + b) * (d + e)
    # Pairs of conductors that do not connect the poles.
    pairs = a * b + d * e + a * e + b * d + c * (a + b + d + e)
    return pairs / trees


class SolutionTests(unittest.TestCase):
    """The solution and its errors."""

    def test_two_springs_in_series(self) -> None:
        """The end moves by ``1 / p + 1 / q``, whose mean value is a logarithm."""
        system = ParametricSystem(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[1.0, 0.0], [0.0, 0.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ],
            [0.0, 1.0],
            [(1.0, 3.0), (0.5, 1.0)],
        )
        exact = math.log(3.0) / 2.0 + math.log(2.0) / 0.5
        spread = (1.0 / 3.0 - (math.log(3.0) / 2.0) ** 2) + (
            2.0 - (math.log(2.0) / 0.5) ** 2
        )
        for backend in BACKENDS:
            for tolerance in (0.1, 1e-3, 1e-6):
                with use_backend(backend), self.subTest(backend, tolerance=tolerance):
                    found = solve_parametric_system(system, tolerance=tolerance)
                    self.assertTrue(found.converged)
                    self.assertLessEqual(found.relative_error, tolerance)
                    end = found.quantity([0.0, 1.0])
                    self.assertLessEqual(abs(end.mean - exact), end.mean_error)
                    self.assertLess(end.mean_error, 4 * tolerance**2 + 1e-12)
                    self.assertLessEqual(
                        abs(end.standard_deviation - math.sqrt(spread)), end.error
                    )
                    for p, q in ((1.0, 0.5), (3.0, 1.0), (1.7, 0.6)):
                        gap = abs(end([p, q]) - 1.0 / p - 1.0 / q)
                        self.assertLess(gap, 20.0 * tolerance)
                        self.assertAlmostEqual(found([p, q])[1], end([p, q]), places=11)

    def test_a_bridge_with_five_conductors(self) -> None:
        """The resistance from spanning trees, and an adjoint for another node."""
        system = bridge()
        point = (0.6, 1.2, 0.7, 1.4, 0.9)
        self.assertAlmostEqual(dense(system, point)[0], resistance(point), places=13)
        with use_backend(BACKENDS[-1]):
            found = solve_parametric_system(system, tolerance=1e-3)
            self.assertAlmostEqual(found.lowest, 0.5, places=12)
            pole, middle = found.quantity(system.right), found.quantity([0.0, 1.0, 0.0])
        squares = means = middles = 0.0
        for p, w in grid(system, 7):
            exact = dense(system, p)
            means += w * resistance(p)
            middles += w * exact[1]
            squares += w * (pole(p) - exact[0]) ** 2
        self.assertLessEqual(math.sqrt(squares), pole.error)
        self.assertGreater(math.sqrt(squares), 0.05 * pole.error)
        for value, exact in ((pole, means), (middle, middles)):
            self.assertLessEqual(abs(value.mean - exact), value.mean_error + 1e-10)
            self.assertLess(value.mean_error, 3e-6)

    def test_random_systems(self) -> None:
        """Matrices with and without negative eigenvalues, loads, and all scales."""
        rng = random.Random(4)
        for case in range(12):
            n, d = rng.randint(1, 4), rng.randint(1, 2)
            fixed = square(n, n, rng)
            for i in range(n):
                fixed[i][i] += 0.5
            matrices, ranges = [fixed], []
            for m in range(d):
                if (case + m) % 2:
                    matrices.append(square(n, 1, rng))
                    ranges.append((0.2, rng.uniform(0.5, 3.0)))
                else:
                    a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
                    a = [[a[i][j] + a[j][i] for j in range(n)] for i in range(n)]
                    size = math.hypot(*(v for row in a for v in row))
                    matrices.append([[v / size for v in row] for row in a])
                    ranges.append((-0.2, rng.uniform(-0.1, 0.2)))
            scale = 10.0 ** rng.choice((0, -60, 60))
            system = ParametricSystem(
                [[[scale * v for v in row] for row in a] for a in matrices],
                [rng.gauss(0, 1) for _ in range(n)],
                ranges,
                [[rng.gauss(0, 1) for _ in range(n)] for _ in range(d)]
                * (case % 3 == 0),
            )
            weights = [rng.gauss(0, 1) for _ in range(n)]
            with use_backend(BACKENDS[case % len(BACKENDS)]), self.subTest(case=case):
                found = solve_parametric_system(
                    system, tolerance=10 ** rng.uniform(-3, -1), max_degree=6
                )
                value = found.quantity(weights)
                middle, _ = system.at([0.5 * (a + b) for a, b in ranges])
                error = mean = off = 0.0
                for p, w in grid(system, 20):
                    exact = dense(system, p)
                    gap = [x - y for x, y in zip(exact, found(p), strict=True)]
                    error += w * math.fsum(
                        gap[i] * middle[i][j] * gap[j]
                        for i in range(n)
                        for j in range(n)
                    )
                    wanted = math.fsum(
                        c * x for c, x in zip(weights, exact, strict=True)
                    )
                    mean += w * wanted
                    off += w * (wanted - value(p)) ** 2
                self.assertLessEqual(math.sqrt(error), found.error)
                self.assertLessEqual(math.sqrt(off), value.error)
                self.assertLessEqual(abs(mean - value.mean), value.mean_error)

    def test_the_lower_bound_against_all_corners(self) -> None:
        """Equal for matrices without negative eigenvalues, never above for others."""
        rng = random.Random(5)
        for signed in (False, True):
            matrices = [[[4.0 * (i == j) for j in range(3)] for i in range(3)]]
            for _ in range(3):
                a = square(3, 1, rng)
                if signed:
                    b = square(3, 1, rng)
                    a = [[a[i][j] - b[i][j] for j in range(3)] for i in range(3)]
                size = math.hypot(*(v for row in a for v in row))
                matrices.append([[v / size for v in row] for row in a])
            ranges = [(-1.0, 1.0)] * 3
            system = ParametricSystem(matrices, [1.0, 0.0, 0.0], ranges)
            found = solve_parametric_system(system, tolerance=0.3)
            lowest = math.inf
            for corner in itertools.product((-1.0, 1.0), repeat=3):
                values = symmetric_eigen(system.at(corner)[0])[0]
                lowest = min(lowest, *(v / 4.0 for v in values))
            with self.subTest(signed=signed):
                self.assertLessEqual(found.lowest, lowest)
                self.assertAlmostEqual(found.lowest, lowest, delta=0.2 * signed + 1e-12)

    def test_loads_alone_give_a_linear_function(self) -> None:
        """With a fixed matrix the solution has degree one and no error."""
        rng = random.Random(6)
        fixed = square(3, 3, rng)
        nothing = [[0.0] * 3 for _ in range(3)]
        loads = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(4)]
        system = ParametricSystem(
            [fixed, *([nothing] * 4)], [1.0, 2.0, 3.0], [(0.0, 2.0)] * 4, loads
        )
        found = solve_parametric_system(system, tolerance=1e-9, degree=1)
        self.assertEqual(found.degrees, (1,) * 4)
        self.assertAlmostEqual(found.lowest, 1.0, places=10)
        weights = [0.3, -1.0, 0.5]
        value = found.quantity(weights)
        # Exact moments of a linear function of uniform parameters.
        solutions = [lu_solve(fixed, side) for side in (system.right, *loads)]
        slopes = [
            math.fsum(w * v for w, v in zip(weights, x, strict=True)) for x in solutions
        ]
        self.assertAlmostEqual(value.mean, math.fsum(slopes), places=10)
        spread = math.sqrt(math.fsum(s * s for s in slopes[1:]) / 3.0)
        self.assertAlmostEqual(value.standard_deviation, spread, places=10)


class ReportTests(unittest.TestCase):
    """Limits, refusals and what follows from a solution."""

    def test_limits_are_named(self) -> None:
        """A degree or a rank that is too small is not called success."""
        system = bridge()
        low = solve_parametric_system(system, tolerance=1e-4, degree=1, max_degree=2)
        self.assertFalse(low.converged)
        self.assertEqual(low.degrees, (2,) * 5)
        self.assertIn("max_degree", low.reason)
        flat = solve_parametric_system(system, tolerance=1e-4, max_rank=1)
        self.assertFalse(flat.converged)
        self.assertIn("not solved", flat.reason)
        for found in (low, flat):
            value = found.quantity(system.right)
            off = max(
                abs(value(p) - resistance(p))
                for p in ((1.0,) * 5, (0.7, 1.3, 1.0, 0.8, 1.1))
            )
            self.assertGreater(off, 1e-6)
            self.assertLess(off, 10.0 * value.error)

    def test_what_is_refused(self) -> None:
        """A singular matrix in the ranges, wrong sizes, and a matrix with a slant."""
        one, zero = [[1.0]], [[0.0]]
        for ranges in ([(0.0, 1.0)], [(-0.1, 1.0)], [(-3.0, -1.0)]):
            system = ParametricSystem([zero, one], [1.0], ranges)
            with self.assertRaisesRegex(ValueError, "positive definite"):
                solve_parametric_system(system)
        for arguments in (
            ([one], [1.0], [(0.0, 1.0)]),
            ([one, one], [1.0], [(1.0, 1.0)]),
            ([one, one], [math.nan], [(0.0, 1.0)]),
            ([one, [[1.0, 0.0]]], [1.0], [(0.0, 1.0)]),
            ([[[1.0, 0.1], [0.0, 1.0]]] * 2, [1.0, 1.0], [(0.0, 1.0)]),
            ([one, one], [1.0], [(0.0, 1.0)], [[1.0, 2.0]]),
        ):
            with self.assertRaises(ValueError):
                ParametricSystem(*arguments)
        system = ParametricSystem([one, one], [1.0], [(0.0, 1.0)])
        for options in ({"tolerance": 0.0}, {"degree": 0}, {"max_degree": 2}):
            with self.assertRaises(ValueError):
                solve_parametric_system(system, **options)
        found = solve_parametric_system(system)
        with self.assertRaises(ValueError):
            found.quantity([1.0, 2.0])
        with self.assertRaises(ValueError):
            found([0.1, 0.2])

    def test_from_the_equation_to_a_probability(self) -> None:
        """Bounds of statistics of the resistance contain those of a fine rule."""
        system = bridge()
        with use_backend(BACKENDS[-1]):
            value = solve_parametric_system(system, tolerance=1e-4).quantity(
                system.right
            )
            response = response_from_coefficients(
                value.coefficients,
                mean_square_error=ErrorPart("equation", value.error, "bounded"),
            )
            event = response.probability_above(1.2, count=6)
        points = [(resistance(p), w) for p, w in grid(system, 9)]
        mean = math.fsum(w * v for v, w in points)
        spread = math.sqrt(math.fsum(w * (v - mean) ** 2 for v, w in points))
        self.assertIn(mean, response.mean())
        self.assertIn(spread, response.standard_deviation())
        self.assertEqual(event.kind, "bounded")
        chance = math.fsum(w for v, w in points if v > 1.2)
        self.assertIn(chance, event)
        self.assertLess(event.width, 0.4)


if __name__ == "__main__":
    unittest.main()
