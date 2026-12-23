"""Conic programs against closed forms and problems with constructed optima."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.optimize import (
    Cone,
    matrix_to_vector,
    solve_conic,
    solve_linear_program,
    solve_semidefinite_program,
    vector_to_matrix,
)


def dot(a, b) -> float:
    """Return a scalar product."""
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def gap(a, b) -> float:
    """Return the largest difference of two vectors."""
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def rotation(rng: random.Random, n: int) -> list[list[float]]:
    """Return a random orthogonal matrix by orthogonalization."""
    rows: list[list[float]] = []
    while len(rows) < n:
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        for row in rows:
            size = dot(v, row)
            v = [a - size * b for a, b in zip(v, row, strict=True)]
        size = math.sqrt(dot(v, v))
        if size > 0.1:
            rows.append([a / size for a in v])
    return rows


def spectral(rows, values) -> list[float]:
    """Return ``Q' diag(values) Q`` as a vector."""
    n = len(rows)
    return matrix_to_vector(
        [
            [
                math.fsum(rows[k][i] * values[k] * rows[k][j] for k in range(n))
                for j in range(n)
            ]
            for i in range(n)
        ]
    )


def inside(rng: random.Random, cone: Cone) -> list[float]:
    """Return a random interior point of a cone."""
    if cone.kind == "nonnegative":
        return [rng.uniform(0.1, 3.0) for _ in range(cone.size)]
    if cone.kind == "second_order":
        tail = [rng.gauss(0.0, 1.0) for _ in range(cone.size - 1)]
        return [math.sqrt(dot(tail, tail)) + rng.uniform(0.1, 1.0), *tail]
    values = [rng.uniform(0.1, 3.0) for _ in range(cone.size)]
    return spectral(rotation(rng, cone.size), values)


def complementary(rng: random.Random, cone: Cone) -> tuple[list[float], list[float]]:
    """Return points of the cone and its dual with a zero scalar product."""
    if cone.kind == "nonnegative":
        s, z = [], []
        for _ in range(cone.size):
            a = rng.uniform(0.1, 2.0)
            first = rng.random() < 0.5
            s.append(a if first else 0.0)
            z.append(0.0 if first else a)
        return s, z
    if cone.kind == "second_order":
        tail = [rng.gauss(0.0, 1.0) for _ in range(cone.size - 1)]
        size = math.sqrt(dot(tail, tail))
        return [size, *tail], [size, *(-v for v in tail)]
    rows = rotation(rng, cone.size)
    k = rng.randrange(cone.size + 1)
    first = [rng.uniform(0.1, 2.0) if i < k else 0.0 for i in range(cone.size)]
    second = [rng.uniform(0.1, 2.0) if i >= k else 0.0 for i in range(cone.size)]
    return spectral(rows, first), spectral(rows, second)


CONES = (
    Cone("nonnegative", 4),
    Cone("second_order", 1),
    Cone("second_order", 5),
    Cone("semidefinite", 1),
    Cone("semidefinite", 4),
)


class ConeTests(unittest.TestCase):
    """The algebra of the three cones."""

    def test_vectors_keep_the_scalar_product_of_matrices(self) -> None:
        """``vec(A)'vec(B) = trace(A B)``, and the map can be undone."""
        a = [[2.0, -1.0, 0.5], [-1.0, 3.0, 4.0], [0.5, 4.0, -2.0]]
        b = [[1.0, 2.0, 3.0], [2.0, 5.0, -1.0], [3.0, -1.0, 0.25]]
        trace = math.fsum(a[i][j] * b[j][i] for i in range(3) for j in range(3))
        self.assertAlmostEqual(
            dot(matrix_to_vector(a), matrix_to_vector(b)), trace, delta=1e-13
        )
        self.assertLess(
            max(
                gap(x, y)
                for x, y in zip(vector_to_matrix(matrix_to_vector(a)), a, strict=True)
            ),
            1e-15,
        )
        with self.assertRaises(ValueError):
            vector_to_matrix([1.0, 2.0])

    def test_the_scaling_maps_both_points_to_one(self) -> None:
        """``W z = W^(-T) s``, and the four maps fit together."""
        rng = random.Random(5)
        for cone in CONES:
            with self.subTest(cone=cone):
                s, z = inside(rng, cone), inside(rng, cone)
                scaling = cone.scaling(s, z)
                d = [rng.gauss(0.0, 1.0) for _ in range(cone.dimension)]
                e = [rng.gauss(0.0, 1.0) for _ in range(cone.dimension)]
                self.assertLess(gap(scaling.forward(z), scaling.point), 1e-12)
                self.assertLess(gap(scaling.dual(s), scaling.point), 1e-12)
                self.assertLess(gap(scaling.restored(scaling.forward(d)), d), 1e-12)
                self.assertLess(gap(scaling.dual(scaling.turned(d)), d), 1e-12)
                self.assertAlmostEqual(
                    dot(scaling.forward(d), e), dot(d, scaling.turned(e)), delta=1e-12
                )
                self.assertLess(
                    gap(scaling.product(scaling.point, scaling.quotient(d)), d), 1e-12
                )
                self.assertAlmostEqual(
                    dot(scaling.point, scaling.point), dot(s, z), delta=1e-12
                )

    def test_the_longest_step_ends_on_the_boundary(self) -> None:
        """The depth of the point after the longest step is zero."""
        rng = random.Random(6)
        for cone in CONES:
            for _ in range(10):
                scaling = cone.scaling(inside(rng, cone), inside(rng, cone))
                d = [rng.gauss(0.0, 1.0) for _ in range(cone.dimension)]
                reach = scaling.reach(d)
                with self.subTest(cone=cone):
                    if reach < math.inf:
                        end = [
                            p + reach * v for p, v in zip(scaling.point, d, strict=True)
                        ]
                        self.assertAlmostEqual(
                            cone.depth(end), 0.0, delta=1e-10 * (1.0 + reach)
                        )
                    else:
                        end = [
                            p + 1e6 * v for p, v in zip(scaling.point, d, strict=True)
                        ]
                        self.assertGreater(cone.depth(end), 0.0)

    def test_unknown_cones_are_refused(self) -> None:
        """Kind and size are checked."""
        with self.assertRaises(ValueError):
            Cone("exponential", 3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Cone("nonnegative", 0)
        with self.assertRaises(ArithmeticError):
            Cone("second_order", 3).scaling([1.0, 1.0, 1.0], [1.0, 0.0, 0.0])


class ConicProgramTests(unittest.TestCase):
    """The interior-point method."""

    def test_problems_with_a_constructed_optimum(self) -> None:
        """A complementary pair fixes the optimal value of a random problem."""
        rng = random.Random(11)
        for case in range(40):
            n = rng.randint(2, 9)
            cones = [Cone("nonnegative", rng.randint(1, 6))]
            cones += [
                Cone("second_order", rng.randint(1, 6))
                for _ in range(rng.randint(0, 2))
            ]
            cones += [
                Cone("semidefinite", rng.randint(1, 4))
                for _ in range(rng.randint(0, 2))
            ]
            s, z = [], []
            for cone in cones:
                a, b = complementary(rng, cone)
                s += a
                z += b
            matrix = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in s]
            x = [rng.gauss(0.0, 1.0) for _ in range(n)]
            rows = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(case % 3)]
            y = [rng.gauss(0.0, 1.0) for _ in rows]
            right = [dot(row, x) + v for row, v in zip(matrix, s, strict=True)]
            cost = [
                -math.fsum(row[j] * v for row, v in zip(matrix, z, strict=True))
                - math.fsum(row[j] * v for row, v in zip(rows, y, strict=True))
                for j in range(n)
            ]
            result = solve_conic(
                cost,
                matrix,
                right,
                cones,
                equality=rows,
                level=[dot(r, x) for r in rows],
            )
            with self.subTest(case=case):
                self.assertEqual(result.status, "optimal")
                exact = dot(cost, x)
                self.assertAlmostEqual(
                    result.value, exact, delta=1e-6 * (1.0 + abs(exact))
                )
                self.assertAlmostEqual(
                    result.dual_value, exact, delta=1e-6 * (1.0 + abs(exact))
                )

    def test_linear_program_with_known_vertex(self) -> None:
        """A product mix problem: the optimum is a corner of the polygon."""
        result = solve_linear_program(
            [-3.0, -5.0],
            upper=[[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]],
            upper_level=[4.0, 12.0, 18.0],
            bounds=[(0.0, math.inf), (0.0, math.inf)],
        )
        self.assertTrue(result.optimal)
        self.assertLess(gap(result.x, (2.0, 6.0)), 1e-7)
        # Shadow prices of the three resources.
        self.assertLess(gap(result.cone_multipliers[:3], (0.0, 1.5, 1.0)), 1e-7)

    def test_smallest_ball_around_points(self) -> None:
        """A second-order cone program with an equilateral triangle."""
        points = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]
        matrix, right = [], []
        for a, b in points:
            matrix += [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
            right += [0.0, -a, -b]
        result = solve_conic(
            [1.0, 0.0, 0.0], matrix, right, [Cone("second_order", 3)] * 3
        )
        self.assertAlmostEqual(result.value, 1.0 / math.sqrt(3.0), delta=1e-8)
        self.assertLess(gap(result.x[1:], (0.5, math.sqrt(3.0) / 6.0)), 1e-6)

    def test_largest_eigenvalue_as_a_semidefinite_program(self) -> None:
        """``min t`` with ``t I - A`` semidefinite; the multiplier is a projector."""
        rng = random.Random(3)
        n = 5
        half = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        a = [[half[i][j] + half[j][i] for j in range(n)] for i in range(n)]
        unit = [[float(i == j) for j in range(n)] for i in range(n)]
        result = solve_semidefinite_program(
            [1.0], [[[[-v for v in row] for row in a], unit]]
        )
        values, vectors = symmetric_eigen(tuple(map(tuple, a)))
        self.assertAlmostEqual(result.value, values[-1], delta=1e-8)
        projector = result.multiplier_matrix(0)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(
                    projector[i][j], vectors[i][-1] * vectors[j][-1], delta=1e-6
                )
        self.assertLess(abs(symmetric_eigen(result.slack_matrix(0))[0][0]), 1e-7)

    def test_infeasible_problems_come_with_a_certificate(self) -> None:
        """The multipliers prove that no point exists."""
        result = solve_linear_program(
            [1.0, 1.0],
            upper=[[1.0, 1.0], [-1.0, -1.0]],
            upper_level=[1.0, -2.0],
        )
        self.assertEqual(result.status, "primal_infeasible")
        a, b = result.cone_multipliers
        self.assertAlmostEqual(a, b, delta=1e-8)
        self.assertGreater(min(a, b), 0.0)
        self.assertAlmostEqual(a - 2.0 * b, -1.0, delta=1e-8)
        # [[x, 1], [1, 0]] is never positive semidefinite.
        result = solve_semidefinite_program(
            [1.0], [[[[0.0, 1.0], [1.0, -0.1]], [[1.0, 0.0], [0.0, 0.0]]]]
        )
        self.assertEqual(result.status, "primal_infeasible")

    def test_unbounded_problems_come_with_a_direction(self) -> None:
        """The direction lowers the cost and leaves no constraint."""
        result = solve_linear_program(
            [-1.0, 0.0], upper=[[-1.0, 0.0], [0.0, 1.0]], upper_level=[0.0, 1.0]
        )
        self.assertEqual(result.status, "dual_infeasible")
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-8)
        self.assertLess(result.x[1], 1e-8)

    def test_equalities_that_contradict_each_other(self) -> None:
        """The certificate needs no cone: ``A'y = 0`` and ``b'y = -1``."""
        rows, level = [[1.0, 2.0], [3.0, -1.0], [4.0, 1.0]], [1.0, 2.0, 4.0]
        result = solve_conic(
            [1.0, 1.0],
            [[-1.0, 0.0], [0.0, -1.0]],
            [0.0, 0.0],
            [Cone("nonnegative", 2)],
            equality=rows,
            level=level,
        )
        self.assertEqual(result.status, "primal_infeasible")
        y = result.equality_multipliers
        for column in zip(*rows, strict=True):
            self.assertAlmostEqual(dot(column, y), 0.0, delta=1e-12)
        self.assertAlmostEqual(dot(level, y), -1.0, delta=1e-12)

    def test_equalities_that_follow_from_each_other(self) -> None:
        """They change nothing, and the last one has the multiplier zero."""
        data = (
            [1.0, 1.0, 0.5],
            [[-1.0 * (i == j) for j in range(3)] for i in range(3)],
        )
        cone = [Cone("nonnegative", 3)]
        once = solve_conic(*data, [0.0] * 3, cone, equality=[[1, 1, 1]], level=[1])
        twice = solve_conic(
            *data, [0.0] * 3, cone, equality=[[1, 1, 1], [2, 2, 2]], level=[1, 2]
        )
        for result in (once, twice):
            self.assertEqual(result.status, "optimal")
            self.assertAlmostEqual(result.value, 0.5, delta=1e-8)
        self.assertEqual(twice.equality_multipliers[1], 0.0)

    def test_a_cost_that_no_constraint_sees(self) -> None:
        """A direction with ``G d = 0`` and a falling cost is a certificate."""
        result = solve_conic(
            [1.0, 1.0, 0.0], [[-1.0, 0.0, 2.0]], [0.0], [Cone("nonnegative", 1)]
        )
        self.assertEqual(result.status, "dual_infeasible")
        self.assertAlmostEqual(-result.x[0] + 2.0 * result.x[2], 0.0, delta=1e-12)
        self.assertAlmostEqual(result.x[0] + result.x[1], -1.0, delta=1e-12)
        # With a cost along the only visible direction there is an optimum.
        bounded = solve_conic(
            [1.0, 0.0, -2.0], [[-1.0, 0.0, 2.0]], [3.0], [Cone("nonnegative", 1)]
        )
        self.assertEqual(bounded.status, "optimal")
        self.assertAlmostEqual(bounded.value, -3.0, delta=1e-7)

    def test_units_do_not_decide_the_outcome(self) -> None:
        """Constructed problems of all three kinds with costs of any size."""
        rng = random.Random(29)
        for case in range(45):
            size = 10.0 ** rng.uniform(-5, 5)
            n = rng.randint(2, 6)
            cones = [Cone("nonnegative", n), Cone("second_order", 3)]
            cones.append(Cone("semidefinite", 2))
            unit = [v for cone in cones for v in cone.unit()]
            inner = [v + 0.2 * rng.random() for v in unit[:n]] + unit[n:]
            matrix = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in inner]
            x = [rng.gauss(0.0, 1.0) for _ in range(n)]
            kind = ("optimal", "primal_infeasible", "dual_infeasible")[case % 3]
            right = [dot(row, x) + v for row, v in zip(matrix, inner, strict=True)]
            cost = [-dot(column, inner) for column in zip(*matrix, strict=True)]
            if kind == "primal_infeasible":
                # Rows orthogonal to z, and h'z negative.
                square = dot(inner, inner)
                shadows = [dot(c, inner) / square for c in zip(*matrix, strict=True)]
                matrix = [
                    [a - v * w for a, w in zip(row, shadows, strict=True)]
                    for row, v in zip(matrix, inner, strict=True)
                ]
                shift = (dot(right, inner) + 1.0) / square
                right = [a - shift * v for a, v in zip(right, inner, strict=True)]
            elif kind == "dual_infeasible":
                # The slack grows along d = x, and the cost falls.
                square = dot(x, x)
                matrix = [
                    [
                        a - (dot(row, x) + v) / square * w
                        for a, w in zip(row, x, strict=True)
                    ]
                    for row, v in zip(matrix, inner, strict=True)
                ]
                right = list(inner)
                shift = (dot(cost, x) + 1.0) / square
                cost = [a - shift * w for a, w in zip(cost, x, strict=True)]
            result = solve_conic([size * v for v in cost], matrix, right, cones)
            with self.subTest(case=case, size=size):
                self.assertEqual(result.status, kind)

    def test_wrong_data_are_refused(self) -> None:
        """Shapes, symmetry and finiteness are checked."""
        with self.assertRaises(ValueError):
            solve_conic([1.0], [[1.0]], [1.0], [Cone("nonnegative", 2)])
        with self.assertRaises(ValueError):
            solve_conic([1.0], [[math.nan]], [1.0], [Cone("nonnegative", 1)])
        with self.assertRaises(ValueError):
            solve_linear_program([1.0])
        with self.assertRaisesRegex(ValueError, "symmetric"):
            solve_semidefinite_program(
                [1.0], [[[[0.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]]
            )


if __name__ == "__main__":
    unittest.main()
