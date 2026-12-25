"""Derivatives of trains, of solutions of linear systems and of truncations."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
from dataclasses import replace

from test_tensor_dynamics import scalar, times
from test_tensor_operators import dense, distance, entries, random_matrix, random_train

from uncertis.numerics import NonDifferentiableError, reverse_gradient
from uncertis.numerics.implicit.tangent_adjoint import PrimalNotConvergedError
from uncertis.numerics.linalg import (
    lu_solve,
    singular_value_decomposition,
    use_backend,
)
from uncertis.numerics.optimize import (
    FixedRankMatrices,
    check_gradient,
    check_retraction,
    check_second_order,
    check_vector_transport,
    riemannian_trust_region,
)
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import (
    Perturbation,
    TangentSpace,
    TensorMatrix,
    TensorTrain,
    adjoint_solution,
    contract_numbers,
    core_direction,
    core_gradients,
    fit_function_train,
    solution_jacobian,
    solve_tensor_system,
    truncation_derivative,
)
from uncertis.numerics.verified import Interval

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def solved(rows, vector) -> list[float]:
    """Return the solution of a complete linear system."""
    return list(lu_solve(tuple(map(tuple, rows)), tuple(vector)))


def positive(rng: random.Random, n: int) -> list[list[float]]:
    """Return a positive definite matrix."""
    b = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    return [
        [scalar(p, q) + 0.5 * (i == j) for j, q in enumerate(b)]
        for i, p in enumerate(b)
    ]


class CoreTests(unittest.TestCase):
    """The product rule in both directions."""

    def test_directions_and_gradients_fit_together(self) -> None:
        """The scalar products of the table and of the cores agree."""
        rng = random.Random(81)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(12):
                    shape = [rng.randint(1, 4) for _ in range(1 + trial % 4)]
                    table = random_train(rng, shape, 3)
                    slope = random_train(rng, shape, 2).scaled(
                        10.0 ** (40 * (trial % 3 - 1))
                    )
                    changes = [
                        [
                            [[rng.gauss(0.0, 1.0) for _ in row] for row in block]
                            for block in core
                        ]
                        for core in table.cores
                    ]
                    moved = entries(core_direction(table, changes))
                    parts = []
                    for k, change in enumerate(changes):
                        cores = [*table.cores[:k], change, *table.cores[k + 1 :]]
                        parts.append(entries(TensorTrain(cores)))
                    summed = [math.fsum(column) for column in zip(*parts, strict=True)]
                    self.assertLess(distance(moved, summed), 1e-13)
                    found = core_gradients(table, slope)
                    through_cores = math.fsum(
                        scalar(p, q)
                        for a, b in zip(found, changes, strict=True)
                        for c, d in zip(a, b, strict=True)
                        for p, q in zip(c, d, strict=True)
                    )
                    full = scalar(entries(slope), moved)
                    size = slope.norm * math.hypot(*moved)
                    self.assertAlmostEqual(
                        through_cores / size, full / size, delta=1e-13
                    )
        with self.assertRaises(ValueError):
            core_gradients(table, random_train(rng, [5] * 4, 1))
        with self.assertRaises(ValueError):
            core_direction(table, changes[:-1])

    def test_other_kinds_of_numbers(self) -> None:
        """Gradients by recorded variables and ranges by intervals."""

        def function(x) -> float:
            return math.exp(0.3 * x[0] * x[1]) * math.sin(x[2] + x[0])

        rules = [uniform_gauss_rule(10, a, b) for a, b in ((0, 1), (-1, 1), (0, 2))]
        fitted = fit_function_train(function, rules, tolerance=1e-12)
        point = (0.3, -0.4, 1.2)
        self.assertAlmostEqual(fitted.generic(point), fitted(point), delta=1e-13)
        outer, inner = 0.3 * point[0] * point[1], point[2] + point[0]
        exact = (
            math.exp(outer) * (0.3 * point[1] * math.sin(inner) + math.cos(inner)),
            math.exp(outer) * 0.3 * point[0] * math.sin(inner),
            math.exp(outer) * math.cos(inner),
        )
        found = reverse_gradient(fitted.generic, point)
        for a, b in zip(found, exact, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)
        box = fitted.generic([Interval(x - 0.01, x + 0.01) for x in point])
        for shift in (-0.01, 0.004, 0.01):
            value = function([x + shift for x in point])
            self.assertTrue(box.lo <= value <= box.hi)
        with self.assertRaises(ValueError):
            fitted.generic(point[:2])
        with self.assertRaises(ValueError):
            contract_numbers(fitted.train, [(1.0,)])


class SolutionTests(unittest.TestCase):
    """Quantities of solutions, their derivatives and the bounds of the errors."""

    def test_values_derivatives_and_bounds(self) -> None:
        """Solutions with known errors: the correction and the bounds."""
        rng = random.Random(82)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(6):
                    shape = [rng.randint(2, 3) for _ in range(1 + trial % 3)]
                    parts = [positive(rng, n) for n in shape]
                    matrix = TensorMatrix.kronecker_sum(parts)
                    structure = "definite"
                    if trial % 2:
                        structure = "coercive"
                        extra = [
                            [[0.2 * (j > i) for j in range(n)] for i in range(n)]
                            for n in shape
                        ]
                        matrix = matrix + TensorMatrix.kronecker_sum(extra)
                    self._compare(rng, matrix, shape, structure)

    def _compare(self, rng, matrix, shape, structure) -> None:
        """Compare one system with complete matrices."""
        right, functional = (random_train(rng, shape, 2) for _ in range(2))
        full = dense(matrix)
        turned = [list(column) for column in zip(*full, strict=True)]
        x = solved(full, entries(right))
        y = solved(turned, entries(functional))
        exact = scalar(entries(functional), x)
        smallest = min(singular_value_decomposition(full).singular_values)
        solution = solve_tensor_system(
            matrix, right, tolerance=1e-12, structure=structure
        ).solution
        wrong = random_train(rng, shape, 1)
        solution = solution + wrong.scaled(1e-3 * solution.norm / wrong.norm)
        found = adjoint_solution(
            matrix, right, solution, functional, tolerance=1e-12, structure=structure
        )
        plain = abs(functional.inner(solution) - exact)
        self.assertLess(abs(found.value - exact), 1e-6 * plain + 1e-13 * abs(exact))
        self.assertAlmostEqual(
            found.residual,
            math.dist(times(full, entries(solution)), entries(right)),
            delta=1e-12 * right.norm,
        )
        # An adjoint solution with an error as well.
        wrong = random_train(rng, shape, 1)
        adjoint = found.adjoint + wrong.scaled(1e-2 * found.adjoint.norm / wrong.norm)
        rest = right - matrix.apply(solution, 1e-15).train
        slope = functional - matrix.transposed().apply(adjoint, 1e-15).train
        rough = replace(
            found,
            adjoint=adjoint,
            adjoint_residual=slope.norm,
            value=functional.inner(solution) + adjoint.inner(rest),
        )
        self.assertLess(abs(rough.value - exact), rough.value_error(smallest))
        change = Perturbation(
            random_matrix(rng, shape, shape, 1), random_train(rng, shape, 1)
        )
        moved = times(dense(change.matrix), x)
        drive = [b - a for a, b in zip(moved, entries(change.right), strict=True)]
        for case in (found, rough):
            gap = abs(case.derivative(change) - scalar(y, drive))
            self.assertLessEqual(gap, case.derivative_error(change, smallest))
        with self.assertRaises(ValueError):
            rough.value_error(0.0)

    def test_jacobian_and_failures(self) -> None:
        """All parameters from one system; a failed solution is refused."""
        rng = random.Random(83)
        shape = (3, 3)
        matrix = TensorMatrix.kronecker_sum([positive(rng, 3), positive(rng, 3)])
        right = random_train(rng, shape, 1)
        solution = solve_tensor_system(matrix, right, tolerance=1e-12)
        changes = [
            Perturbation(random_matrix(rng, shape, shape, 1), None),
            Perturbation(None, random_train(rng, shape, 1)),
        ]
        found = solution_jacobian(matrix, solution.solution, changes, tolerance=1e-11)
        self.assertTrue(found.converged)
        x, full = solved(dense(matrix), entries(right)), dense(matrix)
        first = solved(full, [-v for v in times(dense(changes[0].matrix), x)])
        second = solved(full, entries(changes[1].right))
        self.assertLess(distance(entries(found.solution), [*first, *second]), 1e-9)
        failed = solve_tensor_system(matrix, random_train(rng, shape, 3), max_rank=1)
        with self.assertRaises(PrimalNotConvergedError):
            adjoint_solution(matrix, right, failed, right)
        with self.assertRaises(ValueError):
            solution_jacobian(matrix, solution.solution, [])


class TruncationTests(unittest.TestCase):
    """The best approximation of a matrix and its derivative."""

    def test_against_differences(self) -> None:
        """Extrapolated differences, the length and the case without a rest."""
        rng = random.Random(84)

        def best(rows, rank):
            parts = singular_value_decomposition(rows)
            return [
                math.fsum(u[k] * parts.singular_values[k] * v[k] for k in range(rank))
                for u in parts.u
                for v in parts.v
            ]

        for backend in BACKENDS:
            with use_backend(backend):
                for _ in range(6):
                    m, n = rng.randint(2, 5), rng.randint(2, 5)
                    rank = rng.randint(1, min(m, n))
                    rows = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(m)]
                    way = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(m)]
                    values = singular_value_decomposition(rows).singular_values
                    following = values[rank] if rank < len(values) else 0.0
                    if values[rank - 1] - following < 0.1 * values[0]:
                        continue
                    found = truncation_derivative(
                        TensorTrain.from_array(rows, tolerance=1e-15),
                        TensorTrain.from_array(way, tolerance=1e-15),
                        rank,
                    )

                    def quotient(h, rows=rows, way=way, rank=rank):
                        sides = [
                            best(
                                [
                                    [a + s * h * b for a, b in zip(p, q, strict=True)]
                                    for p, q in zip(rows, way, strict=True)
                                ],
                                rank,
                            )
                            for s in (1.0, -1.0)
                        ]
                        return [
                            (a - b) / (2.0 * h) for a, b in zip(*sides, strict=True)
                        ]

                    coarse, fine = quotient(2e-3), quotient(1e-3)
                    exact = [(4 * b - a) / 3 for a, b in zip(coarse, fine, strict=True)]
                    self.assertLess(distance(entries(found.change), exact), 1e-7)
                    self.assertLessEqual(
                        math.hypot(*exact),
                        found.amplification
                        * math.hypot(*(v for r in way for v in r))
                        * 1.001,
                    )
        table = random_train(rng, (5, 4), 1) + random_train(rng, (5, 4), 1)
        way = random_train(rng, (5, 4), 3)
        whole = truncation_derivative(table, way, 2)
        plain = TangentSpace(table).project(way).to_train()
        self.assertLess(distance(entries(whole.change), entries(plain)), 1e-12)

    def test_equal_singular_values_have_no_derivative(self) -> None:
        """A tie between the last kept and the first dropped value is refused."""
        tie = TensorTrain.from_array(
            [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        with self.assertRaises(NonDifferentiableError):
            truncation_derivative(tie, tie, 2)
        self.assertAlmostEqual(truncation_derivative(tie, tie, 1).gap, 0.5)
        with self.assertRaises(ValueError):
            truncation_derivative(tie, tie, 4)


class FixedRankTests(unittest.TestCase):
    """The manifold for the optimizers."""

    def test_the_checks_of_the_library(self) -> None:
        """Retraction, transport, gradient and second derivatives."""
        rng = random.Random(85)
        space = FixedRankMatrices(5, 4, 2)
        self.assertEqual((space.dimension, space.shape, space.rank), (14, (5, 4), 2))
        table = [rng.gauss(0, 1) for _ in range(20)]
        weights = [rng.random() + 0.1 for _ in range(20)]

        def value(x):
            return 0.5 * math.fsum(
                w * (a - b) ** 2 for w, a, b in zip(weights, x, table, strict=True)
            )

        def gradient(x):
            return tuple(w * (a - b) for w, a, b in zip(weights, x, table, strict=True))

        def second(_, v):
            return tuple(w * a for w, a in zip(weights, v, strict=True))

        start = space.retract(
            space.retract(entries(random_train(rng, (5, 4), 2)), [0.0] * 20), [0.0] * 20
        )
        v, w = (
            space.project_tangent(start, [rng.gauss(0, 1) for _ in range(20)])
            for _ in range(2)
        )
        self.assertLess(space.check_tangent(start, v), 1e-13)
        self.assertTrue(check_retraction(space, start, v).consistent)
        self.assertTrue(check_vector_transport(space, start, v, v, w).consistent)
        self.assertLess(
            check_gradient(space, value, gradient, start, v).relative_error, 1e-6
        )
        slopes = check_second_order(space, value, gradient, second, start, v)
        self.assertGreater(slopes.hessian_slope, 2.5)
        products = [
            space.riemannian_hvp(start, a, gradient(start), second(start, a))
            for a in (v, w)
        ]
        self.assertAlmostEqual(
            scalar(products[0], w), scalar(products[1], v), delta=1e-10
        )
        found = riemannian_trust_region(space, value, gradient, second, start)
        self.assertTrue(found.converged)
        slope = space.project_tangent(found.x, gradient(found.x))
        self.assertLess(math.hypot(*slope), 1e-7)
        with self.assertRaises(ValueError):
            space.check_point(table)
        with self.assertRaises(ValueError):
            space.check_point([1.0] * 20)
        with self.assertRaises(ValueError):
            FixedRankMatrices(3, 2, 3)


if __name__ == "__main__":
    unittest.main()
