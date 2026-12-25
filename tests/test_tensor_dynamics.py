"""Tangent spaces and tables that change with time against full tables."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest

from test_tensor_operators import (
    dense,
    distance,
    entries,
    random_matrix,
    random_train,
)

from uncertis.numerics.linalg import matrix_exponential, use_backend
from uncertis.numerics.tensor import (
    TangentSpace,
    TensorMatrix,
    TensorTrain,
    conserving_truncation,
    evolve_linear_train,
    evolve_projected,
    evolve_train,
    minimize_on_trains,
)

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def second_difference(n: int, factor: float = 1.0) -> list[list[float]]:
    """Return the matrix of second differences, a negative definite one."""
    return [
        [factor * (-2.0 * (i == j) + (abs(i - j) == 1)) for j in range(n)]
        for i in range(n)
    ]


def rate_matrix(rng: random.Random, n: int) -> list[list[float]]:
    """Return rates between states; every column has the sum zero."""
    rows = [[rng.random() * (i != j) for j in range(n)] for i in range(n)]
    for j in range(n):
        rows[j][j] = -math.fsum(rows[i][j] for i in range(n))
    return rows


def rotation(rng: random.Random, n: int) -> list[list[float]]:
    """Return a matrix that is minus its transpose."""
    rows = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    return [[0.5 * (rows[i][j] - rows[j][i]) for j in range(n)] for i in range(n)]


def times(rows, vector) -> list[float]:
    """Return the product of a complete matrix and a vector."""
    return [scalar(row, vector) for row in rows]


def scalar(a, b) -> float:
    """Return a scalar product."""
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


class TangentTests(unittest.TestCase):
    """The projection is the one of least squares, and steps are of second order."""

    def test_projection_against_changes_of_the_cores(self) -> None:
        """The rest of the projection is orthogonal to every change of a core."""
        rng = random.Random(61)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(8):
                    shape = [rng.randint(2, 4) for _ in range(1 + trial % 4)]
                    scale = (1.0, 1e-120, 1e120)[trial % 3]
                    point = random_train(rng, shape, 2).scaled(scale).round(1e-10)
                    space = TangentSpace(point)
                    self.assertLess(
                        distance(entries(space.point), entries(point)), 1e-13
                    )
                    table = random_train(rng, shape, 3)
                    part = space.project(table)
                    rest = entries(table - part.to_train())
                    size = table.norm
                    self.assertAlmostEqual(
                        math.hypot(*rest) ** 2 + part.norm**2,
                        size**2,
                        delta=1e-12 * size**2,
                    )
                    for k, core in enumerate(space.point.cores):
                        change = [
                            [[rng.gauss(0.0, 1.0) for _ in row] for row in block]
                            for block in core
                        ]
                        cores = list(space.point.cores)
                        cores[k] = change
                        direction = entries(TensorTrain(cores))
                        self.assertLess(
                            abs(scalar(rest, direction)),
                            1e-12 * size * math.hypot(*direction),
                        )
                    other = space.project(random_train(rng, shape, 1))
                    self.assertAlmostEqual(
                        part.inner(other),
                        scalar(entries(part.to_train()), entries(other.to_train())),
                        delta=1e-12 * size * other.norm,
                    )

    def test_a_step_is_right_to_second_order(self) -> None:
        """The distance to the straight line falls with the square of the step."""
        rng = random.Random(62)
        point = random_train(rng, (4, 3, 4), 2).round(1e-12)
        space = TangentSpace(point)
        way = space.project(random_train(rng, (4, 3, 4), 3))
        way = way.scaled(0.3 * space.smallest / way.norm)
        gaps = []
        for step in (0.1, 0.01):
            moved = space.retract(way, step)
            self.assertEqual(moved.ranks, point.ranks)
            line = space.point + way.to_train().scaled(step)
            gaps.append((moved - line).norm)
        self.assertAlmostEqual(gaps[0] / gaps[1], 100.0, delta=3.0)
        there = TangentSpace(space.retract(way, 0.1))
        self.assertLessEqual(there.transported(way).norm, way.norm * (1 + 1e-12))
        with self.assertRaises(ValueError):
            way.inner(there.project(point))
        with self.assertRaises(ValueError):
            TangentSpace(point + point)

    def test_minimum_with_fixed_ranks(self) -> None:
        """The result beats the truncation and is stationary."""
        rng = random.Random(63)
        table = random_train(rng, (5, 5, 5, 5), 4)
        for backend in BACKENDS:
            with use_backend(backend):
                start = table.round(None, max_rank=2)
                found = minimize_on_trains(
                    lambda x: 0.5 * (x - table).norm ** 2,
                    lambda x: x - table,
                    start,
                    tolerance=1e-6,
                )
                self.assertTrue(found.converged)
                self.assertEqual(found.point.ranks, (2, 2, 2))
                self.assertLess(
                    (found.point - table).norm, 0.999 * (start - table).norm
                )
                slope = TangentSpace(found.point).project(found.point - table)
                self.assertLess(slope.norm, 1e-5 * table.norm)


class LinearEvolutionTests(unittest.TestCase):
    """The implicit method and its bound against matrix exponentials."""

    def test_bounds_hold(self) -> None:
        """The true error is below the bound, for stiff and growing problems."""
        rng = random.Random(64)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial, shape in enumerate(((4,), (3, 4), (2, 3))):
                    matrices = [
                        second_difference(n, 10.0 ** rng.choice((0, 1, 2)))
                        for n in shape
                    ]
                    growth = math.fsum(m[0][0] + 2.0 * abs(m[0][1]) for m in matrices)
                    matrix = TensorMatrix.kronecker_sum(matrices)
                    start = random_train(rng, shape, 2).round(1e-12)
                    drive = random_train(rng, shape, 1) if trial == 1 else None
                    found = evolve_linear_train(
                        matrix,
                        start,
                        (0.0, 0.05, 0.3),
                        source=drive,
                        growth=growth,
                        tolerance=1e-5,
                    )
                    self.assertTrue(found.completed and found.bounded, found.reason)
                    self.assertEqual(found.times, (0.0, 0.05, 0.3))
                    self.assertLessEqual(found.errors[-1], 1e-5 * start.norm * 1.001)
                    full = dense(matrix)
                    size = len(full)
                    # The source as one more row and column.
                    forced = entries(drive) if drive else [0.0] * size
                    larger = [[*row, b] for row, b in zip(full, forced, strict=True)]
                    larger.append([0.0] * (size + 1))
                    for t, state, bound in zip(
                        found.times, found.states, found.errors, strict=True
                    ):
                        flow = matrix_exponential(
                            [[t * v for v in row] for row in larger]
                        )
                        exact = times(flow, [*entries(start), 1.0])[:size]
                        error = math.dist(entries(state), exact)
                        self.assertLessEqual(error, bound + 1e-13 * start.norm)

    def test_the_bound_is_sharp_for_the_lowest_order(self) -> None:
        """The bound of the implicit Euler method exceeds the error by 15 %."""
        matrix = TensorMatrix.kronecker_sum([[[3.0, 0.0], [0.0, 1.0]], [[-0.5]]])
        start = TensorTrain.from_vectors([[1.0, 0.0], [1.0]])
        for backend in BACKENDS:
            with use_backend(backend):
                found = evolve_linear_train(
                    matrix, start, (0.0, 0.4, 1.0), growth=2.5, tolerance=1.0, stages=1
                )
                self.assertGreater(len(found.steps), 5)
                for t, state, bound in zip(
                    found.times[1:], found.states[1:], found.errors[1:], strict=True
                ):
                    error = math.dist(entries(state), [math.exp(2.5 * t), 0.0])
                    self.assertGreater(bound / error, 1.0)
                    self.assertLess(bound / error, 1.4)

    def test_mass_is_kept(self) -> None:
        """A Markov process keeps the sum of its probabilities through truncations."""
        rng = random.Random(65)
        shape = (3, 4, 3)
        matrix = TensorMatrix.kronecker_sum([rate_matrix(rng, n) for n in shape])
        ones = TensorTrain.from_vectors([[1.0] * n for n in shape])
        start = TensorTrain.from_vectors(
            [[float(i == 0) for i in range(n)] for n in shape]
        )
        found = evolve_linear_train(
            matrix, start, (0.0, 1.0), tolerance=1e-3, conserved=(ones,)
        )
        self.assertTrue(found.completed)
        self.assertFalse(found.bounded)
        self.assertAlmostEqual(ones.inner(found.states[-1]), 1.0, delta=1e-13)
        with self.assertRaises(ValueError):
            evolve_linear_train(matrix, start, (0.0, 1.0), conserved=(start + ones,))

    def test_failures_are_reported(self) -> None:
        """A rank limit, a wrong growth and wrong arguments."""
        rng = random.Random(66)
        shape = (4, 4)
        matrix = TensorMatrix.kronecker_sum([second_difference(4)] * 2)
        start = random_train(rng, shape, 3).round(1e-12)
        short = evolve_linear_train(
            matrix, start, (0.0, 0.1), growth=0.0, tolerance=1e-8, max_rank=1
        )
        self.assertFalse(short.completed)
        self.assertTrue(short.limited and short.reason)
        self.assertEqual(len(short.states), len(short.times))
        with self.assertRaises(ValueError):
            evolve_linear_train(matrix, start, (0.0, 0.1), growth=-20.0)
        for wrong in ((0.0,), (0.0, 0.0), (0.0, math.inf)):
            with self.assertRaises(ValueError):
                evolve_linear_train(matrix, start, wrong)


class ExplicitEvolutionTests(unittest.TestCase):
    """Explicit steps with truncation for an equation that is not linear."""

    def test_against_the_full_equation(self) -> None:
        """The rank adapts itself, and the estimate has the size of the error."""
        rng = random.Random(67)
        shape = (3, 3, 2)
        matrix = random_matrix(rng, shape, shape, 1)
        matrix = matrix.scaled(1.0 / matrix.frobenius_norm)
        start = random_train(rng, shape, 1)
        start = start.scaled(1.0 / start.norm)
        full = dense(matrix)

        def field(t: float, x: TensorTrain) -> TensorTrain:
            return matrix.apply(x, 1e-15).train + x.product(x).scaled(math.cos(t))

        def slope(t: float, v: list[float]) -> list[float]:
            return [
                a + math.cos(t) * b * b for a, b in zip(times(full, v), v, strict=True)
            ]

        state, count = entries(start), 400
        h = 1.0 / count
        for i in range(count):
            t = i * h
            a = slope(t, state)
            b = slope(t + h / 2, [x + h / 2 * y for x, y in zip(state, a, strict=True)])
            c = slope(t + h / 2, [x + h / 2 * y for x, y in zip(state, b, strict=True)])
            e = slope(t + h, [x + h * y for x, y in zip(state, c, strict=True)])
            state = [
                x + h / 6 * (p + 2 * q + 2 * r + s)
                for x, p, q, r, s in zip(state, a, b, c, e, strict=True)
            ]
        for backend in BACKENDS:
            with use_backend(backend):
                found = evolve_train(field, start, (0.0, 0.4, 1.0), tolerance=1e-6)
                self.assertTrue(found.completed)
                self.assertFalse(found.bounded)
                error = math.dist(entries(found.states[-1]), state)
                self.assertLess(error, 10.0 * found.errors[-1])
                self.assertLess(found.errors[-1], 1e-4)
                self.assertGreater(max(found.states[-1].ranks), 1)
        limited = evolve_train(field, start, (0.0, 1.0), tolerance=1e-6, max_rank=1)
        self.assertFalse(limited.completed)
        self.assertTrue(limited.limited)

    def test_conserving_truncation(self) -> None:
        """The values are kept, and the error is not larger than without them."""
        rng = random.Random(68)
        shape = (4, 4, 4)
        for backend in BACKENDS:
            with use_backend(backend):
                table = random_train(rng, shape, 4)
                kept = [random_train(rng, shape, 1) for _ in range(2)]
                plain = table.truncated(None, 2)
                cut = conserving_truncation(table, kept, tolerance=None, max_rank=4)
                self.assertLessEqual(cut.relative_error, plain.relative_error + 1e-14)
                self.assertLessEqual(max(cut.train.ranks), 4)
                for m in kept:
                    self.assertAlmostEqual(
                        m.inner(cut.train),
                        m.inner(table),
                        delta=1e-12 * m.norm * table.norm,
                    )
                gap = distance(entries(cut.train), entries(table))
                self.assertAlmostEqual(cut.relative_error, gap, delta=1e-13)
        with self.assertRaises(ValueError):
            conserving_truncation(table, [kept[0], kept[0].scaled(2.0)])
        with self.assertRaises(ValueError):
            conserving_truncation(table, kept, max_rank=2)


class ProjectedEvolutionTests(unittest.TestCase):
    """Projector splitting: exactness, orders and small singular values."""

    def test_exact_for_a_path_with_these_ranks(self) -> None:
        """A given path of rank two is met after a single step."""

        def path(t: float) -> TensorTrain:
            def vector(s: int, k: int) -> list[float]:
                return [
                    math.sin(1 + k + i * s) + t * (0.3 * i - 0.2 * k) for i in range(4)
                ]

            return TensorTrain.from_vectors(
                [vector(1, 0), vector(2, 1), vector(3, 2)]
            ) + TensorTrain.from_vectors([vector(5, 3), vector(7, 4), vector(11, 5)])

        def rate(t: float, _: TensorTrain) -> TensorTrain:
            # The path is a cubic polynomial, and so is this formula exact.
            near = path(t + 0.5) - path(t - 0.5)
            far = path(t + 1.0) - path(t - 1.0)
            return (near.scaled(4.0 / 3.0) + far.scaled(-1.0 / 6.0)).round(1e-15)

        for backend in BACKENDS:
            with use_backend(backend):
                for order in (1, 2):
                    found = evolve_projected(
                        rate, path(0.0).round(1e-14), (0.0, 1.0), steps=2, order=order
                    )
                    gap = (found.states[-1] - path(1.0)).norm / path(1.0).norm
                    self.assertLess(gap, 1e-12)
                    self.assertLess(max(found.outside), 1e-12)

    def test_orders(self) -> None:
        """The errors fall by two and four when the step is halved."""
        rng = random.Random(69)
        shape = (4, 3, 4)
        matrix = TensorMatrix.kronecker_sum([rotation(rng, n) for n in shape])
        coupling = random_matrix(rng, shape, shape, 1)
        matrix = matrix + coupling.scaled(0.5 / coupling.frobenius_norm)
        start = random_train(rng, shape, 2).round(1e-12)
        for backend in BACKENDS:
            with use_backend(backend):
                fine = evolve_projected(matrix, start, (0.0, 0.5), steps=200).states[-1]
                for order in (1, 2):
                    errors = [
                        (
                            evolve_projected(
                                matrix, start, (0.0, 0.5), steps=n, order=order
                            ).states[-1]
                            - fine
                        ).norm
                        for n in (8, 16)
                    ]
                    self.assertAlmostEqual(
                        math.log2(errors[0] / errors[1]), order, delta=0.2
                    )

    def test_general_function_and_matrix_agree(self) -> None:
        """Both ways to give the right-hand side lead to the same result."""
        rng = random.Random(70)
        shape = (3, 2, 3)
        matrix = random_matrix(rng, shape, shape, 2)
        matrix = matrix.scaled(1.0 / matrix.frobenius_norm)
        start = random_train(rng, shape, 2).round(1e-12)
        for backend in BACKENDS:
            with use_backend(backend):
                a = evolve_projected(matrix, start, (0.0, 0.3, 1.0), steps=4)
                b = evolve_projected(
                    lambda _, x: matrix.apply(x, 1e-15).train,
                    start,
                    (0.0, 0.3, 1.0),
                    steps=4,
                )
                self.assertLess(
                    distance(entries(a.states[-1]), entries(b.states[-1])), 1e-12
                )
                self.assertGreater(a.outside[0], 1e-3)

    def test_small_singular_values_do_no_harm(self) -> None:
        """A start with a direction of nearly no weight, or none at all."""
        rng = random.Random(71)
        shape = (5, 4)
        matrix = TensorMatrix.kronecker_sum([rotation(rng, n) for n in shape])
        full = matrix_exponential(dense(matrix))
        first, second = (random_train(rng, shape, 1) for _ in range(2))
        errors = []
        for weight in (1e-2, 1e-8, 1e-13, 0.0):
            start = first + second.scaled(weight) if weight else first
            found = evolve_projected(matrix, start, (0.0, 1.0), steps=10, ranks=(2,))
            exact = times(full, entries(start))
            errors.append(distance(entries(found.states[-1]), exact))
        self.assertLess(max(errors), 1e-4)
        self.assertLess(max(errors), 4.0 * errors[0])
        with self.assertRaises(ValueError):
            evolve_projected(matrix, first + second, (0.0, 1.0), ranks=(1,))


if __name__ == "__main__":
    unittest.main()
