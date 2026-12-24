"""Diffusions, reaction and optimal feedback with many states."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest

from test_tensor_operators import dense, entries

from uncertis.dynamics.control import (
    solve_continuous_riccati,
    solve_hjb,
    solve_tensor_feedback,
)
from uncertis.dynamics.stochastic import (
    DiffusionGrid,
    DiffusionProcess,
    TensorDiffusionGrid,
    decorrelated,
)
from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import TensorTrain, evolve_split

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def coupled_process() -> DiffusionProcess:
    """Return two states with nonlinear drift and noise that depends on the state."""
    return DiffusionProcess(
        lambda t, x: [0.3 * x[1] - x[0] ** 3 + x[0], -x[1] + 0.4 * x[0] * x[1]],
        lambda t, x: [[0.6 + 0.1 * x[0] * x[0], 0.0], [0.0, 0.8]],
        2,
    )


class GeneratorTests(unittest.TestCase):
    """The same Markov chain as the complete grid."""

    axes = ((-2.0, 2.0, 7), (-2.0, 3.0, 6))

    def test_every_entry_of_the_matrix(self) -> None:
        """All kinds of edges; totals and the bound of the growth."""
        process = coupled_process()
        for edges in ("reflecting", "absorbing", ("periodic", "reflecting")):
            full = DiffusionGrid(process, self.axes, edges=edges)
            grid = TensorDiffusionGrid(process, self.axes, edges=edges)
            found = dense(grid.generator)
            top = max(abs(v) for row in found for v in row)
            for i, line in enumerate(full.rates):
                own = [line.get(j, 0.0) for j in range(full.cells)]
                own[i] -= math.fsum(line.values()) + full.lost[i]
                for a, b in zip(found[i], own, strict=True):
                    self.assertAlmostEqual(a / top, b / top, delta=1e-9)
                self.assertAlmostEqual(math.fsum(found[i]), -full.lost[i], delta=1e-9)
            self.assertTrue(grid.bounded)
            rng = random.Random(5)
            for _ in range(50):
                p = [rng.random() + 0.2 for _ in range(full.cells)]
                moved = [
                    math.fsum(p[j] * found[j][i] for j in range(full.cells))
                    for i in range(full.cells)
                ]
                value = math.fsum(a * b for a, b in zip(p, moved, strict=True))
                self.assertLess(value, grid.growth * math.fsum(v * v for v in p))

    def test_all_answers_of_the_complete_grid(self) -> None:
        """Densities, mean values, exit times, committors and rates."""
        process = coupled_process()

        def bell(x) -> float:
            return math.exp(-((x[0] - 0.5) ** 2 + (x[1] + 0.2) ** 2) / 0.5)

        full = DiffusionGrid(process, self.axes)
        grid = TensorDiffusionGrid(process, self.axes)
        for backend in BACKENDS:
            with use_backend(backend):
                states = grid.evolve(bell, (0.0, 0.2), tolerance=1e-4)
                last = states[-1]
                self.assertTrue(last.bounded and last.converged)
                self.assertAlmostEqual(grid.total(last.values), 1.0, delta=1e-13)
                exact = full.evolve(bell, 0.2, steps=1500, second_order=True)
                self.assertLess(math.dist(entries(last.values), exact), last.error)
                self.assertGreater(min(entries(last.values)), -last.error)
        mean = grid.expectation(lambda x: x[0] + x[1] ** 2, 0.2, tolerance=1e-4)
        exact = full.expectation(
            lambda x: x[0] + x[1] ** 2, 0.2, steps=1500, second_order=True
        )
        self.assertLess(math.dist(entries(mean.values), exact), mean.error)
        found = grid.stationary(tolerance=1e-8)
        self.assertTrue(found.converged, found.reason)
        exact = full.stationary()
        self.assertLess(math.dist(entries(found.values), exact), 1e-6 * max(exact))
        time = grid.mean_exit_time([lambda x: x > 1.0, None])
        exact = full.mean_exit_time(lambda x: x[0] > 1.0)
        self.assertLess(math.dist(entries(time.values), exact), 1e-4 * max(exact))
        source, target = (
            [lambda x: x < -1.0, None],
            [lambda x: x > 1.0, lambda x: x > 0],
        )
        path = grid.committor(source, target)
        exact = full.committor(
            lambda x: x[0] < -1.0, lambda x: x[0] > 1.0 and x[1] > 0.0
        )
        self.assertLess(math.dist(entries(path.values), exact), 1e-5)
        self.assertAlmostEqual(
            grid.transition_rate(found.values, path.values, source),
            full.transition_rate(
                lambda x: x[0] < -1.0, lambda x: x[0] > 1.0 and x[1] > 0.0
            ),
            delta=1e-6,
        )
        open_grid = TensorDiffusionGrid(process, self.axes, edges="absorbing")
        away = open_grid.mean_exit_time()
        exact = DiffusionGrid(process, self.axes, edges="absorbing").mean_exit_time()
        self.assertLess(math.dist(entries(away.values), exact), 1e-4 * max(exact))
        for call in (
            open_grid.stationary,
            grid.mean_exit_time,
            lambda: grid.committor(source, source),
            lambda: grid.committor([lambda x: x > 99.0, None], target),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_moments_of_three_states(self) -> None:
        """A linear process against the equations of its moments."""
        rates = ((1.0, 0.3, 0.0), (-0.3, 1.0, 0.2), (0.0, -0.2, 1.0))
        process = DiffusionProcess(
            lambda t, x: [
                -sum(a * v for a, v in zip(row, x, strict=True) if a) for row in rates
            ],
            lambda t, x: [[0.7 * (i == j) for j in range(3)] for i in range(3)],
            3,
        )
        backend = BACKENDS[-1]
        with use_backend(backend):
            grid = TensorDiffusionGrid(process, [(-2.5, 2.5, 20)] * 3)
            start = [
                lambda x, m=m: math.exp(-2.0 * (x - m) ** 2) for m in (0.8, 0.2, -0.4)
            ]
            first, last = grid.evolve(start, (0.0, 0.3), tolerance=1e-3)
        mean, covariance = grid.moments(first.values)
        state = [*mean, *(v for row in covariance for v in row)]
        count, h = 300, 0.001

        def rate(v: list[float]) -> list[float]:
            m, c = v[:3], [v[3 + 3 * i : 6 + 3 * i] for i in range(3)]
            slope = [-math.fsum(rates[i][k] * m[k] for k in range(3)) for i in range(3)]
            for i in range(3):
                for j in range(3):
                    slope.append(
                        0.49 * (i == j)
                        - math.fsum(
                            rates[i][k] * c[k][j] + c[i][k] * rates[j][k]
                            for k in range(3)
                        )
                    )
            return slope

        for _ in range(count):
            half = [a + 0.5 * h * b for a, b in zip(state, rate(state), strict=True)]
            state = [a + h * b for a, b in zip(state, rate(half), strict=True)]
        mean, covariance = grid.moments(last.values)
        for a, b in zip(mean, state[:3], strict=True):
            self.assertAlmostEqual(a, b, delta=0.03)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    covariance[i][j], state[3 + 3 * i + j], delta=0.02
                )
        self.assertAlmostEqual(grid.total(last.values), 1.0, delta=1e-13)
        law = grid.as_density(last.values)
        self.assertAlmostEqual(law.mean[0], mean[0], delta=1e-3)
        cell = grid.value(last.values, mean)
        self.assertGreater(cell, 0.0)
        with self.assertRaises(ValueError):
            grid.value(last.values, (9.0, 0.0, 0.0))

    def test_correlated_noise(self) -> None:
        """Noise that couples the states is refused, and new coordinates help."""
        noise = [[0.5, 0.0], [0.3, 0.4]]
        process = DiffusionProcess(
            lambda t, x: [-x[0] + 0.5 * x[1], -2.0 * x[1]], lambda t, x: noise, 2
        )
        with self.assertRaises(ValueError):
            TensorDiffusionGrid(process, [(-1.0, 1.0, 5)] * 2)
        fresh, factor = decorrelated(process)
        self.assertEqual(factor[0][1], 0.0)
        y = (0.7, -0.2)
        x = [math.fsum(a * v for a, v in zip(row, y, strict=True)) for row in factor]
        moved = fresh.drift(0.0, y)
        old = process.drift(0.0, x)
        for row, value in zip(factor, old, strict=True):
            self.assertAlmostEqual(
                math.fsum(a * v for a, v in zip(row, moved, strict=True)),
                value,
                delta=1e-14,
            )
        rows = fresh.noise(0.0, y)
        for i in range(2):
            for j in range(2):
                value = math.fsum(a * b for a, b in zip(rows[i], rows[j], strict=True))
                self.assertAlmostEqual(value, float(i == j), delta=1e-14)
        TensorDiffusionGrid(fresh, [(-1.0, 1.0, 5)] * 2)
        with self.assertRaises(ValueError):
            decorrelated(coupled_process())
        with self.assertRaises(ValueError):
            TensorDiffusionGrid(
                DiffusionProcess(lambda t, x: [-t * x[0]], lambda t, x: [[1.0]], 1),
                [(-1.0, 1.0, 5)],
            )


class ReactionTests(unittest.TestCase):
    """Reaction and diffusion one after the other."""

    def test_against_the_complete_equation(self) -> None:
        """The error falls by four with half the step and is below the estimate."""
        n = 5
        spread = [
            [0.5 * (-2.0 * (i == j) + (abs(i - j) == 1)) for j in range(n)]
            for i in range(n)
        ]

        def flow(x: float, h: float) -> float:
            return x / math.sqrt(x * x + (1.0 - x * x) * math.exp(-2.0 * h))

        start = TensorTrain.from_vectors(
            [[0.3 + 0.1 * i for i in range(n)], [1.0, 0.8, 0.5, 0.2, -0.3]]
        )
        state = entries(start)

        def slope(v: list[float]) -> list[float]:
            found = []
            for i in range(n):
                for j in range(n):
                    x = v[i * n + j]
                    found.append(
                        x
                        - x**3
                        + math.fsum(spread[i][k] * v[k * n + j] for k in range(n))
                        + math.fsum(spread[j][k] * v[i * n + k] for k in range(n))
                    )
            return found

        h = 1.0 / 400
        for _ in range(400):
            a = slope(state)
            b = slope([x + h / 2 * y for x, y in zip(state, a, strict=True)])
            c = slope([x + h / 2 * y for x, y in zip(state, b, strict=True)])
            d = slope([x + h * y for x, y in zip(state, c, strict=True)])
            state = [
                x + h / 6 * (p + 2 * q + 2 * r + s)
                for x, p, q, r, s in zip(state, a, b, c, d, strict=True)
            ]
        for backend in BACKENDS:
            with use_backend(backend):
                errors = []
                for steps in (4, 8):
                    found = evolve_split(
                        [spread] * 2, flow, start, (0.0, 1.0), steps=steps
                    )
                    self.assertTrue(found.completed)
                    errors.append(math.dist(entries(found.states[-1]), state))
                    self.assertLess(errors[-1], found.errors[-1])
                self.assertAlmostEqual(math.log2(errors[0] / errors[1]), 2.0, delta=0.2)
        limited = evolve_split([spread] * 2, flow, start, (0.0, 1.0), max_rank=1)
        self.assertFalse(limited.completed)
        with self.assertRaises(ValueError):
            evolve_split([spread], flow, start, (0.0, 1.0))


class FeedbackTests(unittest.TestCase):
    """Value functions against Riccati equations and a complete grid."""

    def test_linear_systems_with_quadratic_cost(self) -> None:
        """Three states, one of them unstable without control."""
        a = ((0.4, 0.5, 0.0), (-0.3, -0.5, 0.4), (0.0, -0.2, -0.6))
        b = ((1.0, 0.0), (0.0, 0.0), (0.0, 0.5))
        weights = (0.5, 0.8)
        exact = solve_continuous_riccati(
            a,
            b,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ((0.5, 0.0), (0.0, 0.8)),
        )
        for backend in BACKENDS:
            with use_backend(backend):
                found = solve_tensor_feedback(
                    lambda x: [
                        math.fsum(p * v for p, v in zip(row, x, strict=True))
                        for row in a
                    ],
                    lambda x: b,
                    lambda x: math.fsum(v * v for v in x),
                    weights,
                    [(-1.0, 1.0)] * 3,
                    start=lambda x: (-1.5 * x[0], 0.0),
                    degree=2,
                )
                self.assertTrue(found.converged, found.reason)
                self.assertLess(found.residual, 1e-8)
                for x in ((0.5, -0.3, 0.8), (-1.0, 0.2, 0.1)):
                    value = math.fsum(
                        exact.cost[i][j] * x[i] * x[j]
                        for i in range(3)
                        for j in range(3)
                    )
                    self.assertAlmostEqual(found.value(x) / value, 1.0, delta=1e-7)
        x = (0.5, -0.3, 0.8)
        path = found.closed_loop(x, 20.0)
        self.assertTrue(path.inside)
        self.assertAlmostEqual(path.cost, found.value(x), delta=1e-5)
        self.assertLess(max(map(abs, path.states[-1])), 1e-3)
        with self.assertRaises(ValueError):
            found.value((2.0, 0.0, 0.0))

    def test_noise_and_discount_against_a_grid(self) -> None:
        """One nonlinear state next to the method on a complete grid."""
        found = solve_tensor_feedback(
            lambda x: [-(x[0] ** 3)],
            lambda x: [[1.0]],
            lambda x: x[0] ** 2,
            [0.5],
            [(-2.0, 2.0)],
            noise=[0.4],
            discount=1.0,
            degree=12,
        )
        self.assertTrue(found.converged)
        self.assertLess(found.residual, 1e-3)
        grid = solve_hjb(
            lambda x, u: [-(x[0] ** 3) + u[0]],
            lambda x, u: x[0] ** 2 + 0.5 * u[0] ** 2,
            [(-1.5 + 0.02 * k,) for k in range(151)],
            [(-2.0, 2.0, 201)],
            noise=lambda x: [0.4],
            discount=1.0,
        )
        for x in (-0.8, 0.0, 0.5):
            self.assertAlmostEqual(found.value([x]), grid.value([x]), delta=0.02)
        with self.assertRaises(ValueError):
            solve_tensor_feedback(
                lambda x: [0.0],
                lambda x: [[1.0]],
                lambda x: 1.0,
                [1.0],
                [(-1.0, 1.0)],
                noise=[1.0],
            )
        failed = solve_tensor_feedback(
            lambda x: [x[0]],
            lambda x: [[1.0]],
            lambda x: x[0] ** 2,
            [1.0],
            [(-1.0, 1.0)],
            degree=2,
            max_iterations=2,
        )
        self.assertFalse(failed.converged)


if __name__ == "__main__":
    unittest.main()
