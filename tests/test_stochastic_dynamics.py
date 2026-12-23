"""Stochastic dynamics against closed forms and exact enumeration."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction
from statistics import NormalDist

import numpy as np

from uncertis.dynamics.stochastic import (
    DiffusionGrid,
    DiffusionProcess,
    almost_sure_rate,
    descend_free_energy,
    mean_square_rate,
    simulate_paths,
)
from uncertis.dynamics.stochastic.process import advance
from uncertis.numerics import admath
from uncertis.numerics.linalg import DominantFactor, lu_solve, matrix_exponential


def ornstein_uhlenbeck() -> DiffusionProcess:
    """Return ``dX = -X dt + dW``."""
    return DiffusionProcess(lambda t, x: [-x[0]], lambda t, x: [[1.0]], 1)


def bell(mean: float, variance: float):
    """Return a normal density as a function of a state."""
    size = math.sqrt(2.0 * math.pi * variance)
    return lambda x: math.exp(-((x[0] - mean) ** 2) / (2.0 * variance)) / size


class DominantFactorTests(unittest.TestCase):
    """The factors against a general solver."""

    def test_both_systems(self) -> None:
        """The matrix and its transpose are solved from the same factors."""
        draw = random.Random(3)
        n = 14
        dense = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in (i - 4, i - 1, i + 1, i + 5):
                if 0 <= j < n:
                    dense[i][j] = draw.uniform(-1.0, 1.0)
            dense[i][i] = 1.1 * sum(map(abs, dense[i])) + 0.2
        right = [draw.gauss(0.0, 1.0) for _ in range(n)]
        factor = DominantFactor([{j: v for j, v in enumerate(r) if v} for r in dense])
        turned = [list(column) for column in zip(*dense, strict=True)]
        for found, matrix in (
            (factor.solve(right), dense),
            (factor.solve_transposed(right), turned),
        ):
            for a, b in zip(found, lu_solve(matrix, right), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_rare_events_keep_their_digits(self) -> None:
        """A chain that is left after a time of 1e36, against exact fractions.

        In every state the chain moves back with the rate 0.9 and forward with 0.1.
        The time to the end follows from the times between neighbours.
        """
        n = 38
        forward, back = Fraction(0.1), Fraction(0.9)
        steps = [1 / forward]
        for _ in range(n - 1):
            steps.append((1 + back * steps[-1]) / forward)
        exact = [sum(steps[i:], Fraction(0)) for i in range(n)]
        rows, sums = [], []
        for i in range(n):
            row = {}
            if i:
                row[i - 1] = -float(back)
            if i < n - 1:
                row[i + 1] = -float(forward)
            rows.append(row)
            sums.append(float(forward) if i == n - 1 else 0.0)
        found = DominantFactor(rows, sums).solve([1.0] * n)
        self.assertGreater(exact[0], 10**35)
        for a, b in zip(found, exact, strict=True):
            self.assertLess(abs(a / float(b) - 1.0), 1e-13)
        # The same chain with a stored diagonal.
        for i, row in enumerate(rows):
            row[i] = sums[i] - sum(row.values())
        try:
            plain = DominantFactor(rows).solve([1.0] * n)
        except ArithmeticError:
            plain = [0.0] * n
        self.assertGreater(abs(plain[0] / float(exact[0]) - 1.0), 0.5)

    def test_every_entry_for_random_chains(self) -> None:
        """Rates over twenty orders of magnitude, against rational elimination.

        The chains are left from a few states only, also from the first one. The
        entries of both solutions are compared one by one.
        """
        draw = random.Random(8)
        for _ in range(20):
            n = draw.randint(2, 9)
            rows: list[dict[int, float]] = []
            for i in range(n):
                others = {(i + 1) % n, draw.randrange(n), draw.randrange(n)} - {i}
                rows.append({j: -(10.0 ** draw.uniform(-10, 10)) for j in others})
            sums = [draw.choice([0.0, 10.0 ** draw.uniform(-14, 0)]) for _ in rows]
            sums[0] = 10.0 ** draw.uniform(-14, 0)
            right = [draw.choice([0.0, draw.random()]) for _ in rows]
            exact = [[Fraction(row.get(j, 0.0)) for j in range(n)] for row in rows]
            for i, row in enumerate(exact):
                row[i] = Fraction(sums[i]) - sum(row)
            factor = DominantFactor(rows, sums)
            for found, matrix in (
                (factor.solve(right), exact),
                (factor.solve_transposed(right), list(zip(*exact, strict=True))),
            ):
                # Without rounding, any order of the elimination gives the solution.
                work = [
                    [*row, Fraction(b)] for row, b in zip(matrix, right, strict=True)
                ]
                for k in range(n):
                    work[k] = [v / work[k][k] for v in work[k]]
                    for i in range(n):
                        if i != k:
                            f = work[i][k]
                            work[i] = [
                                u - f * v for u, v in zip(work[i], work[k], strict=True)
                            ]
                for x, line in zip(found, work, strict=True):
                    self.assertAlmostEqual(x, float(line[-1]), delta=1e-14 * abs(x))

    def test_rows_that_are_not_those_of_a_chain(self) -> None:
        """A positive entry beside the diagonal, or a negative sum."""
        for rows, sums in (
            ([{1: 1.0}, {0: -1.0}], [1.0, 1.0]),
            ([{1: -1.0}, {0: -1.0}], [1.0, -1.0]),
            ([{1: -1.0}, {0: -1.0}], [1.0]),
        ):
            with self.assertRaises(ValueError):
                DominantFactor(rows, sums)
        with self.assertRaises(ArithmeticError):
            DominantFactor([{1: -1.0}, {0: -1.0}], [0.0, 0.0])

    def test_singular_matrix_is_refused(self) -> None:
        """Rows that add to zero in every row have no inverse."""
        rows = [{0: 1.0, 1: -1.0}, {0: -1.0, 1: 2.0, 2: -1.0}, {1: -1.0, 2: 1.0}]
        with self.assertRaises(ArithmeticError):
            DominantFactor(rows)


class SchemeTests(unittest.TestCase):
    """Orders of the schemes, without sampling errors where possible."""

    def setUp(self) -> None:
        """Prepare a linear process whose two noises do not commute."""
        self.a = [[-0.5, 1.0], [-1.0, -0.3]]
        self.b = [[[0.3, 0.1], [0.0, 0.2]], [[0.1, -0.4], [0.2, 0.0]]]
        self.process = DiffusionProcess(
            lambda t, x: [-0.5 * x[0] + x[1], -x[0] - 0.3 * x[1]],
            lambda t, x: [
                [0.3 * x[0] + 0.1 * x[1], 0.1 * x[0] - 0.4 * x[1]],
                [0.2 * x[1], 0.2 * x[0]],
            ],
            2,
        )

    def error(self, scheme: str, steps: int) -> float:
        """Return the error of ``E[X X']`` at time one without sampling.

        The three-point variables and signs of a step take 18 combinations. For a
        linear process each gives a matrix, so the exact mean over all paths is a
        power of one matrix. The same holds for the process itself.
        """
        eye = np.eye(2)
        a, b = np.array(self.a), [np.array(m) for m in self.b]
        flow = np.kron(a, eye) + np.kron(eye, a) + sum(np.kron(m, m) for m in b)
        exact = np.array(matrix_exponential(flow.tolist()))
        h = 1.0 / steps
        root = math.sqrt(3.0 * h)
        points = [(0.0, 2 / 3), (root, 1 / 6), (-root, 1 / 6)]
        total = np.zeros((4, 4))
        for (u, p), (v, q), s in itertools.product(points, points, (1.0, -1.0)):
            signs = np.array([[[0.0], [0.0]], [[s], [0.0]]])
            columns = [
                advance(
                    self.process,
                    scheme,
                    0.0,
                    [np.array([e[0]]), np.array([e[1]])],
                    h,
                    [np.array([u]), np.array([v])],
                    signs if scheme == "weak2" else None,
                    1,
                )
                for e in eye
            ]
            m = np.array([[float(entry[0]) for entry in c] for c in columns]).T
            total += 0.5 * p * q * np.kron(m, m)
        start = np.kron([1.0, 0.5], [1.0, 0.5])
        return float(
            abs(np.linalg.matrix_power(total, steps) @ start - exact @ start).max()
        )

    def test_weak_orders(self) -> None:
        """Mean values converge with the first and with the second order."""
        for scheme, order in (("euler", 1.0), ("weak2", 2.0)):
            rough, fine = self.error(scheme, 16), self.error(scheme, 32)
            self.assertAlmostEqual(math.log2(rough / fine), order, delta=0.06)
        self.assertLess(self.error("weak2", 32), 2e-4)

    def test_weak_order_with_curved_noise(self) -> None:
        """All paths of a square root process are enumerated for one noise."""
        rate, level, size, start = 0.5, 1.0, 0.6, 1.5
        process = DiffusionProcess(
            lambda t, x: [rate * (level - x[0])],
            lambda t, x: [[size * admath.sqrt(x[0])]],
            1,
        )
        fade = math.exp(-rate)
        mean = level + (start - level) * fade
        spread = (
            size**2
            / rate
            * (start * (fade - fade**2) + 0.5 * level * (1.0 - fade) ** 2)
        )
        errors = []
        for steps in (4, 8):
            h = 1.0 / steps
            x, weight = np.array([start]), np.array([1.0])
            root = math.sqrt(3.0 * h)
            for k in range(steps):
                kick = np.repeat([0.0, root, -root], len(x))
                x = advance(
                    process, "weak2", k * h, [np.tile(x, 3)], h, [kick], None, len(kick)
                )[0]
                weight = np.concatenate([weight * 2 / 3, weight / 6, weight / 6])
            errors.append(abs(float(weight @ x**2) - mean**2 - spread))
        self.assertAlmostEqual(math.log2(errors[0] / errors[1]), 2.0, delta=0.1)
        self.assertLess(errors[1], 2.5e-4)

    def test_strong_orders(self) -> None:
        """Paths driven by one noise converge with the orders one half and one."""
        process = DiffusionProcess(
            lambda t, x: [0.1 * x[0], x[0] - x[1]],
            lambda t, x: [[0.8 * x[0], 0.0], [0.0, 0.5 * x[1]]],
            2,
        )
        paths, finest = 2000, 512
        draw = np.random.default_rng(11)
        wiener = draw.standard_normal((2, paths, finest)) / math.sqrt(finest)

        def end(scheme: str, steps: int) -> list[object]:
            """Return the states at time one."""
            kicks = wiener.reshape(2, paths, steps, -1).sum(axis=3)
            x = [np.full(paths, 1.0), np.full(paths, 2.0)]
            for k in range(steps):
                x = advance(
                    process,
                    scheme,
                    k / steps,
                    x,
                    1 / steps,
                    kicks[:, :, k],
                    None,
                    paths,
                )
            return x

        # The first state is a geometric Brownian motion with a known path.
        exact = np.exp((0.1 - 0.32) + 0.8 * wiener[0].sum(axis=1))
        for scheme, order in (("euler", 0.5), ("milstein", 1.0), ("heun", 1.0)):
            errors = [
                float(np.sqrt(((end(scheme, n)[0] - exact) ** 2).mean()))
                for n in (16, 32, 64, 128)
            ]
            rate = math.log2(errors[0] / errors[3]) / 3.0
            self.assertAlmostEqual(rate, order, delta=0.12)

    def test_calculus_of_stratonovich(self) -> None:
        """The two calculi differ by the known drift, also over time."""
        process = DiffusionProcess(
            lambda t, x: [0.0],
            lambda t, x: [[(1.0 + t) * x[0] ** 2]],
            1,
            calculus="stratonovich",
        )
        # The correction is b b' / 2 with b = (1 + t) x^2.
        self.assertAlmostEqual(process.drift(0.5, [0.7])[0], 1.5**2 * 0.7**3, places=13)
        self.assertEqual(process.noise(0.5, [2.0]), [[6.0]])
        geometric = DiffusionProcess(
            lambda t, x: [0.0],
            lambda t, x: [[0.3 * x[0]]],
            1,
            calculus="stratonovich",
        )
        found = simulate_paths(
            geometric, [1.0], 1.0, steps=20, paths=40000, scheme="heun", seed=5
        )
        logs = np.log(found.states[-1][:, 0])
        self.assertAlmostEqual(float(logs.mean()), 0.0, delta=0.006)
        self.assertAlmostEqual(float(logs.std()), 0.3, delta=0.005)

    def test_moments_of_many_paths(self) -> None:
        """The simulated moments agree with the exact ones."""
        found = simulate_paths(
            self.process,
            [1.0, 0.5],
            1.0,
            steps=16,
            paths=60000,
            scheme="weak2",
            every=8,
            seed=2,
        )
        self.assertEqual(found.times, (0.0, 0.5, 1.0))
        mean = np.array(matrix_exponential(self.a)) @ [1.0, 0.5]
        self.assertLess(float(abs(found.mean()[-1] - mean).max()), 6e-3)
        spread = found.covariance()[-1]
        self.assertAlmostEqual(float(spread[0, 1]), float(spread[1, 0]), places=12)
        again = simulate_paths(
            self.process,
            [1.0, 0.5],
            1.0,
            steps=16,
            paths=60000,
            scheme="weak2",
            every=8,
            seed=2,
        )
        self.assertTrue(bool((again.states == found.states).all()))

    def test_errors(self) -> None:
        """Noise that does not commute and wrong shapes are refused."""
        with self.assertRaisesRegex(ValueError, "do not commute"):
            simulate_paths(self.process, [1.0, 0.5], 1.0, steps=4, scheme="milstein")
        with self.assertRaisesRegex(ValueError, "scheme"):
            simulate_paths(self.process, [1.0, 0.5], 1.0, steps=4, scheme="rk4")
        with self.assertRaisesRegex(ValueError, "2 states"):
            simulate_paths(self.process, [1.0], 1.0, steps=4, scheme="euler")
        with self.assertRaisesRegex(ValueError, "one row per state"):
            DiffusionProcess(lambda t, x: [x[0]], lambda t, x: [[1.0], [1.0]], 1)
        with self.assertRaisesRegex(ValueError, "calculus"):
            DiffusionProcess(
                lambda t, x: [x[0]], lambda t, x: [[1.0]], 1, calculus="wrong"
            )  # type: ignore[arg-type]


class GridTests(unittest.TestCase):
    """The generator on a grid against integrals in one state."""

    def setUp(self) -> None:
        """Prepare a tilted double well."""
        self.noise = 0.15
        self.process = DiffusionProcess(
            lambda t, x: [-4.0 * x[0] * (x[0] ** 2 - 1.0) - 0.2],
            lambda t, x: [[math.sqrt(2.0 * self.noise)]],
            1,
        )

    def energy(self, x: float) -> float:
        """Return the potential divided by the noise."""
        return ((x * x - 1.0) ** 2 + 0.2 * x) / self.noise

    def test_wells_behind_a_very_high_barrier(self) -> None:
        """Both wells of an even potential weigh the same at 100 times the noise.

        The barrier is one hundred times the noise. The time to cross it is compared
        with the integral formula, whose logarithms are added.
        """
        noise = 0.01
        device = DiffusionProcess(
            lambda t, x: [-4.0 * x[0] * (x[0] ** 2 - 1.0)],
            lambda t, x: [[math.sqrt(2.0 * noise)]],
            1,
        )
        cells, reach = 600, 1.6
        grid = DiffusionGrid(device, [(-reach, reach, cells)])
        density = grid.stationary()
        left = math.fsum(density[: cells // 2]) * grid.volume
        self.assertAlmostEqual(left, 0.5, delta=1e-9)
        times = grid.mean_exit_time(lambda x: x[0] > 0.0)
        start = min(range(cells), key=lambda i: abs(grid.centers[i][0] + 1.0))

        def energy(x: float) -> float:
            """Return the potential divided by the noise."""
            return (x * x - 1.0) ** 2 / noise

        # The weight of the well times the resistance of the barrier, which ends at
        # the center of the first cell beyond zero.
        fine = [-reach + 1e-4 * k for k in range(16_001)]
        well = math.fsum(math.exp(-energy(x)) for x in fine) * 1e-4
        hill = [x for x in fine if x >= -1.0]
        half = math.fsum(math.exp(energy(x) - 100.0) for x in hill) * 1e-4
        beyond = grid.volume / 2
        exact = math.log(well * (half + beyond) / noise) + 100.0
        self.assertAlmostEqual(math.log(times[start]), exact, delta=0.01)
        # From the top every second path returns, and both wells exchange.
        self.assertAlmostEqual(
            grid.relaxation_rate() * times[start] * half / (half + beyond),
            1.0,
            delta=1e-3,
        )

    def test_no_exchange_at_all(self) -> None:
        """Wells between which the rate is below the smallest double."""
        device = DiffusionProcess(
            lambda t, x: [-4.0 * x[0] * (x[0] ** 2 - 1.0)], lambda t, x: [[0.01]], 1
        )
        grid = DiffusionGrid(device, [(-1.6, 1.6, 400)])
        with self.assertRaisesRegex(ArithmeticError, "separate"):
            grid.stationary()

    def test_equilibrium_is_exact_on_any_grid(self) -> None:
        """Ratios of the density are those of Boltzmann on a coarse grid too."""
        for cells in (12, 60):
            grid = DiffusionGrid(self.process, [(-2.0, 2.0, cells)])
            density = grid.stationary()
            self.assertAlmostEqual(math.fsum(density) * grid.volume, 1.0, places=12)
            middle = cells // 2
            for p, x in zip(density, grid.centers, strict=True):
                ratio = self.energy(grid.centers[middle][0]) - self.energy(x[0])
                self.assertAlmostEqual(math.log(p / density[middle]), ratio, delta=1e-8)

    def test_exit_times_committor_and_rate(self) -> None:
        """Three questions about a rare event against integrals."""
        grid = DiffusionGrid(self.process, [(-2.0, 2.0, 400)])
        h = 0.01
        low = [x[0] for x in grid.centers]
        up = [math.exp(self.energy(x)) for x in low]
        down = [math.exp(-self.energy(x)) for x in low]
        a = max(i for i, x in enumerate(low) if x < -1.0)
        b = min(i for i, x in enumerate(low) if x > 1.0)
        fine = 20
        ladder = [low[a] + (j + 0.5) * h / fine for j in range((b - a) * fine)]
        weights = [math.exp(self.energy(x)) * h / fine for x in ladder]
        barrier = math.fsum(weights)

        wells = grid.committor(lambda x: x[0] < -1.0, lambda x: x[0] > 1.0)
        for i in (a, a + 40, a + 100, b - 30, b):
            exact = math.fsum(weights[: (i - a) * fine]) / barrier
            self.assertAlmostEqual(wells[i], exact, delta=2e-5)

        time = grid.mean_exit_time(lambda x: x[0] > 1.0)[a]
        mass = [math.fsum(down[: i + 1]) * h for i in range(len(low))]
        exact = 0.0
        for i in range(a, b):
            exact += 0.5 * (up[i] * mass[i] + up[i + 1] * mass[i + 1]) * h / self.noise
        self.assertGreater(time, 100.0)
        self.assertAlmostEqual(time / exact, 1.0, delta=0.01)

        rate = grid.transition_rate(lambda x: x[0] < -1.0, lambda x: x[0] > 1.0)
        exact = self.noise / (math.fsum(down) * h * barrier)
        self.assertAlmostEqual(rate / exact, 1.0, delta=2e-4)
        back = grid.transition_rate(lambda x: x[0] > 1.0, lambda x: x[0] < -1.0)
        self.assertAlmostEqual(rate / back, 1.0, delta=1e-8)

    def test_exit_of_a_free_particle(self) -> None:
        """Absorbing edges give the parabola of the mean exit time."""
        free = DiffusionProcess(lambda t, x: [0.0], lambda t, x: [[0.5]], 1)
        grid = DiffusionGrid(free, [(-1.0, 1.0, 50)], edges="absorbing")
        for u, x in zip(grid.mean_exit_time(), grid.centers, strict=True):
            self.assertAlmostEqual(u, (1.0 - x[0] ** 2) / 0.25, delta=2e-3)
        with self.assertRaisesRegex(ArithmeticError, "no equilibrium"):
            grid.stationary()

    def test_density_in_time(self) -> None:
        """A normal density stays normal, keeps its mass and stays positive."""
        grid = DiffusionGrid(ornstein_uhlenbeck(), [(-6.0, 6.0, 240)])
        exact = bell(2.0 * math.exp(-1.0), 0.5 - 0.4 * math.exp(-2.0))
        for second, limit in ((False, 5e-3), (True, 6e-4)):
            found = grid.evolve(bell(2.0, 0.1), 1.0, steps=100, second_order=second)
            self.assertAlmostEqual(math.fsum(found) * grid.volume, 1.0, places=12)
            worst = max(
                abs(p - exact(x)) for p, x in zip(found, grid.centers, strict=True)
            )
            self.assertLess(worst, limit)
            if not second:
                self.assertGreaterEqual(min(found), 0.0)

    def test_forward_and_backward_equation_agree(self) -> None:
        """The mean of a function is the same from both equations."""
        grid = DiffusionGrid(self.process, [(-2.0, 2.0, 60)])
        start = grid.evolve(bell(-1.0, 0.02), 1e-9, steps=1)
        later = grid.evolve(start, 2.0, steps=30)
        values = grid.expectation(lambda x: math.sin(x[0]), 2.0, steps=30)
        self.assertAlmostEqual(
            math.fsum(
                p * math.sin(x[0]) for p, x in zip(later, grid.centers, strict=True)
            ),
            math.fsum(p * v for p, v in zip(start, values, strict=True)),
            delta=1e-11,
        )

    def test_relaxation_rate(self) -> None:
        """The slowest rate is one for the process of Ornstein and Uhlenbeck."""
        grid = DiffusionGrid(ornstein_uhlenbeck(), [(-5.0, 5.0, 200)])
        self.assertAlmostEqual(grid.relaxation_rate(), 1.0, delta=2e-3)

    def test_noise_that_depends_on_the_state(self) -> None:
        """A square root noise has a gamma density at rest."""
        process = DiffusionProcess(
            lambda t, x: [2.5 - x[0]], lambda t, x: [[admath.sqrt(2.0 * x[0])]], 1
        )
        grid = DiffusionGrid(process, [(0.0, 25.0, 250)])
        for p, x in zip(grid.stationary(), grid.centers, strict=True):
            exact = x[0] ** 1.5 * math.exp(-x[0]) / math.gamma(2.5)
            self.assertAlmostEqual(p, exact, delta=1e-3)

    def test_two_states_without_detailed_balance(self) -> None:
        """A rotating flow has the same equilibrium as the gradient flow."""
        process = DiffusionProcess(
            lambda t, x: [-x[0] - 2.0 * x[1], 2.0 * x[0] - x[1]],
            lambda t, x: [[1.0, 0.0], [0.0, 1.0]],
            2,
        )
        errors = []
        for cells in (14, 28):
            grid = DiffusionGrid(process, [(-3.5, 3.5, cells)] * 2)
            errors.append(
                max(
                    abs(p - math.exp(-(x[0] ** 2) - x[1] ** 2) / math.pi)
                    for p, x in zip(grid.stationary(), grid.centers, strict=True)
                )
            )
        self.assertLess(errors[1], 0.012)
        self.assertGreater(errors[0] / errors[1], 2.5)

    def test_errors(self) -> None:
        """Impossible grids and questions are refused."""
        process = ornstein_uhlenbeck()
        with self.assertRaisesRegex(ValueError, "one axis"):
            DiffusionGrid(process, [(-1.0, 1.0, 8)] * 2)
        with self.assertRaisesRegex(ValueError, "edges"):
            DiffusionGrid(process, [(-1.0, 1.0, 8)], edges="open")
        with self.assertRaisesRegex(ValueError, "empty"):
            DiffusionGrid(process, [(1.0, -1.0, 8)])
        grid = DiffusionGrid(process, [(-1.0, 1.0, 8)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            grid.committor(lambda x: x[0] < 0.5, lambda x: x[0] > 0.0)
        with self.assertRaisesRegex(ValueError, "both sets"):
            grid.committor(lambda x: x[0] < -5.0, lambda x: x[0] > 0.0)
        with self.assertRaisesRegex(ArithmeticError, "no cell"):
            grid.mean_exit_time(lambda x: x[0] > 9.0)
        with self.assertRaisesRegex(ValueError, "8 cells"):
            grid.evolve([1.0, 2.0], 1.0)
        with self.assertRaisesRegex(ValueError, "negative"):
            grid.evolve(lambda x: x[0], 1.0)
        mixed = DiffusionProcess(
            lambda t, x: [-x[0], -x[1]], lambda t, x: [[1.0, 0.0], [0.5, 1.0]], 2
        )
        with self.assertRaisesRegex(ValueError, "couples"):
            DiffusionGrid(mixed, [(-1.0, 1.0, 4)] * 2)


class StabilityTests(unittest.TestCase):
    """Growth rates against closed forms."""

    def test_scaling_and_rotation(self) -> None:
        """Noise that scales and turns the state has both rates in closed form."""
        a, w, s, r = 0.2, 1.3, 0.5, 0.4
        matrix, noise = [[a, -w], [w, a]], [[s, -r], [r, s]]
        self.assertAlmostEqual(
            almost_sure_rate(matrix, [noise]), a - s * s / 2 + r * r / 2, places=9
        )
        self.assertAlmostEqual(
            mean_square_rate(matrix, [noise]), 2 * a + s * s + r * r, places=11
        )
        self.assertAlmostEqual(
            almost_sure_rate(matrix, [noise], calculus="stratonovich"), a, places=9
        )

    def test_free_particle_with_a_random_spring(self) -> None:
        """The exponent is that of a white-noise potential at zero energy."""
        for size in (0.7, 2.0):
            found = almost_sure_rate(
                [[0.0, 1.0], [0.0, 0.0]], [[[0.0, 0.0], [size, 0.0]]]
            )
            exact = 6 ** (1 / 3) * math.sqrt(math.pi) / (2 * math.gamma(1 / 6))
            self.assertAlmostEqual(found, exact * size ** (2 / 3), delta=1e-4)

    def test_oscillator_with_a_random_spring(self) -> None:
        """For weak noise the exponent is an eighth of the squared noise."""
        found = almost_sure_rate([[0.0, 1.0], [-1.0, 0.0]], [[[0.0, 0.0], [0.1, 0.0]]])
        self.assertAlmostEqual(found, 0.00125, delta=2e-6)

    def test_paths_decay_while_the_mean_square_grows(self) -> None:
        """The two notions of stability can disagree."""
        matrix, noise = [[0.0, 1.0], [-1.0, -0.1]], [[0.0, 0.0], [0.5, 0.0]]
        self.assertLess(almost_sure_rate(matrix, [noise]), -0.01)
        self.assertGreater(mean_square_rate(matrix, [noise]), 0.01)
        # Independent check of the first: simulated growth of log|x|.
        process = DiffusionProcess(
            lambda t, x: [x[1], -x[0] - 0.1 * x[1]],
            lambda t, x: [[0.0], [0.5 * x[0]]],
            2,
        )
        found = simulate_paths(
            process,
            [1.0, 0.0],
            60.0,
            steps=3000,
            paths=1500,
            scheme="heun",
            every=1500,
            seed=8,
        )
        logs = np.log((found.states[1:] ** 2).sum(axis=2)) / 2.0
        growth = (logs[1] - logs[0]) / 30.0
        error = float(growth.std()) / math.sqrt(1500.0)
        self.assertLess(
            abs(float(growth.mean()) - almost_sure_rate(matrix, [noise])), 4.5 * error
        )
        self.assertLess(error, 0.003)

    def test_errors(self) -> None:
        """Shapes and names are checked."""
        with self.assertRaisesRegex(ValueError, "two states"):
            almost_sure_rate([[1.0]], [[[1.0]]])
        with self.assertRaisesRegex(ValueError, "size of the system"):
            mean_square_rate([[1.0]], [[[1.0, 0.0], [0.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "calculus"):
            mean_square_rate([[1.0]], [[[1.0]]], calculus="other")  # type: ignore[arg-type]


class GradientFlowTests(unittest.TestCase):
    """Steps of the scheme of Jordan, Kinderlehrer and Otto."""

    def test_linear_diffusion_in_a_parabola(self) -> None:
        """Mean and equilibrium are those of the exact minimizing steps."""
        n = 80
        start = [NormalDist(2.0, 0.3).inv_cdf((i + 0.5) / n) for i in range(n)]
        flow = descend_free_energy(
            start, 6.0, steps=60, potential=lambda x: x * x / 2.0, diffusion=0.5
        )
        for k in (1, 10, 60):
            mean = math.fsum(flow.positions[k]) / n
            self.assertAlmostEqual(mean, 2.0 * 1.1**-k, delta=1e-11)
        self.assertTrue(
            all(b <= a for a, b in zip(flow.energies, flow.energies[1:], strict=False))
        )
        middle, density = flow.density()
        k = n // 2 - 1
        self.assertAlmostEqual(density[k], math.pi**-0.5, delta=0.01)
        self.assertAlmostEqual(middle[k], 0.0, delta=0.01)

    def test_gas_in_a_porous_medium(self) -> None:
        """The front of a gas moves with the third root of the time."""
        radius = (0.75 / math.sqrt(12.0)) ** (1 / 3) * math.sqrt(12.0)

        def quantile(level: float) -> float:
            """Return the quantile of the parabola on ``[-1, 1]``."""
            low, high = -1.0, 1.0
            for _ in range(60):
                z = 0.5 * (low + high)
                if 0.75 * (z - z**3 / 3.0) + 0.5 < level:
                    low = z
                else:
                    high = z
            return low

        n = 100
        shape = [radius * quantile((i + 0.5) / n) for i in range(n)]
        flow = descend_free_energy(shape, 7.0, steps=200, diffusion=1.0, exponent=2.0)
        for found, x in zip(flow.positions[-1], shape, strict=True):
            self.assertAlmostEqual(found, 2.0 * x, delta=0.02)

    def test_particles_that_repel_each_other(self) -> None:
        """Logarithmic repulsion in a parabola gives the law of the semicircle."""
        n = 40
        flow = descend_free_energy(
            [(i + 0.5) / n - 0.5 for i in range(n)],
            10.0,
            steps=20,
            potential=lambda x: x * x / 2.0,
            interaction=lambda z: -0.5 * admath.log(z * z),
        )
        middle, density = flow.density()
        for k in (8, 15, 19):
            exact = math.sqrt(2.0 - middle[k] ** 2) / math.pi
            self.assertAlmostEqual(density[k], exact, delta=0.012)

    def test_errors(self) -> None:
        """Unordered quantiles and negative diffusion are refused."""
        with self.assertRaisesRegex(ValueError, "increasing"):
            descend_free_energy([0.0, 2.0, 1.0], 1.0, steps=1)
        with self.assertRaisesRegex(ValueError, "negative"):
            descend_free_energy([0.0, 1.0, 2.0], 1.0, steps=1, diffusion=-1.0)


if __name__ == "__main__":
    unittest.main()
