"""Optimal control against closed forms, and the methods against each other."""

from __future__ import annotations

import math
import random
import unittest
from decimal import Decimal, localcontext

from uncertis.dynamics.control import (
    ChanceConstraint,
    LinearStochasticSystem,
    OptimalControlProblem,
    optimize_trajectory,
    runge_kutta_step,
    solve_by_collocation,
    solve_continuous_riccati,
    solve_discrete_riccati,
    solve_extremal,
    solve_hjb,
    steer_distribution,
)
from uncertis.dynamics.control.stagewise import stage_solver
from uncertis.numerics import admath
from uncertis.numerics.linalg import from_dense


def product(a, b) -> list[list[float]]:
    """Return a matrix product."""
    columns = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(row, c, strict=True)) for c in columns]
        for row in a
    ]


def total(*parts) -> list[list[float]]:
    """Return the sum of ``factor * matrix``."""
    return [
        [math.fsum(f * m[i][j] for f, m in parts) for j in range(len(parts[0][1][0]))]
        for i in range(len(parts[0][1]))
    ]


def largest(a) -> float:
    """Return the largest entry in absolute value."""
    return max(abs(v) for row in a for v in row)


def turned(a) -> list[tuple[float, ...]]:
    """Return the transposed matrix."""
    return list(zip(*a, strict=True))


def orthogonal(n: int, rng: random.Random) -> list[list[float]]:
    """Return a random matrix with orthonormal rows."""
    rows: list[list[float]] = []
    for _ in range(n):
        row = [rng.gauss(0.0, 1.0) for _ in range(n)]
        for other in rows * 2:
            shadow = math.fsum(x * y for x, y in zip(row, other, strict=True))
            row = [x - shadow * y for x, y in zip(row, other, strict=True)]
        size = math.sqrt(math.fsum(x * x for x in row))
        rows.append([x / size for x in row])
    return rows


def with_axes(axes, values) -> list[list[float]]:
    """Return the symmetric matrix with given axes and eigenvalues."""
    n = len(values)
    return [
        [
            math.fsum(axes[k][i] * values[k] * axes[k][j] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]


def in_sixty_digits(a, b, q, start) -> list[list[float]]:
    """Return the solution for a unit control weight, refined by Newton's method.

    Every step solves ``F'X + X F = -R`` for all entries of ``X`` at once.
    """
    n = len(a)
    states = range(n)
    with localcontext(prec=60):
        a, b, q, p = (
            [[Decimal(v) for v in row] for row in matrix] for matrix in (a, b, q, start)
        )
        g = [[sum(x * y for x, y in zip(u, v, strict=True)) for v in b] for u in b]
        for _ in range(8):
            gp = [
                [sum(g[i][k] * p[k][j] for k in states) for j in states] for i in states
            ]
            f = [[a[i][j] - gp[i][j] for j in states] for i in states]
            rows = []
            for i in states:
                for j in states:
                    row = [Decimal(0)] * (n * n + 1)
                    for k in states:
                        row[k * n + j] += f[k][i]
                        row[i * n + k] += f[k][j]
                        row[-1] -= p[i][k] * a[k][j] + a[k][i] * p[k][j]
                        row[-1] += p[i][k] * gp[k][j]
                    row[-1] -= q[i][j]
                    rows.append(row)
            for k in range(n * n):
                best = max(range(k, n * n), key=lambda i, k=k: abs(rows[i][k]))
                rows[k], rows[best] = rows[best], rows[k]
                for i in range(n * n):
                    factor = rows[i][k] / rows[k][k] if i != k else 0
                    if factor:
                        rows[i] = [
                            x - factor * y
                            for x, y in zip(rows[i], rows[k], strict=True)
                        ]
            for k in range(n * n):
                p[k // n][k % n] += rows[k][-1] / rows[k][k]
        return [[float(v) for v in row] for row in p]


class RiccatiTests(unittest.TestCase):
    """The linear-quadratic regulator."""

    def test_double_integrator_has_a_closed_form(self) -> None:
        """``K = (1, sqrt 2)`` for a unit position and control weight."""
        found = solve_continuous_riccati(
            [[0, 1], [0, 0]], [[0], [1]], [[1, 0], [0, 0]], [[1]]
        )
        root = math.sqrt(2.0)
        for row, exact in zip(found.cost, ((root, 1.0), (1.0, root)), strict=True):
            for a, b in zip(row, exact, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-13)
        self.assertAlmostEqual(found.gain[0][0], 1.0, delta=1e-13)
        self.assertAlmostEqual(found.gain[0][1], root, delta=1e-13)
        for pole in found.poles:
            self.assertAlmostEqual(pole.real, -root / 2, delta=1e-12)

    def test_scalar_discrete_equation(self) -> None:
        """The positive root of a quadratic equation."""
        a, b, q, r = 1.5, 0.7, 2.0, 0.3
        found = solve_discrete_riccati([[a]], [[b]], [[q]], [[r]])
        # b^2 p^2 + (r - a^2 r - q b^2) p - q r = 0
        half = (r - a * a * r - q * b * b) / (2 * b * b)
        exact = -half + math.sqrt(half * half + q * r / (b * b))
        self.assertAlmostEqual(found.cost[0][0], exact, delta=1e-13)

    def test_random_systems_satisfy_the_equations(self) -> None:
        """The residual is formed here from the definition."""
        rng = random.Random(4)
        for case in range(12):
            n, m = rng.randint(1, 5), rng.randint(1, 2)
            size = 10.0 ** rng.randint(-2, 1)
            a = [[size * rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
            b = [[rng.gauss(0, 1) for _ in range(m)] for _ in range(n)]
            c = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
            q = product(turned(c), c)
            r = [
                [float(i == j) * rng.uniform(0.1, 2) for j in range(m)]
                for i in range(m)
            ]
            s = [[0.1 * rng.gauss(0, 1) for _ in range(m)] for _ in range(n)]
            q = total(
                (1.0, q), (1.0, [[float(i == j) for j in range(n)] for i in range(n)])
            )
            with self.subTest(case=case):
                p = solve_continuous_riccati(a, b, q, r, cross_cost=s)
                closed = total((1.0, a), (-1.0, product(b, p.gain)))
                # A'P + P A + Q - (P B + S) K = 0
                left = product(turned(a), p.cost)
                rest = total(
                    (1.0, left),
                    (1.0, turned(left)),
                    (1.0, q),
                    (-1.0, product(total((1.0, product(p.cost, b)), (1.0, s)), p.gain)),
                )
                self.assertLess(largest(rest), 1e-9 * (largest(q) + largest(left)))
                self.assertLess(max(v.real for v in p.poles), 0.0)
                self.assertLess(
                    largest(total((1.0, closed), (-1.0, p.closed_loop))), 1e-9
                )
                d = solve_discrete_riccati(a, b, q, r, cross_cost=s)
                self.assertLess(d.residual, 1e-11)
                self.assertLess(max(map(abs, d.poles)), 1.0)

    def test_fast_and_slow_modes_together(self) -> None:
        """Closed-loop rates that differ by a factor of up to a million.

        In the axes of an orthogonal matrix the problem falls into scalar ones with
        ``p = (a + sqrt(a^2 + g q)) / g``.
        """
        rng = random.Random(5)
        for g, q, a in (
            ((3e4, 1.0, 1e-3), (1e2, 1.0, 1.0), (0.1, -0.2, 0.05)),
            ((1e6, 1e-2, 1.0), (10.0, 1e-3, 1.0), (0.01, 0.02, -0.01)),
            ((4e8, 1.0, 1.0), (1.0, 1.0, 1.0), (0.001, 0.002, 0.001)),
        ):
            axes = orthogonal(3, rng)
            unit = [[float(i == j) for j in range(3)] for i in range(3)]
            control = [
                [axes[k][i] * math.sqrt(g[k]) for k in range(3)] for i in range(3)
            ]
            found = solve_continuous_riccati(
                with_axes(axes, a), control, with_axes(axes, q), unit
            )
            exact = [
                (x + math.sqrt(x * x + y * z)) / y
                for x, y, z in zip(a, g, q, strict=True)
            ]
            error = total((1.0, found.cost), (-1.0, with_axes(axes, exact)))
            self.assertLess(largest(error), 1e-13 * max(exact))
            self.assertLess(found.residual, 1e-12)

    def test_all_digits_of_badly_scaled_problems(self) -> None:
        """Strengths of the control between 0.01 and 1e9, against sixty digits.

        The terms of the equation nearly cancel. When its residual is formed from
        rounded products, one to three digits are lost here.
        """
        for seed in (19, 55, 71, 83):
            rng = random.Random(seed)
            n = rng.randint(2, 4)
            g = [10.0 ** rng.uniform(-2, 9) for _ in range(n)]
            q = [10.0 ** rng.uniform(-4, 2) for _ in range(n)]
            a = [rng.choice([-1, 1]) * 10.0 ** rng.uniform(-3, 2) for _ in range(n)]
            axes = orthogonal(n, rng)
            unit = [[float(i == j) for j in range(n)] for i in range(n)]
            drift, weight = with_axes(axes, a), with_axes(axes, q)
            weight = total((0.5, weight), (0.5, turned(weight)))
            control = [
                [axes[k][i] * math.sqrt(g[k]) for k in range(n)] for i in range(n)
            ]
            found = solve_continuous_riccati(drift, control, weight, unit).cost
            exact = in_sixty_digits(drift, control, weight, found)
            error = largest(total((1.0, found), (-1.0, exact)))
            self.assertLess(error, 2e-15 * largest(exact), seed)

    def test_state_costs_of_lower_rank(self) -> None:
        """``C'C`` in floating point has eigenvalues just below zero."""
        for seed in (58, 87, 1779):
            rng = random.Random(seed)
            outputs = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(5)]
            weight = [
                [sum(row[i] * row[j] for row in outputs) for j in range(6)]
                for i in range(6)
            ]
            drift = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(6)]
            control = [[rng.gauss(0, 1)] for _ in range(6)]
            found = solve_continuous_riccati(drift, control, weight, [[1.0]])
            self.assertLess(found.residual, 1e-9)
        with self.assertRaisesRegex(ValueError, "semidefinite"):
            solve_continuous_riccati([[0.0]], [[1.0]], [[-1.0]], [[1.0]])

    def test_problems_without_a_solution_are_named(self) -> None:
        """An unstable mode without control, and a neutral one without cost."""
        with self.assertRaisesRegex(ArithmeticError, "stabilizing"):
            solve_continuous_riccati(
                [[1, 0], [0, -1]], [[0], [1]], [[1, 0], [0, 1]], [[1]]
            )
        with self.assertRaisesRegex(ArithmeticError, "stabilizing"):
            solve_discrete_riccati([[1.0]], [[1.0]], [[0.0]], [[1.0]])
        with self.assertRaisesRegex(ValueError, "positive definite"):
            solve_discrete_riccati([[1.0]], [[1.0]], [[1.0]], [[0.0]])


class TrajectoryTests(unittest.TestCase):
    """Differential dynamic programming."""

    @staticmethod
    def pendulum(limits=None, curvature=True, stages=60):
        """Swing a pendulum up."""

        def rate(t, x, u):
            return [x[1], -9.81 * admath.sin(x[0]) - 0.1 * x[1] + u[0]]

        return optimize_trajectory(
            runge_kutta_step(rate, 0.05),
            lambda k, x, u: 0.0005 * u[0] ** 2,
            lambda x: 100 * ((x[0] - math.pi) ** 2 + x[1] ** 2),
            [0.0, 0.0],
            [[0.5]] * stages,
            control_limits=limits,
            curvature=curvature,
        )

    def test_a_linear_problem_takes_one_step(self) -> None:
        """The gain of a long horizon is that of the regulator."""
        found = optimize_trajectory(
            lambda k, x, u: [x[0] + 0.1 * x[1] + 0.005 * u[0], x[1] + 0.1 * u[0]],
            lambda k, x, u: x[0] ** 2 + 0.1 * x[1] ** 2 + 0.01 * u[0] ** 2,
            lambda x: 0 * x[0],
            [1.0, 0.0],
            [[0.0]] * 150,
        )
        exact = solve_discrete_riccati(
            [[1, 0.1], [0, 1]], [[0.005], [0.1]], [[1, 0], [0, 0.1]], [[0.01]]
        )
        self.assertEqual(found.iterations, 1)
        self.assertAlmostEqual(found.cost, exact.cost[0][0], delta=1e-10)
        for a, b in zip(found.gains[0][0], exact.gain[0], strict=True):
            self.assertAlmostEqual(a, -b, delta=1e-10)
        self.assertAlmostEqual(found.costates[0][0], 2 * exact.cost[0][0], delta=1e-9)

    def test_swing_up_with_and_without_curvature(self) -> None:
        """Both variants reach the same minimum; the full one needs fewer steps."""
        full, short = self.pendulum(), self.pendulum(curvature=False)
        self.assertTrue(full.converged and short.converged)
        self.assertAlmostEqual(full.cost, short.cost, delta=1e-9)
        self.assertLess(full.iterations, short.iterations / 2)

        # The gradient by differences of the simulated cost.
        def cost(controls) -> float:
            step = runge_kutta_step(
                lambda t, x, u: [x[1], -9.81 * math.sin(x[0]) - 0.1 * x[1] + u[0]], 0.05
            )
            x, value = [0.0, 0.0], 0.0
            for k, u in enumerate(controls):
                value += 0.0005 * u[0] ** 2
                x = step(k, x, u)
            return value + 100 * ((x[0] - math.pi) ** 2 + x[1] ** 2)

        base = [list(u) for u in full.controls]
        self.assertAlmostEqual(cost(base), full.cost, delta=1e-10)
        for k in (0, 17, 59):
            up, down = [list(u) for u in base], [list(u) for u in base]
            up[k][0] += 1e-4
            down[k][0] -= 1e-4
            self.assertAlmostEqual((cost(up) - cost(down)) / 2e-4, 0.0, delta=2e-6)

    def test_limits_hold_and_the_conditions_of_the_minimum_too(self) -> None:
        """A bounded torque needs several swings."""
        found = self.pendulum(limits=[(-4.0, 4.0)], stages=100)
        self.assertTrue(found.converged)
        self.assertLessEqual(max(abs(u[0]) for u in found.controls), 4.0)
        self.assertAlmostEqual(found.states[-1][0], math.pi, delta=1e-3)

    def test_active_limits_in_a_linear_problem(self) -> None:
        """The first controls sit at the limit; their gains vanish."""
        found = optimize_trajectory(
            lambda k, x, u: [x[0] + 0.1 * x[1] + 0.005 * u[0], x[1] + 0.1 * u[0]],
            lambda k, x, u: x[0] ** 2 + 0.1 * x[1] ** 2 + 0.01 * u[0] ** 2,
            lambda x: x[0] ** 2 + 0.1 * x[1] ** 2,
            [1.0, 0.0],
            [[0.0]] * 30,
            control_limits=[(-1.0, 1.5)],
        )
        self.assertTrue(found.converged)
        self.assertEqual([u[0] for u in found.controls[:9]], [-1.0] * 9)
        self.assertEqual(found.gains[0], ((0.0, 0.0),))
        # Reference by projected gradient steps with an independent simulation.
        self.assertAlmostEqual(found.cost, 9.01448291156503, delta=1e-9)

    def test_a_step_without_progress_is_not_repeated(self) -> None:
        """Bounded linear problems satisfy the conditions of their only minimum.

        On the seeds 490 and 2626 the step had to be cut so far that its effect was
        lost in the rounding errors. Such steps were accepted, one after the other.
        """
        for seed in (3, 490, 2626, 2627):
            rng = random.Random(seed)
            n, stages = rng.randint(2, 4), rng.randint(8, 24)
            limit = rng.uniform(1.0, 3.0)
            a = [
                [(i == j) + 0.25 * rng.gauss(0, 1) for j in range(n)] for i in range(n)
            ]
            b = [0.4 * rng.gauss(0, 1) for _ in range(n)]
            c = [[rng.gauss(0, 0.5) for _ in range(n)] for _ in range(n)]
            weight = rng.uniform(0.05, 0.3)
            mixed = [rng.gauss(0, 0.05) for _ in range(n)]
            start = [rng.gauss(0, 2) for _ in range(n)]

            def product(row, x):
                return sum(p * q for p, q in zip(row, x, strict=True))

            def step(k, x, u, a=a, b=b):
                return [
                    product(row, x) + v * u[0] for row, v in zip(a, b, strict=True)
                ]

            def cost(k, x, u, c=c, weight=weight, mixed=mixed):
                size = sum(product(row, x) ** 2 for row in c)
                return size + weight * u[0] ** 2 + 2 * u[0] * product(mixed, x)

            def last(x):
                return sum(v * v for v in x)

            def total(controls, start=start):
                x, value = start, 0.0
                for k, u in enumerate(controls):
                    value += cost(k, x, u)
                    x = step(k, x, u)
                return value + last(x)

            found = optimize_trajectory(
                step,
                cost,
                last,
                start,
                [[0.0]] * stages,
                control_limits=[(-limit, limit)],
            )
            with self.subTest(seed=seed):
                self.assertTrue(found.converged)
                self.assertLess(found.iterations, 100)
                for k, (u,) in enumerate(found.controls):
                    costs = []
                    for h in (1.0, -1.0):
                        moved = [list(v) for v in found.controls]
                        moved[k][0] += h
                        costs.append(total(moved))
                    # The cost is a quadratic function of every control.
                    slope = 0.5 * (costs[0] - costs[1])
                    if u == limit:
                        slope = max(slope, 0.0)
                    elif u == -limit:
                        slope = min(slope, 0.0)
                    self.assertLess(abs(slope), 1e-8 * found.cost)

    def test_the_feedback_answers_a_disturbance(self) -> None:
        """A start beside the planned one still ends near the target."""
        found = self.pendulum()
        step = runge_kutta_step(
            lambda t, x, u: [x[1], -9.81 * math.sin(x[0]) - 0.1 * x[1] + u[0]], 0.05
        )

        def end(feedback: bool) -> float:
            x = [0.05, 0.0]
            for k in range(60):
                u = found.control(k, x) if feedback else found.controls[k]
                x = step(k, x, u)
            return math.hypot(x[0] - math.pi, x[1])

        self.assertLess(end(True), 0.05 * end(False))


def cart_pole(t, x, u):
    """Return the rates of a pole on a cart."""
    s, c = admath.sin(x[1]), admath.cos(x[1])
    mass = 1.0 + 0.3 * (1 - c * c)
    return [
        x[2],
        x[3],
        (0.15 * s * x[3] ** 2 + u[0] + 2.943 * c * s) / mass,
        -(0.15 * c * s * x[3] ** 2 + u[0] * c + 12.753 * s) / (0.5 * mass),
    ]


class CollocationTests(unittest.TestCase):
    """The direct and the indirect method."""

    def test_stagewise_elimination_solves_the_newton_system(self) -> None:
        """The structured solution satisfies the full equations."""
        rng = random.Random(8)
        for n, m, count, free, held in (
            (2, 1, 3, False, 0),
            (2, 1, 4, True, 1),
            (3, 2, 3, True, 2),
            (1, 1, 1, True, 1),
        ):
            size = m + count * (n + 2 * m) + int(free)
            whole = size + count * n + held
            table = [[0.0] * whole for _ in range(whole)]
            node = [list(range(m))]
            for k in range(count):
                first = m + k * (n + 2 * m)
                node.append(list(range(first + m, first + m + n + m)))
                local = [*node[k], *range(first, first + m), *node[k + 1]]
                local += [size - 1] if free else []
                half = [[rng.gauss(0, 0.6) for _ in local] for _ in local]
                for i, a in enumerate(local):
                    for j, b in enumerate(local):
                        table[a][b] += math.fsum(
                            p * q for p, q in zip(half[i], half[j], strict=True)
                        )
                for i in range(n):
                    row = size + k * n + i
                    for b in local:
                        table[row][b] = table[b][row] = rng.gauss(0, 0.3)
                    table[row][node[k + 1][i]] += 1.0
                    table[node[k + 1][i]][row] += 1.0
            for i in range(held):
                row = size + count * n + i
                for b in [*node[-1][:n], *([size - 1] if free else [])]:
                    table[row][b] = table[b][row] = rng.gauss(0, 1)
            found = stage_solver(n, m, count, free, held)(from_dense(table), size)
            with self.subTest(states=n, controls=m):
                assert found is not None
                side = [rng.gauss(0, 1) for _ in range(whole)]
                x = found.solve(side)
                rest = [
                    math.fsum(a * b for a, b in zip(row, x, strict=True)) - v
                    for row, v in zip(table, side, strict=True)
                ]
                self.assertLess(max(map(abs, rest)), 1e-10)

    def test_least_energy_transfer_has_a_closed_form(self) -> None:
        """``u = 6 - 12 t`` moves a mass by one in unit time."""
        problem = OptimalControlProblem(
            lambda t, x, u: [x[1], u[0]],
            [0.0, 0.0],
            1,
            1.0,
            running_cost=lambda t, x, u: u[0] ** 2 / 2,
            terminal_constraint=lambda t, x: [x[0] - 1, x[1]],
        )
        found = solve_by_collocation(problem, lambda s: ([s, 0.0], [0.0]))
        self.assertTrue(found.converged and found.minimum)
        self.assertAlmostEqual(found.cost, 6.0, delta=1e-10)
        for t in (0.0, 0.13, 0.5, 0.99):
            self.assertAlmostEqual(found.control(t)[0], 6 - 12 * t, delta=1e-8)
            self.assertAlmostEqual(found.state(t)[0], 3 * t**2 - 2 * t**3, delta=1e-9)
            self.assertAlmostEqual(found.costate(t)[0], -12.0, delta=1e-7)
            self.assertAlmostEqual(found.costate(t)[1], 12 * t - 6, delta=1e-7)

    def test_the_error_of_the_cost_divides_intervals_too(self) -> None:
        """The state equation of an integrator holds exactly on every grid."""
        problem = OptimalControlProblem(
            lambda t, x, u: [0.01 * u[0]],
            [1.0],
            1,
            3.0,
            running_cost=lambda t, x, u: 9.0 * x[0] ** 2 + 1e-4 * u[0] ** 2,
        )
        found = solve_by_collocation(problem, lambda s: ([1.0 - s], [0.0]), intervals=8)
        # Riccati's equation has the solution 3 tanh(3 (3 - t)).
        exact = 3.0 * math.tanh(9.0)
        self.assertTrue(found.converged)
        self.assertLess(abs(found.cost / exact - 1.0), 5e-6)
        self.assertGreater(len(found.times), 9)
        rough = solve_by_collocation(
            problem, lambda s: ([1.0 - s], [0.0]), intervals=8, refinements=0
        )
        self.assertFalse(rough.converged)
        self.assertGreater(abs(rough.cost / exact - 1.0), 1e-3)
        self.assertGreater(rough.error, 1e-4)

    def test_free_final_time(self) -> None:
        """Time against energy: the best duration is the fourth root of 18."""
        problem = OptimalControlProblem(
            lambda t, x, u: [x[1], u[0]],
            [0.0, 0.0],
            1,
            (0.5, 10.0),
            running_cost=lambda t, x, u: 1 + u[0] ** 2 / 2,
            terminal_constraint=lambda t, x: [x[0] - 1, x[1]],
        )
        rough = solve_by_collocation(problem, lambda s: ([s, 0.0], [1 - 2 * s]))
        fine = solve_extremal(problem, rough, segments=2)
        exact = 18.0**0.25
        self.assertAlmostEqual(rough.duration, exact, delta=1e-8)
        self.assertAlmostEqual(fine.duration, exact, delta=1e-13)
        self.assertAlmostEqual(fine.cost, exact + 6 / exact**3, delta=1e-13)
        self.assertLess(fine.hamiltonian_change, 1e-13)

    def test_shortest_time_with_a_bounded_control(self) -> None:
        """Full thrust, then full braking: two units of time."""
        problem = OptimalControlProblem(
            lambda t, x, u: [x[1], u[0]],
            [0.0, 0.0],
            1,
            (0.5, 10.0),
            terminal_cost=lambda t, x: t,
            terminal_constraint=lambda t, x: [x[0] - 1, x[1]],
            control_bounds=[(-1.0, 1.0)],
        )
        found = solve_by_collocation(
            problem, lambda s: ([s, 0.0], [1 - 2 * s]), tolerance=1e-4
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.duration, 2.0, delta=1e-6)
        self.assertAlmostEqual(found.control(0.3)[0], 1.0, delta=1e-5)
        self.assertAlmostEqual(found.control(1.7)[0], -1.0, delta=1e-5)
        with self.assertRaisesRegex(ValueError, "active"):
            solve_extremal(problem, found)

    def test_a_path_constraint_is_kept(self) -> None:
        """A speed limit: accelerate, cruise and brake."""
        problem = OptimalControlProblem(
            lambda t, x, u: [x[1], u[0]],
            [0.0, 0.0],
            1,
            2.0,
            running_cost=lambda t, x, u: u[0] ** 2 / 2,
            terminal_constraint=lambda t, x: [x[0] - 1, x[1]],
            path_constraint=lambda t, x, u: [x[1] - 0.6],
        )
        found = solve_by_collocation(
            problem, lambda s: ([s, 0.5], [0.0]), tolerance=1e-4
        )
        self.assertTrue(found.converged)
        self.assertLess(max(x[1] for x in found.states), 0.6 + 1e-7)
        # u falls linearly to zero at the time a with v(a) = 0.6 and symmetry:
        # a/3 is lost against constant speed on each side.
        a = 1.5 * (2.0 - 1.0 / 0.6)
        self.assertAlmostEqual(found.cost, 2 * (2 * 0.36 / (3 * a)), delta=1e-4)

    def test_both_methods_agree_for_a_cart_with_a_pole(self) -> None:
        """A nonlinear problem of order four; the known cost is 58.8."""
        problem = OptimalControlProblem(
            cart_pole,
            [0.0, 0.0, 0.0, 0.0],
            1,
            2.0,
            running_cost=lambda t, x, u: u[0] ** 2,
            terminal_constraint=lambda t, x: [x[0] - 1, x[1] - math.pi, x[2], x[3]],
        )
        rough = solve_by_collocation(
            problem, lambda s: ([s, math.pi * s, 0.0, 0.0], [0.0]), tolerance=1e-4
        )
        self.assertTrue(rough.converged and rough.minimum)
        fine = solve_extremal(problem, rough)
        self.assertLess(fine.residual, 1e-9)
        self.assertLess(fine.hamiltonian_change, 1e-9)
        self.assertAlmostEqual(fine.cost, 58.8076674, delta=1e-6)
        self.assertAlmostEqual(rough.cost, fine.cost, delta=0.02)
        for k in range(11):
            t = 0.2 * k
            self.assertAlmostEqual(rough.state(t)[1], fine.state(t)[1], delta=2e-3)
            self.assertAlmostEqual(rough.control(t)[0], fine.control(t)[0], delta=0.1)

    def test_wrong_statements_are_refused(self) -> None:
        """Bounds, durations and the number of rates are checked."""

        def field(t, x, u):
            return [u[0]]

        with self.assertRaises(ValueError):
            OptimalControlProblem(field, [0.0], 1, -1.0)
        with self.assertRaises(ValueError):
            OptimalControlProblem(field, [0.0], 1, 1.0, control_bounds=[(1.0, 0.0)])
        with self.assertRaisesRegex(ValueError, "one rate per state"):
            solve_by_collocation(
                OptimalControlProblem(field, [0.0, 1.0], 1, 1.0),
                lambda s: ([0.0, 0.0], [0.0]),
            )


class DynamicProgrammingTests(unittest.TestCase):
    """The equation of Hamilton, Jacobi and Bellman."""

    def test_linear_quadratic_problem_with_noise(self) -> None:
        """``V = P x^2 + s^2 P/r`` and an error of second order."""
        a, q, r, s, rate = 0.2, 1.0, 0.5, 0.6, 0.3
        half = r * (2 * a - rate) / 2
        p = half + math.sqrt(half * half + r * q)

        def error(points: int) -> float:
            law = solve_hjb(
                lambda x, u: [a * x[0] + u[0]],
                lambda x, u: q * x[0] ** 2 + r * u[0] ** 2,
                [[-8 + 16 * k / (2 * points)] for k in range(2 * points + 1)],
                [(-4.0, 4.0, points)],
                noise=lambda x: [s],
                discount=rate,
            )
            self.assertLess(law.residual, 1e-12)
            self.assertAlmostEqual(law.control([1.0])[0], -p / r, delta=0.1)
            return abs(law.value([1.0]) - p - s * s * p / rate)

        self.assertLess(error(81), 0.3 * error(41))

    def test_mean_exit_time_is_exact(self) -> None:
        """``(1 - x^2)/s^2``: central differences are exact for a parabola."""
        law = solve_hjb(
            lambda x, u: [0.0],
            lambda x, u: 1.0,
            [[0.0]],
            [(-1.0, 1.0, 21)],
            noise=lambda x: [0.5],
            exit_cost=lambda x: 0.0,
        )
        for k, value in enumerate(law.values):
            x = -1 + 0.1 * k
            self.assertAlmostEqual(value, (1 - x * x) / 0.25, delta=1e-12)

    def test_shortest_time_to_the_boundary(self) -> None:
        """A kink in the value function is no obstacle."""
        law = solve_hjb(
            lambda x, u: [u[0]],
            lambda x, u: 1.0,
            [[-1.0], [1.0]],
            [(-1.0, 1.0, 21)],
            exit_cost=lambda x: 0.0,
        )
        for k, value in enumerate(law.values):
            self.assertAlmostEqual(value, 1 - abs(-1 + 0.1 * k), delta=1e-12)

    def test_two_states_converge_from_above(self) -> None:
        """The shortest time of a double integrator to a small set."""
        values = []
        for points in (21, 41):
            law = solve_hjb(
                lambda x, u: [x[1], u[0]],
                lambda x, u: 1.0,
                [[-1.0], [1.0]],
                [(-2.0, 2.0, points)] * 2,
                target=lambda x: math.hypot(*x) < 0.21,
                discount=1e-3,
            )
            values.append(law.value([1.0, 0.0]))
            self.assertEqual(law.control([1.0, 0.0]), (-1.0,))
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], 1.6)

    def test_an_infinite_cost_is_reported(self) -> None:
        """Without discount and target the time never ends."""
        with self.assertRaisesRegex(ArithmeticError, "infinite"):
            solve_hjb(
                lambda x, u: [u[0]],
                lambda x, u: 1.0,
                [[-1.0], [1.0]],
                [(-1.0, 1.0, 11)],
            )


class DistributionTests(unittest.TestCase):
    """Chance constraints and covariance steering."""

    A = ((1.0, 0.2), (0.0, 1.0))
    B = ((0.02,), (0.2,))
    D = ((0.0,), (0.1,))
    Q = ((1.0, 0.0), (0.0, 0.1))
    R = ((0.1,),)
    LAST = ((2.0, 0.0), (0.0, 1.0))
    START = ((0.01, 0.0), (0.0, 0.02))

    def system(self, stages: int = 8) -> LinearStochasticSystem:
        """Return a double integrator with noise."""
        return LinearStochasticSystem(
            [self.A] * stages,
            [self.B] * stages,
            [self.D] * stages,
            [1.0, 0.0],
            self.START,
        )

    def limits(self, stages: int = 8) -> list[ChanceConstraint]:
        """Return a speed limit and limits of the control."""
        found = [ChanceConstraint(k, [0.0, -1.0], 0.45) for k in range(1, stages + 1)]
        for sign in (1.0, -1.0):
            found += [
                ChanceConstraint(k, [sign], 1.5, "control") for k in range(stages)
            ]
        return found

    def test_without_constraints_it_is_the_regulator(self) -> None:
        """The cost equals that of the Riccati recursion."""
        plan = steer_distribution(
            self.system(), self.Q, self.R, terminal_cost=self.LAST
        )
        value = [list(row) for row in self.LAST]
        cost = 0.0
        noise = product(self.D, turned(self.D))
        for _ in range(8):
            cost += math.fsum(product(value, noise)[i][i] for i in range(2))
            half = product(turned(self.B), value)
            size = self.R[0][0] + product(half, self.B)[0][0]
            gain = [[v / size for v in product(half, self.A)[0]]]
            closed = total((1.0, self.A), (-1.0, product(self.B, gain)))
            value = total(
                (1.0, self.Q), (1.0, product(product(turned(self.A), value), closed))
            )
        cost += value[0][0] + math.fsum(
            product(value, self.START)[i][i] for i in range(2)
        )
        self.assertAlmostEqual(plan.cost, cost, delta=1e-7)
        for a, b in zip(plan.feedback[0][0], gain[0], strict=True):
            self.assertAlmostEqual(a, -b, delta=1e-12)

    def test_risks_hold_in_a_simulation(self) -> None:
        """The joint frequency of violations and the cost agree with the plan."""
        system, limits = self.system(), self.limits()
        plan = steer_distribution(
            system,
            self.Q,
            self.R,
            terminal_cost=self.LAST,
            constraints=limits,
            risk=0.1,
        )
        self.assertLessEqual(plan.joint_risk, 0.1 + 1e-6)
        rng = random.Random(2)
        runs, bad, cost = 3000, 0, 0.0
        for _ in range(runs):
            first = [1 + 0.1 * rng.gauss(0, 1), math.sqrt(0.02) * rng.gauss(0, 1)]
            states, controls = plan.simulate(
                system, first, [[rng.gauss(0, 1)] for _ in range(8)]
            )
            bad += any(
                math.fsum(
                    a * b
                    for a, b in zip(
                        c.normal,
                        states[c.stage] if c.on == "state" else controls[c.stage],
                        strict=True,
                    )
                )
                > c.limit
                for c in limits
            )
            cost += math.fsum(x[0] ** 2 + 0.1 * x[1] ** 2 for x in states[:-1])
            cost += math.fsum(0.1 * u[0] ** 2 for u in controls)
            cost += 2 * states[-1][0] ** 2 + states[-1][1] ** 2
        self.assertLess(bad / runs, 0.1 + 3 * math.sqrt(0.09 / runs))
        self.assertGreater(bad / runs, 0.04)
        self.assertAlmostEqual(cost / runs, plan.cost, delta=0.06 * plan.cost)

    def test_a_control_without_spread_at_its_limit(self) -> None:
        """Far from the target the best control is the limit itself, every time.

        The spread is zero then, and the errors of the solver, not the plan, decided
        whether the limit was violated.
        """
        for k in range(12):
            limit, mean = 0.1 + 0.05 * k, -2.0 - 0.5 * (k % 3)
            system = LinearStochasticSystem(
                [[[1.0]]], [[[1.0]]], [[[0.1]]], [mean], [[0.01]]
            )
            plan = steer_distribution(
                system,
                [[0.0]],
                [[0.01]],
                terminal_cost=[[1.0]],
                constraints=[ChanceConstraint(0, [1.0], limit, "control")],
                risk=0.05,
            )
            with self.subTest(limit=limit):
                exact = (mean + limit) ** 2 + 0.02 + 0.01 * limit**2
                self.assertAlmostEqual(plan.cost, exact, delta=1e-5)
                self.assertLessEqual(plan.joint_risk, 0.05 * (1 + 1e-5))

    def test_distributing_the_risk_lowers_the_cost(self) -> None:
        """Equal parts waste risk on constraints that are never active."""
        given = {
            "terminal_cost": self.LAST,
            "constraints": self.limits(),
            "risk": 0.1,
        }
        equal = steer_distribution(
            self.system(), self.Q, self.R, allocations=0, **given
        )
        better = steer_distribution(self.system(), self.Q, self.R, **given)
        self.assertLess(better.cost, 0.97 * equal.cost)
        self.assertLess(equal.joint_risk, 0.06)
        longer = steer_distribution(self.system(), self.Q, self.R, memory=3, **given)
        self.assertLess(longer.cost, better.cost + 1e-6)

    def test_a_bound_for_every_law_costs_more(self) -> None:
        """One constraint with the factor of Cantelli in place of the quantile."""
        limit = [ChanceConstraint(3, [0.0, -1.0], 0.55)]
        normal = steer_distribution(
            self.system(), self.Q, self.R, constraints=limit, risk=0.2
        )
        robust = steer_distribution(
            self.system(), self.Q, self.R, constraints=limit, risk=0.2, law="any"
        )
        self.assertGreater(robust.cost, normal.cost)
        spread = math.sqrt(robust.covariances[3][1][1])
        self.assertAlmostEqual(robust.means[3][1] + 0.55, 2.0 * spread, delta=1e-5)

    def test_the_last_distribution_is_steered(self) -> None:
        """Mean and standard deviations of the last state are as demanded."""
        plan = steer_distribution(
            self.system(),
            self.Q,
            self.R,
            terminal_mean=[0.0, 0.0],
            terminal_spread=[([1.0, 0.0], 0.05), ([0.0, 1.0], 0.13)],
        )
        self.assertLess(max(map(abs, plan.means[-1])), 1e-7)
        self.assertLess(math.sqrt(plan.covariances[-1][0][0]), 0.05 + 1e-6)
        self.assertLess(math.sqrt(plan.covariances[-1][1][1]), 0.13 + 1e-6)
        with self.assertRaisesRegex(ValueError, "no policy"):
            # The last kick of the noise alone has a deviation of 0.1.
            steer_distribution(
                self.system(), self.Q, self.R, terminal_spread=[([0.0, 1.0], 0.05)]
            )


if __name__ == "__main__":
    unittest.main()
