"""Tests for the position gain needed to hover near a rotating body.

References:
    [EQ-AERO-HOVER-001], [EQ-AERO-HOVER-002].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    hover_feedback,
    hover_gain_budget,
    rotating_equilibrium_modes,
)

IDENTITY = tuple(tuple(float(i == j) for j in range(3)) for i in range(3))


def random_vacuum_field(rng: random.Random) -> tuple[list[list[float]], list[float]]:
    """Return the Jacobian of five random point masses and a random spin."""
    g = [[0.0] * 3 for _ in range(3)]
    for _ in range(5):
        r = [rng.gauss(0.0, 1.0) + 0.3 for _ in range(3)]
        mass, r2 = rng.uniform(0.05, 0.4), sum(c * c for c in r)
        for i in range(3):
            for j in range(3):
                g[i][j] += mass * (3.0 * r[i] * r[j] / r2 - (i == j)) / r2**1.5
    return g, [rng.gauss(0.0, 1.0) for _ in range(3)]


def closed_loop(
    g: list[list[float]],
    w: list[float],
    position: list[list[float]],
    velocity: list[list[float]],
) -> list[list[float]]:
    """Return the first-order matrix of the controlled motion."""
    spin2 = sum(c * c for c in w)
    cross = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
    top = [[0.0] * 3 + list(IDENTITY[i]) for i in range(3)]
    return top + [
        [g[i][j] + spin2 * (i == j) - w[i] * w[j] - position[i][j] for j in range(3)]
        + [-velocity[i][j] - 2.0 * cross[i][j] for j in range(3)]
        for i in range(3)
    ]


def slowest(matrix: list[list[float]]) -> float:
    """Return the largest real part of the eigenvalues.

    The characteristic polynomial comes from the Faddeev-LeVerrier recursion
    and its roots from the Durand-Kerner iteration.
    """
    n = len(matrix)
    scale = max(sum(abs(c) for c in row) for row in matrix)
    a = [[c / scale for c in row] for row in matrix]
    m = [[float(i == j) for j in range(n)] for i in range(n)]
    coefficients = [1.0]
    for k in range(1, n + 1):
        am = [
            [sum(a[i][p] * m[p][j] for p in range(n)) for j in range(n)]
            for i in range(n)
        ]
        c = -sum(am[i][i] for i in range(n)) / k
        coefficients.append(c)
        m = [[am[i][j] + c * (i == j) for j in range(n)] for i in range(n)]
    roots = [(0.4 + 0.9j) ** k for k in range(n)]
    for _ in range(500):
        change = 0.0
        for i in range(n):
            value, other = 0j, 1 + 0j
            for c in coefficients:
                value = value * roots[i] + c
            for j in range(n):
                if j != i:
                    other *= roots[i] - roots[j]
            roots[i] -= value / other
            change = max(change, abs(value / other))
        if change < 1e-14:
            break
    return scale * max(z.real for z in roots)


class FeedbackTests(unittest.TestCase):
    """The gains against the closed-loop matrix."""

    def test_closed_loop_is_critically_damped(self) -> None:
        """Every error obeys ``x'' + 2 s x' + s^2 x = 0``, for any field."""
        rng = random.Random(1)
        for _ in range(50):
            g, w = random_vacuum_field(rng)
            s = rng.uniform(0.1, 3.0)
            gains = hover_feedback(g, w, s)
            matrix = closed_loop(
                g,
                w,
                [list(row) for row in gains.position],
                [list(row) for row in gains.velocity],
            )
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(matrix[3 + i][j], -s * s * (i == j), 10)
                    self.assertAlmostEqual(matrix[3 + i][3 + j], -2 * s * (i == j), 10)

    def test_trace_equals_the_budget_for_every_field(self) -> None:
        """The trace does not depend on the masses or their places."""
        rng = random.Random(2)
        for _ in range(100):
            g, w = random_vacuum_field(rng)
            s = rng.uniform(0.1, 3.0)
            trace = sum(hover_feedback(g, w, s).position[i][i] for i in range(3))
            spin = math.sqrt(sum(c * c for c in w))
            scale = max(1.0, *(abs(g[i][i]) for i in range(3)), spin * spin)
            self.assertLess(abs(trace - hover_gain_budget(spin, s)), 1e-11 * scale)

    def test_invalid_input_is_refused(self) -> None:
        """Shapes, symmetry and a zero decay rate are checked."""
        g = [[0.0] * 3 for _ in range(3)]
        for field, spin, rate in (
            (g[:2], [0.0, 0.0, 1.0], 1.0),
            (g, [0.0, 1.0], 1.0),
            (g, [0.0, 0.0, 1.0], 0.0),
            ([[0.0, 1.0, 0.0], [0.0] * 3, [0.0] * 3], [0.0, 0.0, 1.0], 1.0),
        ):
            with self.assertRaises(ValueError):
                hover_feedback(field, spin, rate)


class BudgetTests(unittest.TestCase):
    """The lower bound of the gain trace."""

    def test_no_random_dissipative_feedback_beats_the_budget(self) -> None:
        """Stable closed loops at their own decay rate never go below it."""
        rng = random.Random(3)
        checked = 0
        while checked < 300:
            g, w = random_vacuum_field(rng)
            spin2 = sum(c * c for c in w)
            low = [[rng.gauss(0.0, 1.5) for _ in range(3)] for _ in range(3)]
            velocity = [
                [sum(low[i][k] * low[j][k] for k in range(3)) for j in range(3)]
                for i in range(3)
            ]
            position = [[0.0] * 3 for _ in range(3)]
            for i in range(3):
                for j in range(i + 1):
                    value = rng.gauss(0.0, 1.0) + (i == j) * rng.uniform(0, 8)
                    position[i][j] = position[j][i] = value
            rate = -slowest(closed_loop(g, w, position, velocity))
            if rate <= 0.0:
                continue
            checked += 1
            trace = sum(position[i][i] for i in range(3))
            budget = hover_gain_budget(math.sqrt(spin2), rate)
            self.assertGreater(trace, budget - 1e-9 * (1.0 + abs(trace)))

    def test_damping_alone_never_holds_a_vacuum_point(self) -> None:
        """A stable triangular point drifts away once damping is added."""
        m = 0.01215
        off = 0.75 * math.sqrt(3.0) * (1.0 - 2.0 * m)
        g = [[-0.25, off, 0.0], [off, 1.25, 0.0], [0.0, 0.0, -1.0]]
        w = [0.0, 0.0, 1.0]
        self.assertTrue(rotating_equilibrium_modes(g, w).stable)
        zero = [[0.0] * 3 for _ in range(3)]
        for damping in (1e-3, 0.1, 10.0):
            velocity = [[damping * c for c in row] for row in IDENTITY]
            self.assertGreater(slowest(closed_loop(g, w, zero, velocity)), 1e-5)

    def test_energy_adding_velocity_gain_escapes_the_budget(self) -> None:
        """The condition on the velocity gain cannot be dropped.

        At the Earth-Moon triangular point a symmetric velocity gain with one
        negative eigenvalue holds the point without a position gain.
        """
        m = 0.01215
        off = 0.75 * math.sqrt(3.0) * (1.0 - 2.0 * m)
        g = [[-0.25, off, 0.0], [off, 1.25, 0.0], [0.0, 0.0, -1.0]]
        zero = [[0.0] * 3 for _ in range(3)]
        velocity = [[-0.0042, 0.4106, 0.0], [0.4106, 1.0152, 0.0], [0.0, 0.0, 0.5]]
        self.assertLess(-0.0042 * 1.0152 - 0.4106**2, 0.0)
        rate = -slowest(closed_loop(g, [0.0, 0.0, 1.0], zero, velocity))
        self.assertGreater(rate, 0.2)
        self.assertGreater(hover_gain_budget(1.0, rate), 2.0)

    def test_values_and_limits(self) -> None:
        """The three terms, and the ranges of the arguments."""
        self.assertAlmostEqual(hover_gain_budget(2.0, 3.0), 35.0)
        inside = hover_gain_budget(1.0, 0.0, 1.0, gravitational_constant=1.0)
        self.assertAlmostEqual(inside, 2.0 - 4.0 * math.pi)
        for arguments in ((-1.0, 0.0), (1.0, -1.0), (1.0, 0.0, -1.0)):
            with self.assertRaises(ValueError):
                hover_gain_budget(*arguments)
        with self.assertRaises(ValueError):
            hover_gain_budget(1e200, 1.0)
        huge = [[1e200 * (i == j) for j in range(3)] for i in range(3)]
        with self.assertRaises(ValueError):
            hover_feedback(huge, [1e200, 0.0, 0.0], 1.0)


if __name__ == "__main__":
    unittest.main()
