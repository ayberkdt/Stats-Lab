"""Tests for returning to a point with velocity measurements alone.

References:
    [EQ-AERO-VTARGET-001], [EQ-AERO-VTARGET-002], [EQ-AERO-HOVER-001].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable

from tests.test_aerospace_velocity_hold import (
    SPIN,
    attraction,
    determinant,
    gradient,
    libration_points,
)
from uncertis.engineering.aerospace import (
    velocity_hold_limit,
    velocity_only_correction,
    velocity_only_hold_error,
)

Vector = list[float]
Force = Callable[[Vector], Vector]


def step(y: Vector, h: float, count: int, force: Force) -> Vector:
    """Return the state after ``count`` steps of the classical fourth-order rule."""

    def rate(s: Vector) -> Vector:
        """Return the derivative of position and velocity."""
        return [*s[3:], *force(s)]

    for _ in range(count):
        k1 = rate(y)
        k2 = rate([a + 0.5 * h * b for a, b in zip(y, k1, strict=True)])
        k3 = rate([a + 0.5 * h * b for a, b in zip(y, k2, strict=True)])
        k4 = rate([a + h * b for a, b in zip(y, k3, strict=True)])
        y = [
            y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
            for i in range(6)
        ]
    return y


def linear(g: list[Vector], w: Vector) -> Force:
    """Return the acceleration of a small deviation in the rotating frame."""
    spin2 = sum(c * c for c in w)
    h = [[g[i][j] + spin2 * (i == j) - w[i] * w[j] for j in range(3)] for i in range(3)]

    def force(s: Vector) -> Vector:
        """Return ``H x - 2 w x v``."""
        turn = [
            w[1] * s[5] - w[2] * s[4],
            w[2] * s[3] - w[0] * s[5],
            w[0] * s[4] - w[1] * s[3],
        ]
        return [sum(h[i][j] * s[j] for j in range(3)) - 2.0 * turn[i] for i in range(3)]

    return force


def three_body(point: Vector) -> Force:
    """Return the acceleration relative to ``point`` in the three-body problem."""

    def force(s: Vector) -> Vector:
        """Return gravity, centrifugal and Coriolis acceleration."""
        r = [point[i] + s[i] for i in range(3)]
        g = attraction(r)
        return [g[0] + r[0] + 2.0 * s[4], g[1] + r[1] - 2.0 * s[3], g[2]]

    return force


def transition(force: Force, time: float) -> list[Vector]:
    """Return the transition matrix of a linear motion."""
    count = max(40, round(time / 0.01))
    columns = [
        step([float(i == j) for i in range(6)], time / count, count, force)
        for j in range(6)
    ]
    return [list(row) for row in zip(*columns, strict=True)]


def apply(matrix: tuple[tuple[float, ...], ...], vector: Vector) -> Vector:
    """Return a matrix times a vector."""
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


class CorrectionTests(unittest.TestCase):
    """The two-coast rule against independent integrations."""

    def test_random_fields_with_and_without_a_constant_gain(self) -> None:
        """One cycle removes any deviation where a constant gain cannot."""
        rng = random.Random(8)
        impossible = 0
        for _ in range(40):
            raw = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(3)]
            g = [[raw[i][j] + raw[j][i] for j in range(3)] for i in range(3)]
            w = [rng.gauss(0.0, 1.0) for _ in range(3)]
            if abs(determinant(g, w)) < 0.5:
                continue
            impossible += velocity_hold_limit(g, w) == 0.0
            force = linear(g, w)
            first, second = transition(force, 0.2), transition(force, 0.3)
            rule = velocity_only_correction(first, second)
            y = [rng.gauss(0.0, 1.0) for _ in range(3)] + [0.0] * 3
            y = step(y, 0.005, 40, force)
            y[3:] = apply(rule.throw, y[3:])
            y = step(y, 0.3 / 40, 40, force)
            self.assertLess(math.hypot(*y[:3]), 1e-6)
        self.assertGreater(impossible, 8)

    def test_effect_of_measurement_errors(self) -> None:
        """The error matrices equal the errors of a simulated cycle."""
        force = linear(gradient(libration_points()[1]), SPIN)
        first, second = transition(force, 0.3), transition(force, 0.4)
        rule = velocity_only_correction(first, second)
        stop, throw = [0.01, -0.02, 0.03], [-0.02, 0.01, 0.015]
        y = step([0.0, 0.0, 0.0, *(-e for e in stop)], 0.01, 30, force)
        seen = [y[3 + i] + throw[i] for i in range(3)]
        wanted = apply(rule.throw, seen)
        y[3:] = [y[3 + i] + wanted[i] - seen[i] for i in range(3)]
        y = step(y, 0.01, 40, force)
        want = [
            a + b
            for a, b in zip(
                apply(rule.stop_error, stop),
                apply(rule.throw_error, throw),
                strict=True,
            )
        ]
        for have, value in zip(y[:3], want, strict=True):
            self.assertAlmostEqual(have, value, places=7)

    def test_collinear_point_in_the_three_body_problem(self) -> None:
        """Velocity alone returns a spacecraft to L1 from 1000 km."""
        point = libration_points()[1]
        self.assertEqual(velocity_hold_limit(gradient(point), SPIN), 0.0)
        coast = transition(linear(gradient(point), SPIN), 0.3)
        rule = velocity_only_correction(coast, coast)
        y = [0.0016, -0.0013, 0.0016, 0.0, 0.0, 0.0]
        sizes = [math.hypot(*y[:3])]
        for _ in range(3):
            y = step(y, 0.005, 60, three_body(point))
            y[3:] = apply(rule.throw, y[3:])
            y = step(y, 0.005, 60, three_body(point))
            y[3:] = [0.0] * 3
            sizes.append(math.hypot(*y[:3]))
        self.assertLess(sizes[1], 0.03 * sizes[0])
        self.assertLess(sizes[2], 1e-4 * sizes[0])
        self.assertLess(sizes[3], 1e-8 * sizes[0])

    def test_unseen_deviation_is_refused(self) -> None:
        """A singular force Jacobian leaves a deviation that never shows."""
        free = [
            [float(i == j) + 0.5 * (j == i + 3) for j in range(6)] for i in range(6)
        ]
        with self.assertRaisesRegex(ValueError, "velocity block"):
            velocity_only_correction(free, free)
        coast = transition(linear(gradient(libration_points()[1]), SPIN), 0.3)
        still = [[float(i == j) for j in range(6)] for i in range(6)]
        with self.assertRaisesRegex(ValueError, "position block"):
            velocity_only_correction(coast, still)

    def test_invalid_matrices_are_refused(self) -> None:
        """Misshapen or infinite matrices raise an error."""
        coast = transition(linear(gradient(libration_points()[1]), SPIN), 0.3)
        wrong = [list(row) for row in coast]
        wrong[2][3] = math.inf
        for bad in (coast[:5], [row[:5] for row in coast], wrong):
            with self.assertRaises(ValueError):
                velocity_only_correction(bad, coast)
            with self.assertRaises(ValueError):
                velocity_only_correction(coast, bad)


class HoldErrorTests(unittest.TestCase):
    """The error along one unstable axis."""

    def test_agrees_with_the_matrix_rule(self) -> None:
        """The scalar law equals the error matrices of three equal axes."""
        for k, t in ((0.7, 0.4), (2.0, 0.5), (1.3, 1.9)):
            c, s = math.cosh(k * t), math.sinh(k * t)
            block = [[c, s / k], [k * s, c]]
            coast = [
                [block[i // 3][j // 3] * (i % 3 == j % 3) for j in range(6)]
                for i in range(6)
            ]
            rule = velocity_only_correction(coast, coast)
            want = math.hypot(rule.throw_error[0][0], rule.stop_error[0][0])
            have = velocity_only_hold_error(k, 0.1, coast_time=t)
            self.assertAlmostEqual(
                have.position_deviation / (0.1 * want), 1.0, places=9
            )

    def test_simulated_hold(self) -> None:
        """Repeated cycles with random errors give the least deviation."""
        k, rng = 1.7, random.Random(2)
        best = velocity_only_hold_error(k, 0.01)
        c, s = math.cosh(k * best.coast_time), math.sinh(k * best.coast_time)
        x = v = total = 0.0
        for _ in range(60000):
            x, v = c * x + s / k * v, k * s * x + c * v
            v -= (1.0 + c * c / s / s) * (v + rng.gauss(0.0, 0.01))
            x, v = c * x + s / k * v, k * s * x + c * v
            v = -rng.gauss(0.0, 0.01)
            total += x * x
        have = math.sqrt(total / 60000)
        self.assertAlmostEqual(have / best.position_deviation, 1.0, delta=0.015)

    def test_no_coast_time_beats_the_best_one(self) -> None:
        """The default is the least value over a grid of coast times."""
        best = velocity_only_hold_error(3.0, 2.0)
        self.assertAlmostEqual(
            best.position_deviation, 2.0 * (5.0 + 32.0**0.5) ** 0.5 / 3.0
        )
        values = [
            velocity_only_hold_error(
                3.0, 2.0, coast_time=best.coast_time * 1.01**i
            ).position_deviation
            for i in range(-300, 301)
        ]
        self.assertEqual(min(range(601), key=values.__getitem__), 300)
        self.assertAlmostEqual(values[300], best.position_deviation, places=12)

    def test_invalid_input_is_refused(self) -> None:
        """Values outside the domain raise an error."""
        for args in ((0.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                velocity_only_hold_error(*args)
        for time in (0.0, -1.0, math.inf, 1e4):
            with self.assertRaises(ValueError):
                velocity_only_hold_error(1.0, 1.0, coast_time=time)


if __name__ == "__main__":
    unittest.main()
