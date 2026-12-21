"""Tests for holding a point near a rotating body with velocity feedback.

References:
    [EQ-AERO-VHOLD-001], [EQ-AERO-VHOLD-002], [EQ-AERO-HOVER-001].

"""

from __future__ import annotations

import math
import random
import unittest

from tests.test_aerospace_hover_gain import closed_loop, random_vacuum_field, slowest
from uncertis.engineering.aerospace import (
    hover_feedback,
    one_axis_position_gain,
    velocity_hold_feedback,
    velocity_hold_limit,
)

EARTH_MOON = 0.01215
SPIN = [0.0, 0.0, 1.0]
ZERO = [[0.0] * 3 for _ in range(3)]


def attraction(r: list[float]) -> list[float]:
    """Return the gravity of the Earth and the Moon in rotating units."""
    a = [r[0] + EARTH_MOON, r[1], r[2]]
    b = [r[0] - 1.0 + EARTH_MOON, r[1], r[2]]
    p = (1.0 - EARTH_MOON) / math.hypot(*a) ** 3
    q = EARTH_MOON / math.hypot(*b) ** 3
    return [-p * a[i] - q * b[i] for i in range(3)]


def gradient(r: list[float]) -> list[list[float]]:
    """Return the Jacobian of :func:`attraction` in closed form."""
    g = [[0.0] * 3 for _ in range(3)]
    for mass, x in ((1.0 - EARTH_MOON, -EARTH_MOON), (EARTH_MOON, 1.0 - EARTH_MOON)):
        d = [r[0] - x, r[1], r[2]]
        size = math.hypot(*d)
        for i in range(3):
            for j in range(3):
                g[i][j] += (
                    mass * (3.0 * d[i] * d[j] / size**2 - float(i == j)) / size**3
                )
    return g


def libration_points() -> tuple[list[float], list[float]]:
    """Return the triangular point L4 and the point L1 by bisection."""
    low, high = 0.7, 0.95
    for _ in range(100):
        middle = 0.5 * (low + high)
        if middle + attraction([middle, 0.0, 0.0])[0] < 0.0:
            low = middle
        else:
            high = middle
    return [0.5 - EARTH_MOON, 0.5 * math.sqrt(3.0), 0.0], [low, 0.0, 0.0]


def determinant(g: list[list[float]], w: list[float]) -> float:
    """Return the determinant of the effective Jacobian."""
    spin2 = sum(c * c for c in w)
    a, b, c = (
        [g[i][j] + spin2 * (i == j) - w[i] * w[j] for j in range(3)] for i in range(3)
    )
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def fly(
    point: list[float],
    start: list[float],
    position: list[list[float]],
    velocity: list[list[float]],
    duration: float,
) -> list[float]:
    """Return the distances from ``point`` in the full three-body problem."""

    def rate(y: list[float]) -> list[float]:
        """Return the derivative with feedback on position and velocity."""
        r = [point[i] + y[i] for i in range(3)]
        g = attraction(r)
        force = [g[0] + r[0] + 2.0 * y[4], g[1] + r[1] - 2.0 * y[3], g[2]]
        return y[3:] + [
            force[i]
            - sum(position[i][j] * y[j] + velocity[i][j] * y[3 + j] for j in range(3))
            for i in range(3)
        ]

    y, h = [*start, 0.0, 0.0, 0.0], 0.005
    sizes = [math.hypot(*start)]
    for _ in range(round(duration / h)):
        k1 = rate(y)
        k2 = rate([a + 0.5 * h * b for a, b in zip(y, k1, strict=True)])
        k3 = rate([a + 0.5 * h * b for a, b in zip(y, k2, strict=True)])
        k4 = rate([a + h * b for a, b in zip(y, k3, strict=True)])
        y = [
            y[i] + h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
            for i in range(6)
        ]
        sizes.append(math.hypot(*y[:3]))
    return sizes


class LimitTests(unittest.TestCase):
    """The fastest rate against independent closed loops."""

    def test_no_random_velocity_gain_beats_the_limit(self) -> None:
        """Neither gains near the best ones nor gains where none can work."""
        rng = random.Random(4)
        impossible, closest = 0, 0.0
        for _ in range(700):
            g, w = random_vacuum_field(rng)
            limit = velocity_hold_limit(g, w)
            if limit > 0.0:
                base = velocity_hold_feedback(g, w, 0.9 * limit).velocity
                spread = 10.0 ** rng.uniform(-6.0, 0.0)
            else:
                base, spread = hover_feedback(g, w, 1.0).velocity, 2.0
                impossible += 1
            gain = [[c + spread * rng.gauss(0.0, 1.0) for c in row] for row in base]
            rate = -slowest(closed_loop(g, w, ZERO, gain))
            self.assertLessEqual(rate, limit * (1.0 + 1e-6))
            if limit > 0.0:
                closest = max(closest, rate / limit)
        self.assertGreater(closest, 0.85)
        self.assertGreater(impossible, 100)

    def test_rotating_sphere(self) -> None:
        """The sign and size of the determinant for a sphere, in closed form."""
        rng = random.Random(5)
        for _ in range(200):
            angle, k = rng.uniform(0.0, math.pi), rng.uniform(0.05, 2.0)
            s, c = math.sin(angle), math.cos(angle)
            u = (s, 0.0, c)
            g = [
                [k * (3.0 * u[i] * u[j] - float(i == j)) for j in range(3)]
                for i in range(3)
            ]
            product = -(1.0 - k) * k * (2.0 - 2.0 * k - 3.0 * s * s)
            expected = max(product, 0.0) ** (1.0 / 6.0)
            self.assertAlmostEqual(velocity_hold_limit(g, SPIN), expected, places=6)
            self.assertEqual(expected > 0.0, 1.0 - 1.5 * s * s < k < 1.0)

    def test_libration_points(self) -> None:
        """Triangular points can be held without a position gain, L1 cannot."""
        triangular, collinear = libration_points()
        self.assertAlmostEqual(
            velocity_hold_limit(gradient(triangular), SPIN),
            (6.75 * EARTH_MOON * (1.0 - EARTH_MOON)) ** (1.0 / 6.0),
            places=10,
        )
        self.assertEqual(velocity_hold_limit(gradient(collinear), SPIN), 0.0)


class FeedbackTests(unittest.TestCase):
    """The velocity gain against the closed loop."""

    def test_slowest_mode_has_the_requested_rate(self) -> None:
        """Random fields, with a position gain where one is needed."""
        rng = random.Random(6)
        helped = 0
        for _ in range(60):
            g, w = random_vacuum_field(rng)
            position = None
            if velocity_hold_limit(g, w) == 0.0:
                position = one_axis_position_gain(g, w, 1.0)
                helped += 1
            limit = velocity_hold_limit(g, w, position)
            rate = rng.uniform(0.2, 0.7) * limit
            gains = velocity_hold_feedback(g, w, rate, position)
            matrix = closed_loop(g, w, gains.position, gains.velocity)
            self.assertAlmostEqual(-slowest(matrix) / rate, 1.0, places=5)
        self.assertGreater(helped, 5)

    def test_tiny_and_nearly_equal_eigenvalues(self) -> None:
        """Rates hold for unequal scales; unresolved cases are refused."""
        for values in (
            (-1.0, -1e-5, 3.0),
            (-1e-6, -1.0, 3.0),
            (-1.0, -3.0, 1e-7),
            (1.0, 1.0 + 1e-3, 1.0 - 1e-4),
            (2e-10, 1e-13, 5e-9),
        ):
            g = [[-values[i] * (i == j) for j in range(3)] for i in range(3)]
            w = [0.0, 0.0, 0.0]
            limit = velocity_hold_limit(g, w)
            gains = velocity_hold_feedback(g, w, 0.4 * limit)
            time = [[c / limit**2 for c in row] for row in g]
            gain = [[c / limit for c in row] for row in gains.velocity]
            rate = -slowest(closed_loop(time, w, ZERO, gain))
            self.assertAlmostEqual(rate / 0.4, 1.0, delta=0.05)
        for middle in (1e-11, 1e-14):
            g = [[1.0, 0.0, 0.0], [0.0, middle, 0.0], [0.0, 0.0, -3.0]]
            limit = velocity_hold_limit(g, [0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                velocity_hold_feedback(g, [0.0, 0.0, 0.0], 0.5 * limit)
        with self.assertRaises(ValueError):
            velocity_hold_limit(ZERO, [1e200, 0.0, 0.0])

    def test_equal_stiffness_on_all_axes(self) -> None:
        """A multiple of the identity as stiffness is handled as well."""
        g, w = random_vacuum_field(random.Random(7))
        position = hover_feedback(g, w, 0.8).position
        self.assertAlmostEqual(velocity_hold_limit(g, w, position), 0.8, places=10)
        gains = velocity_hold_feedback(g, w, 0.5, position)
        rate = -slowest(closed_loop(g, w, gains.position, gains.velocity))
        self.assertAlmostEqual(rate, 0.5, places=6)

    def test_triangular_point_in_the_three_body_problem(self) -> None:
        """Velocity feedback alone brings back a spacecraft 3844 km away."""
        point = libration_points()[0]
        limit = velocity_hold_limit(gradient(point), SPIN)
        gains = velocity_hold_feedback(gradient(point), SPIN, 0.4 * limit)
        self.assertEqual(gains.position, ((0.0,) * 3,) * 3)
        start = [0.006, -0.005, math.sqrt(1e-4 - 6.1e-5)]
        sizes = fly(point, start, ZERO, gains.velocity, 40.0)
        self.assertAlmostEqual(sizes[0], 0.01, places=12)
        self.assertLess(max(sizes), 0.013)
        self.assertLess(sizes[-1], 1e-4)

    def test_invalid_input_is_refused(self) -> None:
        """Shapes, asymmetry, rates that are not positive or beyond the limit."""
        good = [[0.5, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, -0.3]]
        skew = [[0.5, 0.1, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, -0.3]]
        limit = velocity_hold_limit(good, SPIN)
        self.assertGreater(limit, 0.0)
        for call in (
            lambda: velocity_hold_limit(good[:2], SPIN),
            lambda: velocity_hold_limit(good, [0.0, 1.0]),
            lambda: velocity_hold_limit(skew, SPIN),
            lambda: velocity_hold_limit(good, SPIN, skew),
            lambda: velocity_hold_limit([[math.inf] * 3] * 3, SPIN),
            lambda: velocity_hold_feedback(good, SPIN, 0.0),
            lambda: velocity_hold_feedback(good, SPIN, 1.01 * limit),
            lambda: one_axis_position_gain(good, SPIN, 2.0 * limit),
            lambda: one_axis_position_gain(good, SPIN, -1.0),
            lambda: one_axis_position_gain(ZERO, SPIN, 1.0),
            lambda: one_axis_position_gain(gradient([0.8, 0.0, 0.0]), SPIN, 1e-3),
        ):
            with self.assertRaises(ValueError):
                call()


class PositionGainTests(unittest.TestCase):
    """The smallest helpful position gain."""

    def test_smaller_gains_leave_a_growing_mode(self) -> None:
        """Gains with a norm below the bound never make the determinant positive."""
        rng = random.Random(8)
        checked = 0
        while checked < 60:
            g, w = random_vacuum_field(rng)
            if velocity_hold_limit(g, w) > 0.0:
                continue
            checked += 1
            size = abs(determinant(g, w)) ** (1.0 / 6.0)
            gain = one_axis_position_gain(g, w, 0.2 * size)
            value = abs(sum(gain[i][i] for i in range(3)))
            bound = value / (1.0 + 0.2**6)
            for _ in range(20):
                raw = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(3)]
                k = [[raw[i][j] + raw[j][i] for j in range(3)] for i in range(3)]
                size = 1.0001 * math.sqrt(sum(c * c for row in k for c in row))
                k = [[bound * c / size for c in row] for row in k]
                self.assertEqual(velocity_hold_limit(g, w, k), 0.0)
            self.assertGreater(velocity_hold_limit(g, w, gain), 0.0)

    def test_rate_and_rank(self) -> None:
        """The gain gives the requested limit and acts along one axis."""
        rng = random.Random(9)
        for _ in range(100):
            g, w = random_vacuum_field(rng)
            if velocity_hold_limit(g, w) > 0.0:
                continue
            k = one_axis_position_gain(g, w, 0.7)
            self.assertAlmostEqual(velocity_hold_limit(g, w, k), 0.7, places=6)
            trace = sum(k[i][i] for i in range(3))
            square = sum(c * c for row in k for c in row)
            self.assertAlmostEqual(trace * trace / square, 1.0, places=9)

    def test_collinear_point_in_the_three_body_problem(self) -> None:
        """Pushing away along the track holds L1 with less than half the gain."""
        point = libration_points()[1]
        g = gradient(point)
        position = one_axis_position_gain(g, SPIN, 2.0)
        self.assertLess(position[1][1], 0.0)
        self.assertLess(-position[1][1], 0.5 * (g[0][0] + 1.0))
        gains = velocity_hold_feedback(g, SPIN, 0.8, position)
        start = [0.006, -0.005, math.sqrt(1e-4 - 6.1e-5)]
        sizes = fly(point, start, gains.position, gains.velocity, 15.0)
        self.assertLess(max(sizes), 0.013)
        self.assertLess(sizes[-1], 1e-4)

    def test_no_gain_where_none_is_needed(self) -> None:
        """At a triangular point the position gain is zero."""
        g = gradient(libration_points()[0])
        self.assertEqual(one_axis_position_gain(g, SPIN, 0.1), ((0.0,) * 3,) * 3)


if __name__ == "__main__":
    unittest.main()
