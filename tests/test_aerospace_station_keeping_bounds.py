"""Tests for the bounds of station-keeping fuel along an orbit.

References:
    [EQ-AERO-SKBOUND-001], [EQ-AERO-SKBOUND-002], [EQ-AERO-SKBOUND-003].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    accurate_correction_rate,
    least_correction_rate,
    orbit_correction_bounds,
    spiral_correction_rate,
)

EDGE = 0.9241388730045918
VALUE = 0.6076259533617682


def ripple(count: int) -> list[float]:
    """Return a response that swings by one half around one."""
    return [1 + 0.5 * math.cos(2 * math.pi * (i + 0.5) / count) for i in range(count)]


def scaled(period: float, response: list[float], steps: int = 4):
    """Return the bounds for unit growth and noise."""
    n = len(response)
    return orbit_correction_bounds(
        [period / n] * n, [1.0] * n, [1.0] * n, response, steps=steps
    )


def random_orbit(seed: int, n: int = 40) -> tuple[list[float], ...]:
    """Return an orbit on which everything changes."""
    rng = random.Random(seed)
    waves = [(rng.gauss(0, 1), rng.random()) for _ in range(6)]

    def wave(k: int, i: int) -> float:
        (a, b), (c, d) = waves[2 * k], waves[2 * k + 1]
        t = 2 * math.pi * i / n
        return 0.5 * (a * math.cos(t + 6 * b) + c * math.cos(2 * t + 6 * d) / 2)

    return (
        [0.05 + 0.02 * rng.random() for _ in range(n)],
        [0.8 + wave(0, i) for i in range(n)],
        [math.exp(wave(1, i)) for i in range(n)],
        [math.exp(wave(2, i)) for i in range(n)],
    )


class OrbitBoundsTests(unittest.TestCase):
    """The bounds against limits, symmetries and an independent solution."""

    def test_constant_coefficients_give_the_known_floor(self) -> None:
        """Both bounds meet at the least rate of ADR-0608."""
        law = least_correction_rate(0.3, 2.0, response=0.7)
        out = orbit_correction_bounds(
            [1.0, 2.5], [0.3] * 2, [2.0] * 2, [0.7] * 2, steps=1
        )
        self.assertAlmostEqual(out.floor, law.rate, places=12)
        self.assertAlmostEqual(out.ceiling, law.rate, places=12)
        self.assertAlmostEqual(out.band[0], law.band, places=12)
        self.assertEqual(out.wait, (False, False))

    def test_known_values_of_a_slow_ripple(self) -> None:
        """Mean price and fall of the price of ``1 + cos(t) / 2`` are known."""
        ceiling = EDGE / math.sqrt(0.75)
        simple = ceiling - VALUE * (2.0 - 2.0 / 3.0) / 6.0
        out = scaled(6.0, ripple(2000))
        self.assertAlmostEqual(out.ceiling, ceiling, delta=2e-4)
        self.assertGreater(out.floor, simple)
        self.assertAlmostEqual(out.floor, 0.93592, delta=5e-4)

    def test_bounds_hold_the_least_cost_of_an_obstacle_problem(self) -> None:
        """Values of the finite-difference solution in the benchmark lie between."""
        for period, least in (
            (0.5, 0.6887),
            (2.0, 0.8785),
            (6.0, 1.0452),
            (12.0, 1.0613),
        ):
            out = scaled(period, ripple(1000))
            self.assertLess(out.floor, least)
            self.assertLess(least, out.ceiling)

    def test_short_period_needs_the_largest_response_only(self) -> None:
        """Both bounds approach the value with the largest response."""
        for period in (0.1, 0.01):
            out = scaled(period, ripple(500))
            self.assertAlmostEqual(out.floor, EDGE / 1.5, delta=1e-5)
            self.assertLess(out.ceiling, EDGE / 1.5 * math.exp(period))

    def test_long_period_has_a_gap_that_falls_with_the_period(self) -> None:
        """The gap is at most ``V`` times the fall of the price per period."""
        for period in (10.0, 40.0, 160.0):
            out = scaled(period, ripple(2000))
            self.assertLess(
                out.ceiling - out.floor, 1.001 * VALUE * 4.0 / 3.0 / period + 3e-4
            )

    def test_rule_of_the_ceiling_by_simulation(self) -> None:
        """Reflection at the band with delayed corrections costs the ceiling."""
        n, period, steps = 40, 1.0, 5
        response = ripple(n)
        out = scaled(period, response, steps=40)
        dt = period / n / steps
        # Effect of the best correction within reach, and its cost per unit.
        reach, last = [0.0] * n, 0.0
        for i in range(2 * n - 1, -1, -1):
            last = max(response[i % n], last * math.exp(-period / n))
            reach[i % n] = last
        rng, x, used, time = random.Random(3), 0.0, 0.0, 0.0
        grow, noise = math.exp(dt), math.sqrt(math.expm1(2.0 * dt) / 2.0)
        # Discrete steps act like an edge that is farther out by 0.5826 steps.
        edges = [b - 0.5826 * math.sqrt(dt) for b in out.band]
        for _ in range(4000):
            for i in range(n):
                for _ in range(steps):
                    x = x * grow + noise * rng.gauss(0.0, 1.0)
                    if abs(x) > edges[i]:
                        used += (abs(x) - edges[i]) / reach[i]
                        x = math.copysign(edges[i], x)
            time += period
        self.assertAlmostEqual(used / time / out.ceiling, 1.0, delta=0.05)

    def test_random_orbits(self) -> None:
        """Order, universal ratio, finer cells, scale and start of the orbit."""
        for seed in range(12):
            d, rate, s, c = random_orbit(seed)
            out = orbit_correction_bounds(d, rate, s, c)
            self.assertLessEqual(out.floor, out.ceiling)
            self.assertLess(out.ceiling / out.floor, 1.02 / (1.0 - VALUE / EDGE))
            fine = orbit_correction_bounds(d, rate, s, c, steps=32)
            self.assertGreaterEqual(fine.floor, out.floor * (1 - 1e-12))
            self.assertLessEqual(fine.ceiling, out.ceiling * (1 + 1e-12))
            # The Floquet vector has a free factor: s and c change together.
            other = orbit_correction_bounds(
                d, rate, [7 * v for v in s], [7 * v for v in c]
            )
            self.assertAlmostEqual(other.floor / out.floor, 1.0, places=11)
            self.assertAlmostEqual(other.ceiling / out.ceiling, 1.0, places=11)
            turned = orbit_correction_bounds(*(v[7:] + v[:7] for v in (d, rate, s, c)))
            self.assertAlmostEqual(turned.floor / out.floor, 1.0, places=9)
            self.assertAlmostEqual(turned.ceiling / out.ceiling, 1.0, places=9)
            self.assertEqual(turned.wait, out.wait[7:] + out.wait[:7])
            twice = orbit_correction_bounds(d + d, rate + rate, s + s, c + c)
            self.assertAlmostEqual(twice.floor / out.floor, 1.0, places=9)

    def test_parts_in_which_the_deviation_shrinks(self) -> None:
        """Coarse cells stay below the least costs that the benchmark finds."""
        for d, rate, c, least, later in (
            ([2.0, 2.0], [-1.5, 3.0], [1.0, 0.1], 1.582, False),
            ([3.0, 1.0], [-1.0, 5.0], [1.0, 0.05], 0.481, True),
            ([2.0, 2.0], [-2.0, 3.5], [1.0, 0.2], 1.159, False),
        ):
            last = 0.0
            for steps in (1, 2, 4, 16, 64, 256):
                out = orbit_correction_bounds(d, rate, [1.0, 1.0], c, steps=steps)
                self.assertLess(out.floor, least)
                self.assertGreater(out.ceiling, least)
                self.assertGreaterEqual(out.floor, last * (1.0 - 1e-12))
                last = out.floor
            self.assertEqual(out.wait, (False, later))
            self.assertLess(out.ceiling / out.floor, 1.0 / (1.0 - VALUE / EDGE))

    def test_a_scaled_deviation_changes_nothing(self) -> None:
        """A changing factor moves into growth, noise and response."""
        n, period = 400, 3.0
        base = scaled(period, ripple(n))
        t = [2 * math.pi * (i + 0.5) / n for i in range(n)]
        factor = [math.exp(0.4 * math.sin(v)) for v in t]
        rate = [1.0 + 0.4 * math.cos(v) * 2 * math.pi / period for v in t]
        out = orbit_correction_bounds(
            [period / n] * n,
            rate,
            factor,
            [a * b for a, b in zip(ripple(n), factor, strict=True)],
        )
        self.assertAlmostEqual(out.floor / base.floor, 1.0, delta=2e-3)
        self.assertAlmostEqual(out.ceiling / base.ceiling, 1.0, delta=2e-3)

    def test_one_place_without_any_response_elsewhere(self) -> None:
        """Corrections at one place only: everywhere else they wait."""
        n = 50
        out = scaled(1.0, [1.0] + [0.0] * (n - 1), steps=20)
        self.assertEqual(out.wait, (False,) + (True,) * (n - 1))
        self.assertLess(out.ceiling, EDGE * math.expm1(1.0) * 1.03)
        quiet = orbit_correction_bounds([1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0])
        self.assertTrue(0.0 < quiet.floor <= quiet.ceiling)

    def test_invalid_arguments(self) -> None:
        """Bad sequences and values are refused."""
        ok = ([1.0], [1.0], [1.0], [1.0])
        for k, bad in (
            (0, [0.0]),
            (1, [-1.0]),
            (1, [0.0]),
            (1, [400.0]),
            (2, [-1.0]),
            (2, [0.0]),
            (3, [0.0]),
            (3, [math.nan]),
            (0, []),
            (0, [1.0, 1.0]),
        ):
            args = list(ok)
            args[k] = bad
            with self.assertRaises(ValueError):
                orbit_correction_bounds(*args)
        for steps in (0, 1.5, True):
            with self.assertRaises(ValueError):
                orbit_correction_bounds(*ok, steps=steps)
        with self.assertRaises(ValueError):
            orbit_correction_bounds([1.0], [1.0], [1e300], [1e-300])


class AccuracyTests(unittest.TestCase):
    """The band for a given root mean square."""

    def test_mean_square_and_cost_by_quadrature(self) -> None:
        """The density of the reflected deviation gives both numbers."""
        rate, s, c = 0.4, 1.7, 2.3
        for q in (0.05, 0.4, 1.2):
            law = accurate_correction_rate(rate, s, response=c, deviation=q)
            n, h = 4000, 2.0 * law.band / 4000
            total = square = 0.0
            for i in range(n):
                z = -law.band + (i + 0.5) * h
                weight = math.exp(rate * (z * z - law.band**2) / s**2)
                total += weight * h
                square += z * z * weight * h
            self.assertAlmostEqual(math.sqrt(square / total) / q, 1.0, places=5)
            # The flow at the two edges is s^2 / 2 times the density each.
            self.assertAlmostEqual(law.rate * total / (s * s / c), 1.0, places=5)

    def test_no_other_rule_is_better(self) -> None:
        """Certificate: slope below one and gain above the cost, on a grid."""
        for q in (0.1, 0.35, 0.55):
            law = accurate_correction_rate(1.0, 1.0, response=1.0, deviation=q)
            b, d = law.band, 0.5 / law.rate
            turn = 1.0 - 2.0 * b * d
            weight = turn / (d - b * turn)
            self.assertGreater(weight, 0.0)
            total = law.rate + weight * q * q
            slope, x, h = 0.0, 0.0, b / 4000
            for _ in range(4000):
                # w' = 2 (cost - weight x^2 - x w), by the midpoint rule.
                middle = slope + h * (total - weight * x * x - x * slope)
                y = x + h / 2
                slope += 2.0 * h * (total - weight * y * y - y * middle)
                x += h
                self.assertTrue(0.0 <= slope <= 1.0 + 1e-6)
            self.assertAlmostEqual(slope, 1.0, places=5)
            self.assertAlmostEqual(b + weight * b * b, total, places=9)

    def test_limits(self) -> None:
        """A loose limit costs nothing, a tight one goes with its inverse."""
        free = least_correction_rate(1.0, 1.0, response=1.0)
        self.assertEqual(
            accurate_correction_rate(1.0, 1.0, response=1.0, deviation=0.6), free
        )
        near = accurate_correction_rate(1.0, 1.0, response=1.0, deviation=0.5949)
        self.assertAlmostEqual(near.rate, free.rate, places=6)
        tight = accurate_correction_rate(1.0, 1.0, response=1.0, deviation=1e-5)
        self.assertAlmostEqual(tight.rate * 2 * math.sqrt(3) * 1e-5, 1.0, places=8)
        with self.assertRaises(ValueError):
            accurate_correction_rate(1.0, 1.0, response=1.0, deviation=0.0)


class SpiralTests(unittest.TestCase):
    """The disc of a growing oscillation."""

    def test_certificate(self) -> None:
        """Radial slope at most one, gain equal inside and larger outside."""
        law = spiral_correction_rate(1.0, 1.0, response=1.0)
        r0 = law.band
        self.assertAlmostEqual(math.exp(r0**2), 1.0 + 2.0 * r0**2, places=12)
        for i in range(1, 400):
            r = i / 100.0
            slope = law.rate * -math.expm1(-r * r) / r
            self.assertLessEqual(slope, 1.0 + 1e-12)
            if r > r0:
                self.assertGreater(0.5 / r + r, law.rate)
        self.assertAlmostEqual(law.rate * -math.expm1(-r0 * r0) / r0, 1.0, places=12)

    def test_cost_from_the_stationary_density(self) -> None:
        """The flow at the edge of the density ``r exp(r^2)`` equals the rate."""
        law = spiral_correction_rate(0.6, 1.4, response=0.5)
        r0 = law.band * math.sqrt(0.6) / 1.4
        flow = r0 * math.exp(r0**2) / math.expm1(r0**2)
        self.assertAlmostEqual(law.rate, flow * 1.4 * math.sqrt(0.6) / 0.5, places=12)

    def test_invalid(self) -> None:
        """Arguments must be positive."""
        with self.assertRaises(ValueError):
            spiral_correction_rate(1.0, 0.0, response=1.0)


if __name__ == "__main__":
    unittest.main()
