"""Tests for the least fuel with impulses that cannot be small.

References:
    [EQ-AERO-SKIMP-001].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    least_correction_rate,
    limited_correction_rate,
    scheduled_correction_rate,
)

EDGE = 0.9241388730045918


def rule(smallest: float = 0.0, fixed_cost: float = 0.0):
    """Return the rule in scaled units."""
    return limited_correction_rate(
        1.0, 1.0, response=1.0, smallest=smallest, fixed_cost=fixed_cost
    )


def dawson(x: float) -> float:
    """Return the Dawson function by the trapezium rule."""
    n = 4000
    h = x / n
    inner = sum(math.exp((i * h) ** 2 - x * x) for i in range(1, n))
    return h * (inner + 0.5 * (1.0 + math.exp(-x * x)))


class LimitedCorrectionTests(unittest.TestCase):
    """The rule against limits, a dynamic programme and simulation."""

    def test_without_limits_it_is_the_band_of_least_fuel(self) -> None:
        """The rule becomes reflection."""
        out = limited_correction_rate(0.3, 2.0, response=0.7)
        law = least_correction_rate(0.3, 2.0, response=0.7)
        self.assertAlmostEqual(out.cost, law.rate, places=13)
        self.assertAlmostEqual(out.trigger, law.band, places=13)
        self.assertEqual(out.trigger, out.target)
        self.assertEqual(out.frequency, math.inf)

    def test_equal_values_at_trigger_and_target(self) -> None:
        """The Dawson function has the same value at both ends."""
        for limits in ((0.3, 0.0), (1.5, 0.0), (0.0, 0.05), (0.0, 1.0)):
            out = rule(*limits)
            self.assertAlmostEqual(dawson(out.trigger), dawson(out.target), places=6)
            self.assertAlmostEqual(
                out.cost,
                out.velocity + limits[1] * out.frequency,
                places=12,
            )

    def test_dynamic_programme_over_all_rules(self) -> None:
        """Values of a dynamic programme, with the step taken to zero.

        The programme lets every state jump to every other one. Its steps of 0.08 and
        0.04 and the extrapolation are in ``benchmarks/station_keeping_impulses.py``.
        """
        for limits, value in (
            ((0.0, 0.1), 1.09486),
            ((0.0, 0.3), 1.28919),
            ((0.0, 1.0), 1.79215),
            ((0.4, 0.0), 0.93699),
            ((0.8, 0.0), 0.97338),
        ):
            self.assertAlmostEqual(rule(*limits).cost / value, 1.0, delta=1.5e-3)

    def test_small_limits(self) -> None:
        """The first terms of the cost for small limits."""
        for m in (0.02, 0.05):
            self.assertAlmostEqual(
                (rule(m).cost / EDGE - 1.0) / (m * m / 12.0), 1.0, delta=3e-3
            )
        for k in (1e-7, 1e-5):
            self.assertAlmostEqual(
                (rule(0.0, k).cost / EDGE - 1.0) / (0.75 * k) ** (2 / 3),
                1.0,
                delta=0.01,
            )

    def test_the_small_window_joins_the_general_one(self) -> None:
        """Both ways to the window agree where they meet."""
        k = (1e-5) ** 3 / 0.75
        a, b = rule(0.0, 0.999 * k), rule(0.0, 1.001 * k)
        self.assertAlmostEqual(a.trigger, b.trigger, delta=1e-7)
        self.assertAlmostEqual(a.cost, b.cost, places=11)

    def test_the_smallest_impulse_can_be_tiny(self) -> None:
        """A limit below the resolution of the search keeps the band of least fuel."""
        for m in (1e-300, 1e-17, 1e-12, 1e-8, 0.999e-5, 1.001e-5):
            out = rule(m)
            self.assertAlmostEqual(out.trigger, EDGE + 0.5 * m, delta=1e-9)
            self.assertAlmostEqual(out.target, EDGE - 0.5 * m, delta=1e-9)
            self.assertAlmostEqual(out.cost, EDGE, places=10)

    def test_other_windows_cost_more(self) -> None:
        """The cost of a rule is its size over the mean time between corrections."""

        def cost(target: float, trigger: float, work: float) -> float:
            n = 200
            h = (trigger - target) / n
            area = h * sum(dawson(target + (i + 0.5) * h) for i in range(n))
            return (trigger - target + work) / (2.0 * area)

        best = rule(0.0, 0.2)
        least = cost(best.target, best.trigger, 0.2)
        self.assertAlmostEqual(least, best.cost, places=4)
        for a, b in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.08), (0.0, -0.08)):
            self.assertGreater(cost(best.target + a, best.trigger + b, 0.2), least)

    def test_simulation(self) -> None:
        """Trigger and target in a simulation give the cost and the frequency."""
        out = rule(1.0)
        rng, dt = random.Random(5), 1.0 / 400.0
        grow, noise = math.exp(dt), math.sqrt(math.expm1(2.0 * dt) / 2.0)
        edge = out.trigger - 0.5826 * math.sqrt(dt)
        used = count = 0.0
        x, steps = 0.0, 600_000
        for _ in range(steps):
            x = grow * x + noise * rng.gauss(0.0, 1.0)
            if abs(x) >= edge:
                used += abs(x) - out.target
                count += 1.0
                x = math.copysign(out.target, x)
        self.assertAlmostEqual(used / (steps * dt) / out.cost, 1.0, delta=0.04)
        self.assertAlmostEqual(count / (steps * dt) / out.frequency, 1.0, delta=0.04)

    def test_units(self) -> None:
        """The rule scales with the units of time, deviation and velocity."""
        out = limited_correction_rate(
            2.0, 3.0, response=5.0, smallest=0.1, fixed_cost=0.07
        )
        unit = 3.0 / math.sqrt(2.0) / 5.0
        plain = rule(0.1 / unit, 0.07 / unit)
        self.assertAlmostEqual(out.cost, plain.cost * unit * 2.0, places=12)
        self.assertAlmostEqual(out.trigger, plain.trigger * unit * 5.0, places=12)
        self.assertAlmostEqual(out.frequency, plain.frequency * 2.0, places=11)

    def test_large_limits(self) -> None:
        """A very large impulse makes the rule wait for a deviation of its size."""
        out = rule(1e4)
        self.assertAlmostEqual(out.trigger / 1e4, 1.0, places=6)
        self.assertLess(out.target, 1e-3)
        self.assertGreater(rule(0.0, 100.0).cost, 25.0)

    def test_below_corrections_on_a_schedule(self) -> None:
        """With one correction per growth time the rule beats the best schedule."""
        self.assertLess(
            rule(1.0).cost, scheduled_correction_rate(1.0, 1.0, response=1.0).rate
        )

    def test_arguments(self) -> None:
        """Invalid numbers are refused."""
        for kwargs in (
            {"smallest": -1.0},
            {"fixed_cost": -1.0},
            {"smallest": math.nan},
            {"fixed_cost": math.inf},
            {"smallest": 1e7},
            {"response": 0.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                limited_correction_rate(1.0, 1.0, **{"response": 1.0, **kwargs})
        with self.assertRaises(ValueError):
            limited_correction_rate(0.0, 1.0, response=1.0)
        with self.assertRaises(ValueError):
            limited_correction_rate(1.0, 0.0, response=1.0)


if __name__ == "__main__":
    unittest.main()
