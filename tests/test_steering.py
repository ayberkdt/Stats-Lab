"""Inputs that bring systems to a goal."""

import math
import random
import unittest

from uncertis.dynamics.control import ControlAffineSystem, SteeringPlan, steer
from uncertis.dynamics.control.steering import _arrived, _Ends
from uncertis.numerics import admath
from uncertis.numerics.ode.taylor_series import TaylorFlow
from uncertis.numerics.verified import verified_flow


def _unicycle():
    """Return a vehicle with a speed and a turning rate."""
    return ControlAffineSystem(
        3,
        (
            lambda x: [admath.cos(x[2]), admath.sin(x[2]), 0.0 * x[0]],
            lambda x: [0.0 * x[0], 0.0 * x[0], 1.0 + 0.0 * x[0]],
        ),
    )


def _enclosed_area():
    """Return the system whose third state is twice the enclosed area."""
    return ControlAffineSystem(
        3,
        (
            lambda x: [1.0 + 0.0 * x[0], 0.0 * x[0], -x[1]],
            lambda x: [0.0 * x[0], 1.0 + 0.0 * x[0], x[0]],
        ),
    )


def _car():
    """Return a car with speed and rate of the wheel."""
    return ControlAffineSystem(
        4,
        (
            lambda x: [
                admath.cos(x[2]),
                admath.sin(x[2]),
                admath.tan(x[3]),
                0.0 * x[0],
            ],
            lambda x: [0.0 * x[0], 0.0 * x[0], 0.0 * x[0], 1.0 + 0.0 * x[0]],
        ),
    )


def _simulated(system, plan, steps=2000):
    """Integrate a plan with the classical scheme of order four in plain floats."""

    def rate(t, x):
        """Return the rates with inputs written out here."""
        w = 2.0 * math.pi / plan.duration
        total = [0.0] * len(x)
        if system.drift is not None:
            total = [float(v) for v in system.drift(x)]
        for wave, g in zip(plan.waves, system.inputs, strict=True):
            u = wave[0] + sum(
                wave[2 * k - 1] * math.cos(k * w * t)
                + wave[2 * k] * math.sin(k * w * t)
                for k in range(1, len(wave) // 2 + 1)
            )
            total = [a + u * float(b) for a, b in zip(total, g(x), strict=True)]
        return total

    x, h = list(plan.start), plan.duration / steps
    for n in range(steps):
        t = n * h
        a = rate(t, x)
        b = rate(t + 0.5 * h, [v + 0.5 * h * r for v, r in zip(x, a, strict=True)])
        c = rate(t + 0.5 * h, [v + 0.5 * h * r for v, r in zip(x, b, strict=True)])
        d = rate(t + h, [v + h * r for v, r in zip(x, c, strict=True)])
        x = [
            v + h / 6.0 * (p + 2.0 * q + 2.0 * r + s)
            for v, p, q, r, s in zip(x, a, b, c, d, strict=True)
        ]
    return x


class SteeringTests(unittest.TestCase):
    """Plans arrive, and a failure is reported."""

    def _check(self, system, plan, tolerance=1e-9):
        """Compare the end of an independent simulation with the goal."""
        self.assertIsInstance(plan, SteeringPlan)
        self.assertTrue(plan.reached, plan.message)
        self.assertLessEqual(plan.miss, 1e-10)
        for a, b in zip(_simulated(system, plan), plan.goal, strict=True):
            self.assertAlmostEqual(a, b, delta=tolerance)

    def test_vehicle(self):
        """Random pairs of states are connected."""
        system, rng = _unicycle(), random.Random(1)
        for _ in range(4):
            start, goal = ([rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in "ab")
            self._check(system, steer(system, start, goal, effort_steps=3))

    def test_known_optimum(self):
        """The enclosed area is reached with nearly the smallest effort."""
        system = _enclosed_area()
        plan = steer(system, [0.0] * 3, [0.0, 0.0, 1.0], waves=1, effort_steps=40)
        self._check(system, plan)
        self.assertGreaterEqual(plan.effort, 2.0 * math.pi * (1.0 - 1e-9))
        self.assertLess(plan.effort, 2.0 * math.pi * 1.0001)
        longer = steer(
            system, [0.0] * 3, [0.0, 0.0, -1.0], waves=1, duration=4.0, effort_steps=40
        )
        self._check(system, longer)
        # The effort counts inputs relative to their typical size 1/4.
        self.assertAlmostEqual(longer.effort, 16.0 * 2.0 * math.pi / 4.0, delta=0.01)

    def test_rest_is_singular(self):
        """At rest no change of the inputs moves the vehicle sideways."""
        ends = _Ends(_unicycle(), [0.0] * 3, [0.0, 0.5, 0.0], 1.0, [1.0, 1.0], 5)
        rest, slope = ends.at((0.0,) * ends.size)
        self.assertEqual(rest, (0.0, 0.5, 0.0))
        self.assertLess(max(map(abs, slope[1])), 1e-15)
        self.assertGreater(max(map(abs, slope[0])), 0.5)
        stuck, left, _ = _arrived(ends, (0.0,) * ends.size, 1e-9, 40)
        self.assertGreater(abs(left[1]), 0.49)
        loops = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        self.assertGreater(max(map(abs, ends.at(loops)[1][1])), 0.01)

    def test_effort_is_the_integral(self):
        """The effort is the integral of the squared inputs over their sizes."""
        system = _unicycle()
        plan = steer(
            system, [0.0] * 3, [0.0, 0.5, 0.0], typical=[2.0, 0.5], duration=3.0
        )
        self._check(system, plan)
        n = 400
        total = sum(
            (u / 2.0) ** 2 + (v / 0.5) ** 2
            for u, v in (plan.inputs(3.0 * k / n) for k in range(n))
        )
        self.assertAlmostEqual(plan.effort, 3.0 * total / n, places=9)
        first = steer(
            system,
            [0.0] * 3,
            [0.0, 0.5, 0.0],
            typical=[2.0, 0.5],
            duration=3.0,
            effort_steps=0,
        )
        self.assertLess(plan.effort, 0.8 * first.effort)

    def test_parking_with_a_proof(self):
        """A car moves sideways, and its end point is proved."""
        system = _car()
        plan = steer(
            system,
            [0.0] * 4,
            [0.0, 1.0, 0.0, 0.0],
            duration=10.0,
            typical=[1.0, 0.1],
            effort_steps=5,
        )
        self._check(system, plan, 1e-7)
        proved = verified_flow(plan.rates, plan.start, plan.duration)
        for v, g in zip(proved.state, plan.goal, strict=True):
            self.assertLess(max(abs(v.lo - g), abs(v.hi - g)), 1e-8)
        path = plan.trajectory()
        self.assertLess(max(abs(path(0.1 * k)[3]) for k in range(101)), 0.6)

    def test_drift(self):
        """A mass with a force needs its drift to move."""
        system = ControlAffineSystem(
            2, (lambda x: [0.0 * x[0], 1.0 + 0.0 * x[0]],), drift=lambda x: [x[1], 0.0]
        )
        plan = steer(system, [0.0, 0.0], [1.0, 0.0], waves=1, effort_steps=30)
        self._check(system, plan)
        # The best input 6 - 12 t has the effort 12; one wave comes near to it.
        self.assertGreater(plan.effort, 12.0)
        self.assertLess(plan.effort, 20.0)

    def test_goal_that_cannot_be_reached(self):
        """A conserved quantity makes the goal impossible, and the plan says so."""
        system = ControlAffineSystem(
            3,
            (
                lambda x: [1.0 + 0.0 * x[0], 0.0 * x[0], x[1]],
                lambda x: [0.0 * x[0], 1.0 + 0.0 * x[0], x[0]],
            ),
        )
        plan = steer(system, [0.0] * 3, [0.0, 0.0, 1.0], attempts=2)
        self.assertFalse(plan.reached)
        self.assertGreater(plan.miss, 0.1)
        self.assertIn("2 of 3", plan.message)
        near = steer(system, [0.0] * 3, [1.0, 1.0, 1.0], attempts=2)
        self.assertAlmostEqual(near.miss, 0.0, places=8)

    def test_rates_follow_the_inputs(self):
        """The rates of the plan are those of the system."""
        system = _unicycle()
        plan = steer(system, [0.0] * 3, [1.0, 0.0, 0.5], effort_steps=0)
        speed, turn = plan.inputs(0.3)
        rates = plan.rates(0.3, [0.0, 0.0, 0.2])
        self.assertAlmostEqual(rates[0], speed * math.cos(0.2))
        self.assertAlmostEqual(rates[2], turn)
        flow = TaylorFlow(plan.rates, 3)
        end = flow.integrate(plan.start, plan.duration).final
        for a, b in zip(end, plan.trajectory()(1.0), strict=True):
            self.assertAlmostEqual(a, b, places=13)

    def test_refusals(self):
        """Wrong shapes and settings are refused."""
        system = _unicycle()
        with self.assertRaises(ValueError):
            steer(system, [0.0, 0.0], [0.0] * 3)
        with self.assertRaises(ValueError):
            steer(system, [0.0] * 3, [0.0] * 3, typical=[1.0])
        with self.assertRaises(ValueError):
            steer(system, [0.0] * 3, [0.0] * 3, duration=0.0)
        alone = ControlAffineSystem(1, (), drift=lambda x: [x[0]])
        with self.assertRaises(ValueError):
            steer(alone, [0.0], [1.0])


if __name__ == "__main__":
    unittest.main()
