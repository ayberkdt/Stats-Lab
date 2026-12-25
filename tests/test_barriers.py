"""Tests of barrier functions, of the bound for noisy systems and of safety filters."""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
from fractions import Fraction

from uncertis.dynamics import (
    ReachProbabilityBound,
    bound_reach_probability,
    find_barrier,
)
from uncertis.dynamics.control import ControlAffineSystem, SafetyFilter
from uncertis.numerics.optimize.polynomial import CertificateError
from uncertis.numerics.optimize.polynomial.sums_of_squares import as_polynomial
from uncertis.stats.processes import OrnsteinUhlenbeck, first_passage

F = Fraction


def spring(x):  # type: ignore[no-untyped-def]
    """Return the system of Prajna and Jadbabaie, a spring that softens."""
    return (x[1], -x[0] + x[0] ** 3 / 3 - x[1])


def disc(a, b, radius):  # type: ignore[no-untyped-def]
    """Return a polynomial that is not negative in a disc."""
    return lambda x: F(radius) ** 2 - (x[0] - F(a)) ** 2 - (x[1] - F(b)) ** 2


DOCKING = {
    "start": [lambda x: 100 - (x[0] - 100) ** 2 - 2500 * x[1] ** 2],
    # Contact with more than 0.1 m/s.
    "unsafe": [lambda x: -x[0], lambda x: -x[1] - F(1, 10)],
    "region": [
        lambda z: 150**2 - z[0] ** 2 - 2500 * z[1] ** 2,
        lambda z: F(1, 10**8) - z[2] ** 2,
    ],
}


def docking(z):  # type: ignore[no-untyped-def]
    """Return range and speed under feedback, with an unknown acceleration."""
    return (z[1], -F(4, 10000) * z[0] - F(4, 100) * z[1] + z[2])


class BarrierTests(unittest.TestCase):
    """Proofs that some states are never reached."""

    def test_published_example(self) -> None:
        """A function is found, and it separates simulated solutions."""
        found = find_barrier(
            spring,
            2,
            start=[disc(1.5, 0, 0.5)],
            unsafe=[disc(-1, -1, 0.4)],
            region=[disc(0, 0, 3)],
        )
        self.assertTrue(found.verify())
        self.assertFalse(found.holds_for_all_times)
        self.assertGreater(found((-1.0, -1.0)), 0.0)
        rng = random.Random(1)
        for _ in range(20):
            angle, radius = rng.uniform(0.0, 6.3), 0.5 * math.sqrt(rng.random())
            x = [1.5 + radius * math.cos(angle), radius * math.sin(angle)]
            for _ in range(600):
                self.assertLessEqual(found(x), 1e-9)
                k = spring(x)
                middle = [v + 0.01 * w for v, w in zip(x, k, strict=True)]
                x = [v + 0.02 * w for v, w in zip(x, spring(middle), strict=True)]
                if math.hypot(*x) > 3.0:
                    break

    def test_proof_for_all_times_with_unknown_inputs(self) -> None:
        """A docking stays slow, whatever an acceleration below 1e-4 does."""
        found = find_barrier(docking, 2, unknowns=1, contained=True, **DOCKING)
        self.assertTrue(found.verify())
        self.assertTrue(found.holds_for_all_times)
        # The worst acceleration from many starts, and a random one.
        rng = random.Random(2)
        for trial in range(30):
            angle = rng.uniform(0.0, 6.3)
            x, w = [100.0 + 10.0 * math.cos(angle), 0.2 * math.sin(angle)], 1e-4
            for _ in range(800):
                if trial % 3 == 0:
                    w = -1e-4
                elif trial % 3 == 1 and rng.random() < 0.1:
                    w = -w
                rate = [float(v) for v in docking([*x, w])]
                x = [v + 0.5 * k for v, k in zip(x, rate, strict=True)]
                self.assertLessEqual(found(x), 1e-6)
                self.assertFalse(x[0] < 0.0 and x[1] < -0.1)

    def test_wrong_proofs_are_rejected(self) -> None:
        """The check compares every proof with the system it is about."""
        found = find_barrier(docking, 2, unknowns=1, contained=True, **DOCKING)
        faster = tuple(2 * f for f in found.rates)
        for changed in (
            dataclasses.replace(found, function=found.function * 2),
            dataclasses.replace(found, rates=faster),
            dataclasses.replace(found, below=found.above),
            dataclasses.replace(found, region=found.region[1:]),
            dataclasses.replace(found, border=(), inside=found.inside),
            dataclasses.replace(found, decay=found.decay + 1),
        ):
            self.assertFalse(changed.verify())

    def test_systems_that_get_there_are_refused(self) -> None:
        """No function exists if a solution reaches the unsafe states."""
        rng = random.Random(3)
        refused = 0
        for _ in range(6):
            # A rotation carries the start through the unsafe disc.
            speed = F(rng.randint(5, 20), 10)
            angle, radius = rng.uniform(1.0, 5.0), rng.uniform(0.8, 1.5)
            at = [
                F(round(100 * radius * v), 100)
                for v in (math.cos(angle), math.sin(angle))
            ]
            begin = F(round(100 * radius), 100)
            with self.assertRaises(CertificateError):
                find_barrier(
                    lambda x, s=speed: (-s * x[1], s * x[0]),
                    2,
                    start=[disc(begin, 0, 0.2)],
                    unsafe=[disc(*at, 0.2)],
                    region=[disc(0, 0, 3)],
                    degree=2 if refused % 2 else 4,
                )
            refused += 1
        self.assertEqual(refused, 6)

    def test_refusals(self) -> None:
        """Start and unsafe states have to be described."""
        with self.assertRaises(ValueError):
            find_barrier(spring, 2, start=[], unsafe=[disc(0, 0, 1)])


class ReachProbabilityTests(unittest.TestCase):
    """The bound of the probability to reach unsafe states."""

    def bound(self, duration: float, degree: int) -> ReachProbabilityBound:
        """Return the bound for ``dx = -x dt + dW/2`` and the limit one."""
        return bound_reach_probability(
            lambda x: (-x[0],),
            lambda x: ((F(1, 2),),),
            1,
            start=[lambda x: F(1, 100) - x[0] ** 2],
            unsafe=[lambda x: x[0] - 1],
            region=[lambda x: (x[0] + 3) * (F(1001, 1000) - x[0])],
            duration=duration,
            degree=degree,
        )

    def test_bound_against_the_exact_law(self) -> None:
        """The bound is above the exact probability and falls with the degree."""
        process = OrnsteinUhlenbeck(1.0, 0.0, 0.5)
        for duration in (0.5, 2.0):
            exact = first_passage(process, 1.0, 0.1, duration).probability
            values = [self.bound(duration, degree) for degree in (2, 4, 6)]
            for found in values:
                self.assertTrue(found.verify())
                self.assertGreater(found.probability, exact)
            chances = [found.probability for found in values]
            self.assertEqual(chances, sorted(chances, reverse=True))
            self.assertLess(chances[-1], 0.2)

    def test_changed_bounds_are_rejected(self) -> None:
        """A smaller number than the proofs give does not pass."""
        found = self.bound(0.5, 2)
        self.assertFalse(dataclasses.replace(found, probability=0.01).verify())

    def test_bounds_of_other_systems_are_rejected(self) -> None:
        """The proofs have to be about the system that the result names."""
        found = self.bound(0.5, 2)
        louder = tuple(tuple(4 * v for v in row) for row in found.spread)
        slower = tuple(F(1, 2) * f for f in found.rates)
        wider = tuple(as_polynomial(g, 1) for g in (lambda x: x[0] - F(1, 2),))
        for change in (
            {"spread": louder},
            {"rates": slower},
            {"unsafe": wider},
            {"start": wider},
            {"region": wider},
            {"duration": 50.0},
            {"proofs": found.proofs[:3]},
        ):
            with self.subTest(change=tuple(change)):
                self.assertFalse(dataclasses.replace(found, **change).verify())

    def test_plane_with_noise(self) -> None:
        """Two states with noise in one of them, compared with simulated paths."""
        found = bound_reach_probability(
            lambda x: (x[1], -x[0] - x[1]),
            lambda x: ((0,), (F(3, 10),)),
            2,
            start=[disc(0, 0, 0.1)],
            unsafe=[lambda x: x[0] - F(4, 5)],
            region=[disc(0, 0, 2)],
            duration=2.0,
            degree=4,
        )
        self.assertTrue(found.verify())
        rng = random.Random(4)
        h, hits, paths = 0.01, 0, 1500
        for _ in range(paths):
            x = [0.1, 0.0]
            for _ in range(200):
                push = 0.3 * math.sqrt(h) * rng.gauss(0.0, 1.0)
                x = [x[0] + h * x[1], x[1] + h * (-x[0] - x[1]) + push]
                if x[0] >= 0.8:
                    hits += 1
                    break
        self.assertGreater(found.probability, hits / paths)
        self.assertLess(found.probability, 0.5)


class SafetyFilterTests(unittest.TestCase):
    """The smallest change of an input."""

    def test_nothing_is_changed_far_away(self) -> None:
        """A safe input passes."""
        system = ControlAffineSystem(1, (lambda x: (1.0,),))
        guard = SafetyFilter(system, [lambda x: 1.0 - x[0]], rate=2.0)
        found = guard([0.0], [1.5])
        self.assertEqual((found.value, found.changed), ((1.5,), False))
        # At ``x = 0.5`` the speed is at most ``2 (1 - x) = 1``.
        found = guard([0.5], [1.5])
        self.assertTrue(found.changed)
        self.assertAlmostEqual(found.value[0], 1.0, delta=1e-9)

    def test_closest_input_for_one_limit(self) -> None:
        """The change is along the gradient and as long as needed."""
        fields = (lambda x: (1.0, 0.0), lambda x: (0.0, 1.0))
        system = ControlAffineSystem(2, fields)
        guard = SafetyFilter(system, [lambda x: x[0] ** 2 + x[1] ** 2 - 1.0], rate=1.0)
        x, wanted = [1.2, 0.5], [-3.0, 0.4]
        found = guard(x, wanted).value
        slope = [2.4, 1.0]
        room = slope[0] * wanted[0] + slope[1] * wanted[1] + (1.44 + 0.25 - 1.0)
        size = slope[0] ** 2 + slope[1] ** 2
        for u, w, s in zip(found, wanted, slope, strict=True):
            self.assertAlmostEqual(u, w - room / size * s, delta=1e-9)

    def test_keep_out_zone_with_accelerations(self) -> None:
        """A chaser that is commanded through a target goes around it."""

        def drift(x):  # type: ignore[no-untyped-def]
            """Return the motion without thrust."""
            return (x[2], x[3], 0.0 * x[0], 0.0 * x[1])

        system = ControlAffineSystem(
            4,
            (lambda x: (0.0, 0.0, 1.0, 0.0), lambda x: (0.0, 0.0, 0.0, 1.0)),
            drift=drift,
        )
        guard = SafetyFilter(
            system,
            [lambda x: x[0] ** 2 + x[1] ** 2 - 1.0],
            rate=1.0,
            delay=2,
            uncertainty=(0.0, 0.0, 0.036, 0.036),
        )
        rng = random.Random(6)
        smallest = {True: 9.0, False: 9.0}
        for filtered in (True, False):
            x, h = [-4.0, 0.2, 0.0, 0.0], 0.01
            for _ in range(2500):
                wanted = [-0.5 * (x[0] - 4.0) - 1.4 * x[2], -0.5 * x[1] - 1.4 * x[3]]
                u = guard(x, wanted).value if filtered else tuple(wanted)
                push = [0.0, 0.0, *(rng.choice((-0.036, 0.036)) for _ in range(2))]
                rate = [x[2], x[3], u[0], u[1]]
                x = [v + h * (r + w) for v, r, w in zip(x, rate, push, strict=True)]
                smallest[filtered] = min(smallest[filtered], math.hypot(x[0], x[1]))
            self.assertLess(math.hypot(x[0] - 4.0, x[1]), 0.3)
        self.assertGreater(smallest[True], 0.99)
        self.assertLess(smallest[False], 0.6)

    def test_unknown_speed_with_an_acceleration_as_the_input(self) -> None:
        """An unknown vector that acts before the input does is covered too."""
        cart = ControlAffineSystem(
            2, (lambda x: (0.0, 1.0),), drift=lambda x: (x[1], 0.0 * x[0])
        )
        ends = []
        for size in (0.1, (0.1, 0.0), 0.0):
            guard = SafetyFilter(
                cart, [lambda x: 1.0 - x[0]], rate=1.0, delay=2, uncertainty=size
            )
            x, h = [0.0, 0.0], 0.005
            for _ in range(4000):
                (u,) = guard(x, [3.0]).value
                # A wind that always blows towards the wall.
                x = [x[0] + h * (x[1] + 0.1), x[1] + h * u]
            ends.append(x[0])
        self.assertLess(ends[0], 1.0 + 1e-9)
        self.assertGreater(ends[0], 0.85)
        self.assertAlmostEqual(ends[1], 1.0, delta=1e-6)
        # A filter that knows nothing of the wind lets the cart pass the wall.
        self.assertAlmostEqual(ends[2], 1.2, delta=1e-3)

    def test_covered_states_and_a_wrong_delay(self) -> None:
        """A state that is too fast is reported, and an input that acts at once."""
        cart = ControlAffineSystem(
            2, (lambda x: (0.0, 1.0),), drift=lambda x: (x[1], 0.0 * x[0])
        )
        guard = SafetyFilter(cart, [lambda x: 1.0 - x[0]], rate=2.0, delay=2)
        self.assertTrue(guard([0.5, 0.9], [0.0]).covered)
        fast = guard([0.5, 1.1], [0.0])
        self.assertFalse(fast.covered)
        self.assertEqual(fast.values, (0.5,))
        early = SafetyFilter(cart, [lambda x: 1.0 - x[0] - x[1]], rate=2.0, delay=2)
        with self.assertRaisesRegex(ValueError, "earlier than delay"):
            early([0.0, 0.0], [0.0])

    def test_limits_that_cannot_be_kept(self) -> None:
        """Too little thrust is an error, not a silent violation."""
        system = ControlAffineSystem(
            1, (lambda x: (1.0,),), drift=lambda x: (1.0 + x[0],)
        )
        guard = SafetyFilter(
            system, [lambda x: 1.0 - x[0]], rate=1.0, effort=[(-0.5, 0.5)]
        )
        self.assertEqual(guard([0.0], [0.0]).value, (0.0,))
        with self.assertRaises(ArithmeticError):
            guard([1.0], [0.0])
        for keywords in (
            {"rate": 0.0},
            {"rate": 1.0, "uncertainty": -1.0},
            {"rate": 1.0, "uncertainty": (0.1, 0.1)},
        ):
            with self.assertRaises(ValueError):
                SafetyFilter(system, [lambda x: x[0]], **keywords)
        with self.assertRaises(ValueError):
            SafetyFilter(system, [], rate=1.0)


if __name__ == "__main__":
    unittest.main()
