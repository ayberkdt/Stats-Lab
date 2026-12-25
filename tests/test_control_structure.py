"""Tests of the structure of nonlinear control systems.

The answers are known from the literature or follow from a conserved quantity.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from uncertis.dynamics.control import (
    ControlAffineSystem,
    LinearizingFeedback,
    accessibility,
    feedback_linearizability,
    observability,
    relative_degree,
    small_time_controllability,
)
from uncertis.numerics import admath
from uncertis.numerics.linalg import matmul

F = Fraction
Field = Callable[[Sequence[Any]], Sequence[Any]]


def constant(*values: Any) -> Field:
    """Return a field that is the same everywhere."""
    return lambda _: values


def forward(x: Sequence[Any]) -> Sequence[Any]:
    """Drive a unicycle forward."""
    return (admath.cos(x[2]), admath.sin(x[2]), 0)


UNICYCLE = (forward, constant(0, 0, 1))


def euler(moments: Sequence[int]) -> Field:
    """Return the equations of Euler for a rigid body."""
    a, b, c = moments
    return lambda w: (
        F(b - c, a) * w[1] * w[2],
        F(c - a, b) * w[2] * w[0],
        F(a - b, c) * w[0] * w[1],
    )


def attitude(moments: Sequence[int]) -> Field:
    """Return attitude (vector of Gibbs) and rates of a rigid body."""
    rates = euler(moments)

    def field(x: Sequence[Any]) -> Sequence[Any]:
        """Return the drift."""
        g, w = x[:3], x[3:]
        along = g[0] * w[0] + g[1] * w[1] + g[2] * w[2]
        cross = (
            g[1] * w[2] - g[2] * w[1],
            g[2] * w[0] - g[0] * w[2],
            g[0] * w[1] - g[1] * w[0],
        )
        turned = [
            F(1, 2) * (a + b + c * along) for a, b, c in zip(w, cross, g, strict=True)
        ]
        return (*turned, *rates(w))

    return field


def orbit(x: Sequence[Any]) -> Sequence[Any]:
    """Move in the plane around a body, seen from a frame that turns once per orbit."""
    r, v, _, rate = x
    return (v, r * rate**2 - 1 / r**2, rate - 1, -2 * v * rate / r)


CIRCLE = (F(1), F(0), F(0), F(1))


class SpanTests(unittest.TestCase):
    """Ranks of brackets."""

    def _check(
        self,
        system: ControlAffineSystem,
        point: Sequence[Any],
        growth: tuple[int, ...],
        rank: int,
        depth: int = 6,
    ) -> None:
        """Compare the growth of the rank with the known one."""
        found = accessibility(system, point, depth=depth)
        self.assertTrue(found.exact)
        self.assertEqual(found.growth[: len(growth)], growth)
        self.assertEqual(found.rank, rank)
        self.assertEqual(len(found.unreached), system.dimension - rank)
        self.assertEqual(found.is_accessible, rank == system.dimension)

    def test_vehicles_without_drift(self) -> None:
        """Unicycle, car, vehicles with trailers and a ball on a plane."""
        zero = F(0)
        sin, cos, tan = admath.sin, admath.cos, admath.tan
        self._check(ControlAffineSystem(3, UNICYCLE), (zero,) * 3, (2, 3), 3)
        car = ControlAffineSystem(
            4,
            (
                lambda x: (cos(x[2]), sin(x[2]), tan(x[3]), 0),
                constant(0, 0, 0, 1),
            ),
        )
        self._check(car, (zero,) * 4, (2, 3, 4), 4)
        one = ControlAffineSystem(
            4,
            (
                lambda x: (cos(x[2]), sin(x[2]), 0, sin(x[2] - x[3])),
                constant(0, 0, 1, 0),
            ),
        )
        self._check(one, (zero,) * 4, (2, 3, 4), 4)

        def pulled(x: Sequence[Any]) -> Sequence[Any]:
            """Pull two trailers."""
            first, second = x[2] - x[3], x[3] - x[4]
            return (
                cos(x[2]),
                sin(x[2]),
                0,
                sin(first),
                cos(first) * sin(second),
            )

        two = ControlAffineSystem(5, (pulled, constant(0, 0, 1, 0, 0)))
        self._check(two, (zero,) * 5, (2, 3, 4, 5), 5)

        def rolling(axis: tuple[int, int, int], *move: int) -> Field:
            """Roll a ball over a plane; the attitude is a vector of Gibbs."""

            def field(x: Sequence[Any]) -> Sequence[Any]:
                """Return the velocities of the center and of the attitude."""
                g = x[2:]
                along = sum(a * b for a, b in zip(axis, g, strict=True))
                cross = (
                    g[1] * axis[2] - g[2] * axis[1],
                    g[2] * axis[0] - g[0] * axis[2],
                    g[0] * axis[1] - g[1] * axis[0],
                )
                turned = [
                    (a - b + c * along) / 2
                    for a, b, c in zip(axis, cross, g, strict=True)
                ]
                return (*move, *turned)

            return field

        ball = ControlAffineSystem(
            5, (rolling((0, 1, 0), 1, 0), rolling((-1, 0, 0), 0, 1))
        )
        self._check(ball, (zero,) * 5, (2, 3, 5), 5)

    def test_forms_of_martinet_engel_and_cartan(self) -> None:
        """Normal forms of planes in three, four and five dimensions."""
        zero = F(0)
        martinet = ControlAffineSystem(
            3, (constant(1, 0, 0), lambda x: (0, 1, x[0] ** 2 / 2))
        )
        self._check(martinet, (zero,) * 3, (2, 2, 3), 3)
        self._check(martinet, (F(1), zero, zero), (2, 3), 3)
        engel = ControlAffineSystem(
            4, (constant(1, 0, 0, 0), lambda x: (0, 1, x[0], x[0] ** 2 / 2))
        )
        self._check(engel, (zero,) * 4, (2, 3, 4), 4)
        cartan = ControlAffineSystem(
            5,
            (
                constant(1, 0, 0, 0, 0),
                lambda x: (0, 1, x[0], x[0] ** 2 / 2, x[0] * x[1]),
            ),
        )
        self._check(cartan, (zero,) * 5, (2, 3, 5), 5)
        heisenberg = ControlAffineSystem(
            3, (lambda x: (1, 0, -x[1]), lambda x: (0, 1, x[0]))
        )
        found = accessibility(heisenberg, (zero,) * 3)
        self.assertEqual(found.brackets, ("g1", "g2", "[g1, g2]"))
        self.assertEqual(found.directions[2], (0, 0, 2))

    def test_rigid_bodies(self) -> None:
        """Two torques are enough, unless the third axis is an axis of symmetry."""
        zero = F(0)
        two = (constant(1, 0, 0), constant(0, 1, 0))
        body = ControlAffineSystem(3, two, euler((3, 2, 1)))
        self._check(body, (zero,) * 3, (2, 2, 3), 3)
        top = ControlAffineSystem(3, two, euler((2, 2, 1)))
        self._check(top, (zero,) * 3, (2, 2, 2, 2), 2)
        self.assertEqual(accessibility(top, (zero,) * 3).unreached, ((0, 0, 1),))
        full = ControlAffineSystem(
            6,
            (constant(0, 0, 0, 1, 0, 0), constant(0, 0, 0, 0, 1, 0)),
            attitude((3, 2, 1)),
        )
        self._check(full, (zero,) * 6, (2, 4, 5, 6), 6)

    def test_orbits(self) -> None:
        """A radial force cannot change the angular momentum."""
        radial = ControlAffineSystem(4, (constant(0, 1, 0, 0),), orbit)
        found = accessibility(radial, CIRCLE)
        self.assertEqual(found.rank, 3)
        # The gradient of r^2 times the rate.
        self.assertEqual(found.unreached, ((2, 0, 0, 1),))
        tangential = ControlAffineSystem(4, (lambda x: (0, 0, 0, 1 / x[0]),), orbit)
        self.assertEqual(accessibility(tangential, CIRCLE).rank, 4)
        point = (F(6, 5), F(1, 7), F(1, 3), F(5, 6))
        found = accessibility(radial, point)
        self.assertEqual(found.rank, 3)
        slope = found.unreached[0]
        self.assertEqual(slope[0] / slope[3], 2 * point[3] / point[0])

    def test_linear_systems_against_the_matrix_of_kalman(self) -> None:
        """Random linear systems with known rank."""
        rng = random.Random(1)
        for number in range(30):
            n = rng.randint(2, 5)
            a = [[F(rng.randint(-2, 2)) for _ in range(n)] for _ in range(n)]
            if number % 2:
                # The last coordinates do not hear from the others.
                for i in range(n // 2, n):
                    for j in range(n // 2):
                        a[i][j] = F(0)
            b = [F(rng.randint(-2, 2)) for _ in range(n)]
            if number % 2:
                b[n // 2 :] = [F(0)] * (n - n // 2)
            columns, v = [], [[x] for x in b]
            for _ in range(n):
                columns.append([x[0] for x in v])
                v = [
                    list(row)
                    for row in matmul(tuple(map(tuple, a)), tuple(map(tuple, v)))
                ]
            system = ControlAffineSystem(
                n,
                (constant(*b),),
                lambda x, a=a: tuple(
                    sum((p * q for p, q in zip(row, x, strict=True)), F(0)) for row in a
                ),
            )
            zero = (F(0),) * n
            rank = _rank(columns)
            self.assertEqual(accessibility(system, zero, depth=n + 1).rank, rank)
            if rank == n:
                found = small_time_controllability(system, zero)
                self.assertEqual((found.verdict, found.weight), ("controllable", 0))

    def test_numbers_that_are_not_rational(self) -> None:
        """The same ranks with a tolerance, and marked as not exact."""
        found = accessibility(ControlAffineSystem(3, UNICYCLE), (0.3, -0.2, 0.7))
        self.assertFalse(found.exact)
        self.assertEqual(found.growth, (2, 3))
        # Rational coordinates at which the sine is not rational.
        found = accessibility(ControlAffineSystem(3, UNICYCLE), (F(0), F(0), F(1)))
        self.assertFalse(found.exact)
        self.assertEqual(found.rank, 3)
        radial = ControlAffineSystem(4, (constant(0, 1, 0, 0),), orbit)
        found = accessibility(radial, (1.2, 0.3, 0.1, 0.9))
        self.assertEqual(found.rank, 3)
        a, _, _, b = found.unreached[0]
        self.assertAlmostEqual(a / b, 2 * 0.9 / 1.2, delta=1e-9)


def _rank(rows: Sequence[Sequence[Fraction]]) -> int:
    """Return the rank of a matrix by elimination."""
    left = [list(r) for r in rows]
    rank = 0
    for column in range(len(left[0])):
        pivot = next((i for i in range(rank, len(left)) if left[i][column]), None)
        if pivot is None:
            continue
        left[rank], left[pivot] = left[pivot], left[rank]
        for i in range(rank + 1, len(left)):
            share = left[i][column] / left[rank][column]
            left[i] = [a - share * b for a, b in zip(left[i], left[rank], strict=True)]
        rank += 1
    return rank


class ShortTimeTests(unittest.TestCase):
    """Controllability in any short time."""

    def _verdict(
        self,
        dimension: int,
        inputs: tuple[Field, ...],
        drift: Field | None,
        depth: int = 6,
    ) -> tuple[str, Any]:
        """Return the verdict at the origin and the weight."""
        found = small_time_controllability(
            ControlAffineSystem(dimension, inputs, drift),
            (F(0),) * dimension,
            depth=depth,
        )
        self.assertTrue(found.exact)
        return found.verdict, found.weight

    def test_even_and_odd_powers(self) -> None:
        """A square pushes in one direction, a cube does not."""
        one = (constant(1, 0),)
        self.assertEqual(
            self._verdict(2, one, lambda x: (0, x[0] ** 2))[0], "not controllable"
        )
        self.assertEqual(
            self._verdict(2, one, lambda x: (0, x[0] ** 3))[0], "controllable"
        )
        one = (constant(1, 0, 0),)
        # A cube beats the square of an integral; this needs a heavy drift.
        verdict, weight = self._verdict(
            3, one, lambda x: (0, x[0], x[0] ** 3 + x[1] ** 2)
        )
        self.assertEqual(verdict, "controllable")
        self.assertGreater(weight, F(1, 2))
        self.assertEqual(
            self._verdict(3, one, lambda x: (0, x[0], x[0] ** 3 * x[1]))[0],
            "controllable",
        )
        self.assertEqual(
            self._verdict(3, one, lambda x: (0, x[0], x[1] ** 2))[0], "undecided"
        )

    def test_exchanges_of_inputs(self) -> None:
        """Squares with opposite signs balance each other."""
        two = (constant(1, 0, 0), constant(0, 1, 0))
        self.assertEqual(
            self._verdict(3, two, lambda x: (0, 0, x[0] * x[1]))[0], "controllable"
        )
        self.assertEqual(
            self._verdict(3, two, lambda x: (0, 0, x[0] ** 2 - x[1] ** 2))[0],
            "controllable",
        )
        found = small_time_controllability(
            ControlAffineSystem(3, two, lambda x: (0, 0, x[0] ** 2 + x[1] ** 2)),
            (F(0),) * 3,
        )
        self.assertEqual(found.verdict, "undecided")
        self.assertEqual(found.obstructions, ("[[f, g1], g1]", "[[f, g2], g2]"))

    def test_rigid_bodies_and_vehicles(self) -> None:
        """A satellite with two torques, a hovercraft with two and with one thruster."""
        torques = (constant(0, 0, 0, 1, 0, 0), constant(0, 0, 0, 0, 1, 0))
        body = attitude((3, 2, 1))
        self.assertEqual(self._verdict(6, torques, body)[0], "controllable")
        single = (constant(0, 0, 0, 1, 1, 1),)
        self.assertEqual(self._verdict(6, single, body)[0], "not controllable")
        found = accessibility(
            ControlAffineSystem(6, single, body), (F(0),) * 6, depth=6
        )
        self.assertTrue(found.is_accessible)
        sin, cos = admath.sin, admath.cos

        def ahead(x: Sequence[Any]) -> Sequence[Any]:
            """Push forward."""
            return (0, 0, 0, cos(x[2]), sin(x[2]), 0)

        def side(x: Sequence[Any]) -> Sequence[Any]:
            """Push to the side behind the center."""
            return (0, 0, 0, -sin(x[2]), cos(x[2]), F(-1, 2))

        def glide(x: Sequence[Any]) -> Sequence[Any]:
            """Move without a force."""
            return (x[3], x[4], x[5], 0, 0, 0)

        self.assertEqual(self._verdict(6, (ahead, side), glide)[0], "controllable")
        self.assertEqual(self._verdict(6, (side,), glide)[0], "not controllable")

    def test_linear_part_and_missing_drift(self) -> None:
        """An orbit with tangential thrust, and vehicles without drift."""
        tangential = ControlAffineSystem(4, (lambda x: (0, 0, 0, 1 / x[0]),), orbit)
        found = small_time_controllability(tangential, CIRCLE)
        self.assertEqual((found.verdict, found.weight), ("controllable", 0))
        radial = ControlAffineSystem(4, (constant(0, 1, 0, 0),), orbit)
        self.assertEqual(
            small_time_controllability(radial, CIRCLE).verdict, "undecided"
        )
        self.assertEqual(self._verdict(3, UNICYCLE, None)[0], "controllable")
        self.assertEqual(self._verdict(3, UNICYCLE[:1], None)[0], "undecided")
        with self.assertRaises(ValueError):
            small_time_controllability(radial, (F(1), F(1), F(0), F(1)))


class ObservabilityTests(unittest.TestCase):
    """What the outputs show."""

    def test_position_of_a_vehicle_from_a_beacon(self) -> None:
        """Distance or bearing leave the turn around the beacon unknown."""
        sin, cos = admath.sin, admath.cos

        def distance(x: Sequence[Any]) -> Sequence[Any]:
            """Return the square of the distance to the origin."""
            return (x[0] ** 2 + x[1] ** 2,)

        def bearing(x: Sequence[Any]) -> Sequence[Any]:
            """Return the tangent of the bearing of the origin."""
            ahead = -x[0] * cos(x[2]) - x[1] * sin(x[2])
            return ((x[0] * sin(x[2]) - x[1] * cos(x[2])) / ahead,)

        for outputs in (distance, bearing):
            system = ControlAffineSystem(3, UNICYCLE, outputs=outputs)
            found = observability(system, (F(1), F(2), F(0)))
            self.assertTrue(found.exact)
            self.assertEqual(found.rank, 2)
            self.assertEqual(found.unobservable, ((-2, 1, 1),))
            self.assertFalse(found.is_locally_observable)
        system = ControlAffineSystem(3, UNICYCLE, outputs=lambda x: (x[0], x[1]))
        found = observability(system, (F(1), F(2), F(0)))
        self.assertTrue(found.is_locally_observable)
        self.assertEqual(found.functions, ("h1", "h2", "L_g1 h2"))
        # With one coordinate the heading shows only when the vehicle turns as well.
        system = ControlAffineSystem(3, UNICYCLE, outputs=lambda x: (x[0],))
        found = observability(system, (F(1), F(2), F(0)))
        self.assertEqual(found.functions, ("h1", "L_g2 L_g1 h1"))
        self.assertEqual(found.unobservable, ((0, 1, 0),))

    def test_chaotic_system(self) -> None:
        """One coordinate of the system of Lorenz shows the others."""

        def lorenz(x: Sequence[Any]) -> Sequence[Any]:
            """Return the field."""
            return (
                10 * (x[1] - x[0]),
                x[0] * (28 - x[2]) - x[1],
                x[0] * x[1] - F(8, 3) * x[2],
            )

        point = (F(1), F(2), F(3))
        for k in (0, 2):
            system = ControlAffineSystem(3, (), lorenz, outputs=lambda x, k=k: (x[k],))
            self.assertEqual(observability(system, point).rank, 3)
        # On the axis the third coordinate says nothing about the others.
        found = observability(system, (F(0), F(0), F(3)))
        self.assertEqual(found.unobservable, ((1, 0, 0), (0, 1, 0)))

    def test_orbits(self) -> None:
        """Angles show an orbit completely, distances do not show the angle."""
        point = (F(1), F(1, 10), F(0), F(1))
        for k, rank in ((2, 4), (0, 3)):
            system = ControlAffineSystem(4, (), orbit, outputs=lambda x, k=k: (x[k],))
            found = observability(system, point)
            self.assertEqual(found.rank, rank)
        self.assertEqual(found.unobservable, ((0, 0, 1, 0),))
        with self.assertRaises(ValueError):
            observability(ControlAffineSystem(4, (), orbit), point)

    def test_with_a_tolerance(self) -> None:
        """Directions for numbers that are not rational."""
        system = ControlAffineSystem(
            3, UNICYCLE, outputs=lambda x: (admath.hypot(x[0], x[1]),)
        )
        found = observability(system, (0.6, 0.8, 0.4))
        self.assertFalse(found.exact)
        self.assertEqual(found.rank, 2)
        a, b, c = found.unobservable[0]
        self.assertAlmostEqual(a / c, -0.8, delta=1e-9)
        self.assertAlmostEqual(b / c, 0.6, delta=1e-9)


class LinearizationTests(unittest.TestCase):
    """Relative degrees, conditions and feedback."""

    @staticmethod
    def beam(x: Sequence[Any]) -> Sequence[Any]:
        """Roll a ball on a beam."""
        return (x[1], x[0] * x[3] ** 2 - admath.sin(x[2]), x[3], 0)

    @staticmethod
    def joint(x: Sequence[Any]) -> Sequence[Any]:
        """Move a robot arm with a flexible joint."""
        return (x[1], -admath.sin(x[0]) - x[0] + x[2], x[3], x[0] - x[2])

    def test_relative_degrees(self) -> None:
        """An oscillator, a ball on a beam and a point where the degree is lost."""

        def oscillator(x: Sequence[Any]) -> Sequence[Any]:
            """Return the oscillator of van der Pol."""
            return (x[1], (1 - x[0] ** 2) * x[1] / 2 - x[0])

        push = (constant(0, 1),)
        system = ControlAffineSystem(2, push, oscillator, lambda x: (x[0],))
        found = relative_degree(system, (F(1), F(1)))
        self.assertEqual((found.degrees, found.internal), ((2,), 0))
        self.assertTrue(found.is_defined and found.exact)
        system = ControlAffineSystem(2, push, oscillator, lambda x: (admath.sin(x[1]),))
        found = relative_degree(system, (F(1), F(0)))
        self.assertEqual((found.degrees, found.internal), ((1,), 1))
        found = relative_degree(system, (1.0, 0.5 * math.pi))
        self.assertEqual(found.degrees, (None,))
        self.assertFalse(found.is_defined)
        ball = ControlAffineSystem(
            4, (constant(0, 0, 0, 1),), self.beam, lambda x: (x[0],)
        )
        self.assertFalse(relative_degree(ball, (F(0),) * 4).is_defined)
        found = relative_degree(ball, (F(1), F(0), F(0), F(1)))
        self.assertEqual((found.degrees, found.decoupling), ((3,), ((2,),)))

    def test_feedback_linearizability(self) -> None:
        """Systems with known answers."""
        single = (constant(0, 0, 0, 1),)
        found = feedback_linearizability(
            ControlAffineSystem(4, single, self.joint), (F(0),) * 4
        )
        self.assertTrue(found.holds and found.exact)
        self.assertEqual(found.ranks, (1, 2, 3, 4))
        for point in ((F(0),) * 4, (F(1), F(0), F(0), F(1))):
            found = feedback_linearizability(
                ControlAffineSystem(4, single, self.beam), point
            )
            self.assertFalse(found.holds)
            self.assertEqual(found.reason, "brackets of G_1 leave G_1")
        body = attitude((3, 2, 1))
        torques = tuple(
            constant(*(1 if i == k else 0 for i in range(6))) for k in (3, 4, 5)
        )
        zero = (F(0),) * 6
        self.assertTrue(
            feedback_linearizability(
                ControlAffineSystem(6, torques, body), zero, order=2
            ).holds
        )
        self.assertFalse(
            feedback_linearizability(
                ControlAffineSystem(6, torques[:2], body), zero, order=2
            ).holds
        )
        found = feedback_linearizability(
            ControlAffineSystem(2, (constant(1, 0),), lambda x: (0, x[0] ** 2)),
            (F(0), F(0)),
        )
        self.assertEqual(found.reason, "the rank of G_1 is not constant near the point")
        found = feedback_linearizability(
            ControlAffineSystem(2, (constant(1, 0),), lambda x: (0, x[1])),
            (F(0), F(0)),
        )
        self.assertEqual(
            found.reason, "the brackets of the drift with the inputs span 1 of 2"
        )

    def test_feedback_makes_the_output_linear(self) -> None:
        """The arm follows the solution of a linear equation."""
        system = ControlAffineSystem(
            4, (constant(0, 0, 0, 1),), self.joint, lambda x: (x[0],)
        )
        law = LinearizingFeedback(system, (0.0,) * 4)
        self.assertEqual((law.degrees, law.internal), ((4,), 0))
        x = [0.8, 0.0, 0.2, 0.0]
        start = law.coordinates(x)[0]
        # y'''' = -(y + 4 y' + 6 y'' + 4 y'''): the solution is a cubic times exp(-t).
        step, count = 0.005, 400

        def slope(state: Sequence[float]) -> list[float]:
            """Return the derivative of the controlled system."""
            y = law.coordinates(state)[0]
            wanted = -(y[0] + 4.0 * y[1] + 6.0 * y[2] + 4.0 * y[3])
            push = law.control(state, (wanted,))[0]
            drift = self.joint(state)
            return [*drift[:3], drift[3] + push]

        for _ in range(count):
            k1 = slope(x)
            k2 = slope([a + 0.5 * step * b for a, b in zip(x, k1, strict=True)])
            k3 = slope([a + 0.5 * step * b for a, b in zip(x, k2, strict=True)])
            k4 = slope([a + step * b for a, b in zip(x, k3, strict=True)])
            x = [
                a + step / 6.0 * (b + 2 * c + 2 * d + e)
                for a, b, c, d, e in zip(x, k1, k2, k3, k4, strict=True)
            ]
        t = step * count
        # With z = exp(t) y all derivatives of the order four vanish.
        z = [
            math.fsum(math.comb(k, j) * start[j] for j in range(k + 1))
            for k in range(4)
        ]
        exact = math.exp(-t) * math.fsum(
            z[k] * t**k / math.factorial(k) for k in range(4)
        )
        self.assertAlmostEqual(x[0], exact, delta=1e-9)

    def test_two_outputs(self) -> None:
        """A vehicle that is steered by its speed and its rate of turn."""

        def drift(x: Sequence[Any]) -> Sequence[Any]:
            """Return position, heading and speed."""
            return (x[3] * admath.cos(x[2]), x[3] * admath.sin(x[2]), 0, 0)

        system = ControlAffineSystem(
            4,
            (constant(0, 0, 1, 0), constant(0, 0, 0, 1)),
            drift,
            lambda x: (x[0], x[1]),
        )
        law = LinearizingFeedback(system, (0.0, 0.0, 0.3, 2.0))
        self.assertEqual(law.degrees, (2, 2))
        state = (0.0, 0.0, 0.3, 2.0)
        turn, push = law.control(state, (1.0, -0.5))
        c, s = math.cos(0.3), math.sin(0.3)
        self.assertAlmostEqual(push * c - 2.0 * turn * s, 1.0, delta=1e-12)
        self.assertAlmostEqual(push * s + 2.0 * turn * c, -0.5, delta=1e-12)
        with self.assertRaises(ZeroDivisionError):
            law.control((0.0, 0.0, 0.3, 0.0), (1.0, 0.0))
        with self.assertRaises(ValueError):
            LinearizingFeedback(system, (0.0, 0.0, 0.3, 0.0))
        with self.assertRaises(ValueError):
            law.control(state, (1.0,))


class InputTests(unittest.TestCase):
    """Wrong input is refused."""

    def test_wrong_input(self) -> None:
        """Dimensions, names, depths and missing parts."""
        with self.assertRaises(ValueError):
            ControlAffineSystem(0, UNICYCLE)
        with self.assertRaises(ValueError):
            ControlAffineSystem(3, ())
        with self.assertRaises(ValueError):
            ControlAffineSystem(3, UNICYCLE, input_names=("speed",))
        system = ControlAffineSystem(3, UNICYCLE, input_names=("drive", "turn"))
        found = accessibility(system, (F(0),) * 3)
        self.assertEqual(found.brackets[-1], "[drive, turn]")
        with self.assertRaises(ValueError):
            accessibility(system, (F(0),) * 2)
        with self.assertRaises(ValueError):
            accessibility(system, (F(0),) * 3, depth=0)
        with self.assertRaises(ValueError):
            relative_degree(system, (F(0),) * 3)
        with self.assertRaises(ValueError):
            feedback_linearizability(system, (F(0),) * 3)
        wrong = ControlAffineSystem(2, UNICYCLE)
        with self.assertRaises((ValueError, IndexError)):
            accessibility(wrong, (F(0),) * 2)


if __name__ == "__main__":
    unittest.main()
