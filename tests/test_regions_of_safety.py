"""States from which limits can be kept, and least times, against exact answers.

The regions of six systems are known in closed form. A cell that is called safe must lie
inside of the exact region with all its corners, a cell that is called lost outside.

References:
    [EQ-REACH-KEEP-001], [EQ-REACH-TIME-001], [EQ-REACH-CELL-001], [EQ-REACH-CELL-002].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.dynamics.reachability import (
    HeldInput,
    SafeRegion,
    Verdict,
    arrival_times,
    safe_region,
)
from uncertis.dynamics.reachability._cells import Grid, HeldFlow, Rules, _grown
from uncertis.dynamics.reachability._decisions import Decisions
from uncertis.numerics import admath
from uncertis.numerics.linalg import matrix_exponential

State = Sequence[float]
Field = Callable[[Any, Any], Sequence[Any]]


def braking(x: Any, u: Any) -> tuple[Any, Any]:
    """Return speed and acceleration of a cart with the acceleration as input."""
    return x[1], u


def stops(x: State, brake: float) -> bool:
    """Return whether a cart between two walls at one and minus one can still stop."""
    way = x[1] * abs(x[1]) / (2.0 * brake)
    return x[0] + way <= 1.0 if x[1] > 0.0 else x[0] + way >= -1.0


def corners(box: Sequence[tuple[float, float]]) -> list[tuple[float, ...]]:
    """Return points close to all corners of a box, and its middle."""
    share = 1e-9
    sides = [(a + share * (b - a), b - share * (b - a)) for a, b in box]
    return [*itertools.product(*sides), tuple(0.5 * (a + b) for a, b in box)]


def follow(
    field: Field, x: State, u: Any, time: float, force: State, steps: int = 40
) -> tuple[list[float], list[list[float]]]:
    """Return the state after some time with a constant force, and the way."""
    h = time / steps
    state, way = list(x), [list(x)]
    for _ in range(steps):
        rows = []
        for share in (0.0, 0.5, 0.5, 1.0):
            at = [
                a + share * h * b
                for a, b in zip(state, rows[-1] if rows else state, strict=True)
            ]
            rows.append([a + b for a, b in zip(field(at, u), force, strict=True)])
        state = [
            a + h / 6.0 * (p + 2.0 * q + 2.0 * r + s)
            for a, p, q, r, s in zip(state, *rows, strict=True)
        ]
        way.append(state)
    return state, way


class KnownRegionTests(unittest.TestCase):
    """The answer for every cell agrees with a formula for the exact region."""

    def check(
        self, region: SafeRegion, inside: Callable[[State], bool], undecided: float
    ) -> None:
        """Compare all cells with the formula and bound the share without an answer."""
        for box in region.boxes(Verdict.SAFE):
            self.assertTrue(all(map(inside, corners(box))), f"safe: {box}")
        for box in region.boxes(Verdict.UNSAFE):
            self.assertFalse(any(map(inside, corners(box))), f"lost: {box}")
        total = region.cells ** len(region.limits)
        self.assertLess(region.undecided / total, undecided)
        self.assertGreater(region.safe, 0)
        self.assertGreater(region.lost, 0)

    def test_a_cart_between_two_walls(self) -> None:
        """Braking distance ``v^2/2`` with an acceleration of one."""
        region = safe_region(
            braking, [(-1, 1), (-1.5, 1.5)], [-1.0, 0.0, 1.0], 0.2, cells=64
        )
        self.check(region, lambda x: stops(x, 1.0), 0.05)
        exact = 2.0 * (2.0 * 1.5 - 1.5**3 / 6.0)
        low, high = region.volume
        self.assertLess(low, exact)
        self.assertGreater(high, exact)

    def test_an_unknown_push_shortens_the_brake(self) -> None:
        """A force of 0.4 against a brake of one leaves 0.6."""
        region = safe_region(
            braking,
            [(-1, 1), (-1.5, 1.5)],
            [-1.0, 0.0, 1.0],
            0.1,
            forces=[0.0, 0.4],
            cells=64,
        )
        self.check(region, lambda x: stops(x, 0.6), 0.15)

    def test_a_car_beside_two_walls(self) -> None:
        """Speed one, turning rate one: the turn needs ``1 - |cos|`` of a metre."""

        def inside(x: State) -> bool:
            """Return whether the car can turn away in one of two directions."""
            room = abs(math.cos(x[1]))
            return x[0] <= room if x[1] > 0.0 else x[0] >= -room

        region = safe_region(
            lambda x, u: (admath.sin(x[1]), u),
            [(-1, 1), (-math.pi, math.pi)],
            [-1.0, 1.0],
            0.2,
            wraps=[1],
            cells=64,
        )
        self.check(region, inside, 0.16)

    def test_a_pendulum_with_a_weak_motor(self) -> None:
        """Close to the top ``x + v`` must stay below the torque that is left."""
        region = safe_region(
            lambda x, u: (x[1], x[0] + u),
            [(-1, 1), (-1, 1)],
            [-0.6, 0.6],
            0.1,
            forces=[0.0, 0.1],
            cells=64,
        )
        self.check(region, lambda x: abs(x[0] + x[1]) <= 0.5, 0.2)

    def test_a_store_that_grows_by_itself(self) -> None:
        """A stock with interest and a withdrawal that changes slowly."""
        rate = 0.5

        def inside(x: State) -> bool:
            """Return whether the stock stays between zero and two."""
            stock, out = x
            low = out - rate + rate * math.exp(-out / rate)
            high = out + rate - rate * math.exp((out - 2.0) / rate)
            return low <= stock <= (high if out < 2.0 else 2.0)

        region = safe_region(
            lambda x, u: (x[0] - x[1], u),
            [(0, 2), (0, 3)],
            [-rate, 0.0, rate],
            0.1,
            cells=64,
        )
        self.check(region, inside, 0.2)

    def test_the_brake_as_a_third_state(self) -> None:
        """A state that never changes keeps its cell."""
        region = safe_region(
            lambda x, u: (x[1], u * x[2], 0.0 * x[0]),
            [(-1, 1), (-1.5, 1.5), (0.5, 1.5)],
            [-1.0, 1.0],
            0.2,
            cells=16,
        )
        self.check(region, lambda x: stops(x, x[2]), 0.35)

    def test_a_basin_of_attraction(self) -> None:
        """Without inputs the answer is the largest invariant set."""
        region = safe_region(
            lambda x, _: (x[0] ** 3 - x[0],), [(-2, 2)], [None], 0.2, cells=256
        )
        self.check(region, lambda x: abs(x[0]) <= 1.0, 0.15)

    def test_everything_or_nothing(self) -> None:
        """A drift leaves every cell, and a system at rest none."""
        box = [(-1.0, 1.0), (0.0, 1.0)]
        drift = safe_region(
            lambda x, u: (0.0 * x[0] + 1.0, u), box, [0.0], 0.5, cells=16
        )
        self.assertEqual((drift.safe, drift.undecided), (0, 0))
        rest = safe_region(lambda x, u: (0.0 * x[0], u), box, [0.0], 0.5, cells=16)
        self.assertEqual((rest.lost, rest.undecided), (0, 0))

    def test_a_region_to_keep_out_of(self) -> None:
        """A function that must stay negative acts like a nearer wall."""
        region = safe_region(
            braking,
            [(-1, 1), (-1.5, 1.5)],
            [-1.0, 0.0, 1.0],
            0.2,
            keep_out=[lambda x: x[0] * 1.0 - 0.5],
            cells=64,
        )

        def inside(x: State) -> bool:
            """Return whether the cart stops before 0.5."""
            return stops(x, 1.0) and x[0] + max(x[1], 0.0) ** 2 / 2.0 < 0.5

        self.check(region, inside, 0.08)


class SupervisorTests(unittest.TestCase):
    """The inputs of a safe region keep the limits in simulations."""

    def test_random_forces_do_not_break_a_limit(self) -> None:
        """Every allowed input is followed with forces that change in every period."""
        limits = [(-1.0, 1.0), (-1.0, 1.0)]

        def field(x: Any, u: Any) -> tuple[Any, Any]:
            """Return the rates of a pendulum at the top with friction."""
            return x[1], admath.sin(x[0]) - 0.1 * x[1] + u

        region = safe_region(
            field, limits, [-0.6, 0.0, 0.6], 0.1, forces=[0.0, 0.1], cells=64
        )
        rng = random.Random(5)
        runs = 0
        while runs < 12:
            state = [rng.uniform(a, b) for a, b in limits]
            if region.verdict(state) is not Verdict.SAFE:
                continue
            runs += 1
            for _ in range(25):
                choices = region.allowed(state)
                self.assertTrue(choices, state)
                choice = rng.choice(choices)
                parts = round(choice.duration / 0.1)
                for _ in range(parts):
                    force = (0.0, rng.choice([-0.1, 0.1, rng.uniform(-0.1, 0.1)]))
                    state, way = follow(field, state, choice.value, 0.1, force, 10)
                    for point in way:
                        for x, (a, b) in zip(point, limits, strict=True):
                            self.assertTrue(a <= x <= b, point)

    def test_allowed_inputs_end_in_safe_states(self) -> None:
        """The largest pushes of both signs lead from safe states to safe ones."""
        region = safe_region(
            braking,
            [(-1, 1), (-1.5, 1.5)],
            [-1.0, 0.0, 1.0],
            0.2,
            forces=[0.0, 0.4],
            cells=64,
        )
        rng = random.Random(6)
        tried = 0
        while tried < 150:
            state = [rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.2)]
            if region.verdict(state) is not Verdict.SAFE:
                continue
            tried += 1
            for choice in region.allowed(state):
                for push in (-0.4, 0.4):
                    end, _ = follow(
                        braking, state, choice.value, choice.duration, (0.0, push), 1
                    )
                    self.assertIs(region.verdict(end), Verdict.SAFE, (state, choice))

    def test_a_wrong_input_is_not_allowed(self) -> None:
        """Close to the wall only the brake is left."""
        region = safe_region(
            braking, [(-1, 1), (-1.5, 1.5)], [-1.0, 0.0, 1.0], 0.2, cells=64
        )
        values = {choice.value for choice in region.allowed([0.4, 0.95])}
        self.assertEqual(values, {-1.0})
        self.assertEqual(region.allowed([0.99, 1.4]), ())
        self.assertEqual(region.allowed([3.0, 0.0]), ())
        self.assertIs(region.verdict([3.0, 0.0]), Verdict.UNSAFE)
        self.assertIs(region.verdict([0.0, 0.0]), Verdict.SAFE)
        self.assertIsInstance(region.allowed([0.0, 0.0])[0], HeldInput)

    def test_angles_continue_after_a_turn(self) -> None:
        """A state and the same state one turn later get the same answer."""
        region = safe_region(
            lambda x, u: (admath.sin(x[1]), u),
            [(-1, 1), (-math.pi, math.pi)],
            [-1.0, 1.0],
            0.2,
            wraps=[1],
            cells=32,
        )
        for angle in (0.3, 2.9, -3.1):
            here = region.verdict([0.2, angle])
            self.assertIs(region.verdict([0.2, angle + math.tau]), here)
        self.assertTrue(region.allowed([0.0, math.pi - 1e-3]))


class ArrivalTests(unittest.TestCase):
    """The least time lies between its two bounds."""

    def test_a_cart_that_shall_rest(self) -> None:
        """The exact time follows from one change of the input."""
        target = [(-0.125, 0.125), (-0.1875, 0.1875)]
        times = arrival_times(
            braking, [(-1, 1), (-1.5, 1.5)], target, [-1.0, 0.0, 1.0], 0.1, cells=64
        )

        def between(a: State, b: State) -> float:
            """Return the least time between two states without limits."""
            best = math.inf
            for s in (1.0, -1.0):
                square = s * (b[0] - a[0]) + 0.5 * (a[1] ** 2 + b[1] ** 2)
                for speed in (
                    math.sqrt(max(square, 0.0)),
                    -math.sqrt(max(square, 0.0)),
                ):
                    first, second = s * (speed - a[1]), s * (speed - b[1])
                    if square >= 0.0 and min(first, second) >= -1e-12:
                        best = min(best, first + second)
            return best

        edge = [
            point
            for k in range(101)
            for point in (
                (-0.125 + 0.0025 * k, -0.1875),
                (-0.125 + 0.0025 * k, 0.1875),
                (-0.125, -0.1875 + 0.00375 * k),
                (0.125, -0.1875 + 0.00375 * k),
            )
        ]
        rng = random.Random(3)
        reached = 0
        for _ in range(60):
            state = (rng.uniform(-1, 1), rng.uniform(-1.5, 1.5))
            low, high = times.bounds(state)
            if not stops(state, 1.0):
                self.assertEqual(high, math.inf)
                continue
            if all(a <= x <= b for x, (a, b) in zip(state, target, strict=True)):
                self.assertEqual((low, high), (0.0, 0.0))
                continue
            exact = min(between(state, b) for b in edge)
            self.assertLessEqual(low, exact + 1e-9)
            # The exact way may pass a wall that the controller avoids.
            self.assertGreaterEqual(high, exact - 1e-3)
            reached += high < math.inf
        self.assertGreater(reached, 25)

    def test_the_inputs_arrive_in_time(self) -> None:
        """Following the inputs takes no longer than the upper bound."""
        target = [(0.5, 0.75), (0.5, 0.75)]

        def boat(x: Any, u: Any) -> tuple[Any, Any]:
            """Return the speed of a boat in a current."""
            return u[0] + 0.4 + 0.0 * x[0], u[1] + 0.2

        inputs = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
        times = arrival_times(boat, [(-1, 1), (-1, 1)], target, inputs, 0.1, cells=32)
        rng = random.Random(4)
        for _ in range(20):
            state = [rng.uniform(-1, 1), rng.uniform(-1, 1)]
            low, high = times.bounds(state)
            # With a speed of one along both axes together and the current, the farther
            # axis needs at least this time.
            exact = max(
                (0.5 - state[0]) / 1.4,
                (state[0] - 0.75) / 0.6,
                (0.5 - state[1]) / 1.2,
                (state[1] - 0.75) / 0.8,
                0.0,
            )
            self.assertLess(high, math.inf)
            self.assertGreaterEqual(high, exact - 1e-9)
            self.assertLessEqual(low, high)
            spent = 0.0
            while (choice := times.next_input(state)) is not None:
                state = follow(boat, state, choice.value, choice.duration, (0, 0), 1)[0]
                spent += choice.duration
                self.assertLess(spent, high + 1.0)
            self.assertLessEqual(spent, high * (1.0 + 1e-9))
            for x, (a, b) in zip(state, target, strict=True):
                self.assertTrue(a - 1e-9 <= x <= b + 1e-9)

    def test_a_target_against_the_current(self) -> None:
        """An infinite lower bound says that no controller arrives."""
        times = arrival_times(
            lambda x, u: (u + 1.5 + 0.0 * x[0], 0.0 * x[1]),
            [(-1, 1), (-1, 1)],
            [(-0.9, -0.5), (-1.0, 1.0)],
            [-1.0, 1.0],
            0.2,
            cells=16,
        )
        self.assertEqual(times.bounds([0.5, 0.0]), (math.inf, math.inf))
        self.assertIsNone(times.next_input([0.5, 0.0]))
        self.assertEqual(times.bounds([2.0, 0.0]), (math.inf, math.inf))
        self.assertLess(times.bounds([-0.99, 0.0])[1], 0.5)
        self.assertEqual(times.bounds([-0.7, 0.0]), (0.0, 0.0))
        self.assertIsNone(times.next_input([-0.7, 0.0]))

    def test_no_way_without_enough_force(self) -> None:
        """A push that is as strong as the motor keeps a state from the target."""
        times = arrival_times(
            lambda x, u: (u + 0.0 * x[0],),
            [(-1, 1)],
            [(0.5, 0.75)],
            [-1.0, 1.0],
            0.1,
            forces=[1.25],
            cells=32,
        )
        self.assertEqual(times.bounds([0.0]), (math.inf, math.inf))


class CellTests(unittest.TestCase):
    """The boxes of a cell contain all solutions that start in it."""

    @staticmethod
    def field(x: Any, u: Any) -> tuple[Any, Any]:
        """Return the rates of a pendulum with a torque and friction by the air."""
        return x[1], admath.sin(2.0 * x[0]) + u - 0.3 * x[1] * x[1]

    def decisions(self, **changes: Any) -> Decisions:
        """Return the pendulum with a few cells."""
        given: dict[str, Any] = {
            "forces": [0.0, 0.2],
            "keep_out": [],
            "wraps": [],
            "cells": 16,
            "holds": [1, 3],
        }
        return Decisions(
            self.field, [(-1.5, 1.5), (-2.0, 2.0)], [-0.5, 1.0], 0.1, **given | changes
        )

    def test_ends_and_ways(self) -> None:
        """Random starts, inputs and forces stay in the boxes of their cell."""
        task = self.decisions()
        rng = random.Random(8)
        grid = task.grid
        checked = 0
        for _ in range(40):
            start = [rng.uniform(a, b) for a, b in grid.limits]
            cell = grid.cell(grid.number(start))
            j = rng.randrange(2)
            motion = task.flows[j].motion(cell, grid.level)
            single = task.flows[j].motion_from(start)
            mixed = task.worst[rng.randrange(2)].motion(cell, grid.level)
            self.assertIsNotNone(motion)
            self.assertIsNotNone(single)
            self.assertIsNotNone(mixed)
            assert motion is not None
            assert single is not None
            state = start
            step = task.period / task.per_period
            for k in range(min(motion.steps, single.steps)):
                force = (0.0, rng.choice([-0.2, 0.2]))
                state, way = follow(self.field, state, task.inputs[j], step, force, 8)
                for known in (motion, single):
                    for x, (a, b) in zip(state, known.end(k), strict=True):
                        self.assertTrue(a <= x <= b)
                    for point in way:
                        for x, (a, b) in zip(point, known.during(k), strict=True):
                            self.assertTrue(a - 1e-12 <= x <= b + 1e-12)
                checked += 1
        self.assertGreater(checked, 80)

    def test_corners_of_large_cells(self) -> None:
        """The curved image of a cell stays in its box with all corners."""
        task = self.decisions(forces=None, cells=8, holds=[4])
        grid = task.grid
        step = task.period / task.per_period
        for number in range(0, grid.count, 5):
            motion = task.flows[1].motion(grid.cell(number), grid.level)
            assert motion is not None
            for corner in corners(grid.sides(grid.cell(number))):
                state = list(corner)
                for k in range(motion.steps):
                    state, way = follow(self.field, state, 1.0, step, (0.0, 0.0), 8)
                    for x, (a, b) in zip(state, motion.end(k), strict=True):
                        self.assertTrue(a <= x <= b, (number, k))
                    for point in way:
                        for x, (a, b) in zip(point, motion.during(k), strict=True):
                            self.assertTrue(a - 1e-12 <= x <= b + 1e-12, (number, k))

    def test_a_throw_turns_between_two_steps(self) -> None:
        """The highest point of a way lies above both ends of a step."""
        grid = Grid(((-1.0, 1.0), (-1.0, 1.0)), 5)
        flow = HeldFlow(
            lambda x: (x[1], 0.0 * x[0] - 1.0), grid, Rules(grid, []), 0.4, 1, None
        )
        motion = flow.motion_from([0.0, 0.2])
        assert motion is not None
        self.assertGreaterEqual(motion.during(0)[0][1], 0.02)
        self.assertLess(motion.end(0)[0][1], 0.001)

    def test_every_mixture_of_inputs(self) -> None:
        """Inputs that switch at random stay in the box of all mixtures."""
        task = self.decisions(forces=None)
        rng = random.Random(9)
        grid = task.grid
        for _ in range(30):
            start = [rng.uniform(a, b) for a, b in grid.limits]
            motion = task.worst[0].motion(grid.cell(grid.number(start)), grid.level)
            assert motion is not None
            state = start
            step = task.period / task.per_period
            for k in range(motion.steps):
                for _ in range(4):
                    u = rng.choice(task.inputs)
                    state, _way = follow(self.field, state, u, step / 4, (0.0, 0.0), 2)
                for x, (a, b) in zip(state, motion.end(k), strict=True):
                    self.assertTrue(a <= x <= b)

    def test_additions_grow_like_a_linear_system(self) -> None:
        """The series agrees with the exponential of a matrix."""
        rates = [[-2.0, 0.5], [0.0, 0.3]]
        found = _grown(rates, [0.1, 0.4], [0.2, 0.05], 0.5)
        assert found is not None
        big = matrix_exponential(
            [
                [0.5 * v for v in row]
                for row in ([-2.0, 0.5, 0.1], [0.0, 0.3, 0.4], [0.0, 0.0, 0.0])
            ]
        )
        exact = [
            math.fsum(a * b for a, b in zip(row, (0.2, 0.05, 1.0), strict=True))
            for row in big[:2]
        ]
        for value, right in zip(found, exact, strict=True):
            self.assertGreaterEqual(value, right * (1.0 - 1e-15))
            # The term for the additions leaves the falling factor out.
            self.assertLess(value, 1.7 * right)
        still = _grown([[0.3]], [0.4], [0.05], 0.5)
        assert still is not None
        right = 0.05 * math.exp(0.15) + 0.4 * math.expm1(0.15) / 0.3
        self.assertAlmostEqual(still[0], right, delta=1e-11)
        self.assertIsNone(_grown([[9.0]], [0.4], [0.05], 0.5))

    def test_numbers_of_cells(self) -> None:
        """Numbers and positions belong together, and boxes touch their cells."""
        grid = Grid(((-1.0, 1.0), (0.0, 4.0)), 3, frozenset({1}))
        for number in range(grid.count):
            cell = grid.cell(number)
            self.assertEqual(grid.number(grid.middle(cell)), number)
        self.assertEqual(grid.touched(((0.1, 0.2), (3.8, 4.2))), [39, 32])
        self.assertEqual(grid.touched(((1.5, 1.6), (0.1, 0.2))), [])
        self.assertEqual(len(grid.touched(((0.1, 0.2), (0.0, 40.0)))), 8)
        # Both neighbours of a line are touched.
        self.assertEqual(grid.touched(((0.0, 0.0), (0.1, 0.2))), [24, 32])
        self.assertEqual(grid.place([0.0, 9.0]), (0.0, 1.0))
        self.assertIsNone(grid.place([1.1, 0.0]))

    def test_a_field_without_values(self) -> None:
        """Where the equations do not exist nothing is proved."""
        grid = Grid(((-1.0, 1.0),), 3)
        flow = HeldFlow(lambda x: (1.0 / x[0],), grid, Rules(grid, []), 0.1, 2, None)
        self.assertIsNone(flow.motion((4,), 3))
        self.assertIsNotNone(flow.motion((7,), 3))
        region = safe_region(
            lambda x, u: (u * admath.sqrt(x[0]),), [(-1, 1)], [-1.0, 0.5], 0.1, cells=64
        )
        self.assertIs(region.verdict([-0.5]), Verdict.UNDECIDED)
        self.assertIs(region.verdict([0.5]), Verdict.SAFE)


class ArgumentTests(unittest.TestCase):
    """Wrong arguments are refused."""

    def test_refusals(self) -> None:
        """Every argument is checked."""
        good: dict[str, Any] = {
            "limits": [(-1.0, 1.0), (-1.0, 1.0)],
            "inputs": [-1.0, 1.0],
            "period": 0.1,
            "cells": 16,
        }
        wrong: list[dict[str, Any]] = [
            {"limits": [(-1.0, 1.0), (1.0, 1.0)]},
            {"limits": [(-1.0, 1.0), (0.0, math.inf)]},
            {"limits": [(1e14, 1e14 + 1.0), (-1.0, 1.0)]},
            {"inputs": []},
            {"period": 0.0},
            {"cells": 20},
            {"cells": 4},
            {"cells": 1 << 14},
            {"holds": []},
            {"holds": [0]},
            {"forces": [0.1]},
            {"forces": [0.1, -0.1]},
            {"wraps": [2]},
        ]
        for change in wrong:
            with self.subTest(change=change), self.assertRaises(ValueError):
                safe_region(braking, **{**good, **change})
        for target in ([(0.0, 1.0)], [(0.0, 1.0), (1.0, 0.0)]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                arrival_times(braking, target=target, **good)


if __name__ == "__main__":
    unittest.main()
