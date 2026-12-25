"""Tests of reachable, controllable and invariant sets, and of safety proofs."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.dynamics.reachability import (
    Verdict,
    controllable_sets,
    disturbed_tube,
    forward_sets,
    largest_invariant_region,
    smallest_invariant_set,
    verify_safety,
    worst_case_output,
)
from uncertis.numerics import admath
from uncertis.numerics.sets import ConstrainedZonotope, HalfSpaces, Relation
from uncertis.numerics.verified import verified_solve

Rows = list[list[float]]


def applied(matrix: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    """Return ``M x``."""
    return [math.fsum(a * v for a, v in zip(row, x, strict=True)) for row in matrix]


def turned(matrix: Sequence[Sequence[float]]) -> Rows:
    """Return the transposed matrix."""
    return [list(row) for row in zip(*matrix, strict=True)]


def stable(rng: random.Random, n: int) -> Rows:
    """Return a matrix with a norm below one in random coordinates."""
    skew = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    size = max(math.fsum(map(abs, row)) for row in skew)
    base = [[0.8 * v / size for v in row] for row in skew]
    # A triangular change of coordinates makes the usual norm larger than one.
    for i in range(n - 1):
        base[i][i + 1] += 0.7
        base[i + 1][i] = 0.0 if i % 2 else base[i + 1][i]
    return base


def step_with_constant_force(
    matrix: Sequence[Sequence[float]],
    effect: Sequence[Sequence[float]],
    x: Sequence[float],
    w: Sequence[float],
    h: float,
) -> list[float]:
    """Return the state after a short step, from the series of the solution."""
    push = [math.fsum(b * v for b, v in zip(row, w, strict=True)) for row in effect]
    term = [
        h * (math.fsum(a * v for a, v in zip(row, x, strict=True)) + p)
        for row, p in zip(matrix, push, strict=True)
    ]
    total = [v + t for v, t in zip(x, term, strict=True)]
    for j in range(2, 8):
        term = [
            h / j * math.fsum(a * v for a, v in zip(row, term, strict=True))
            for row in matrix
        ]
        total = [v + t for v, t in zip(total, term, strict=True)]
    return total


class LinearSetTests(unittest.TestCase):
    """Sets of a linear system in discrete time."""

    CLOSED = ((0.8, 0.4), (-0.4, -0.2))

    def test_forward_sets(self) -> None:
        """The set after ``k`` steps is a sum of images."""
        start = ConstrainedZonotope.from_box([(0.0, 1.0), (-1.0, 0.5)])
        noise = ConstrainedZonotope.from_box([(-0.1, 0.1), (0.0, 0.05)])
        sets = forward_sets(self.CLOSED, start, 6, disturbance=noise)
        d = [0.6, -1.1]
        total, back = 0.0, d
        for k, found in enumerate(sets):
            exact = total + max(
                sum(a * b for a, b in zip(back, p, strict=True))
                for p in ((0.0, -1.0), (0.0, 0.5), (1.0, -1.0), (1.0, 0.5))
            )
            self.assertAlmostEqual(found.support(d), exact, delta=1e-12, msg=f"{k}")
            total += 0.1 * abs(back[0]) + max(0.0, 0.05 * back[1])
            back = applied(turned(self.CLOSED), back)
        small = forward_sets(self.CLOSED, start, 6, disturbance=noise, generators=4)
        self.assertIs(small[-1].relation, Relation.OUTER)
        self.assertIs(sets[-1].relation, Relation.EXACT)
        self.assertGreaterEqual(small[-1].support(d), sets[-1].support(d) - 1e-12)

    def test_states_that_need_large_inputs_are_decided(self) -> None:
        """Near the border of a set with many conditions there still is a proof."""
        rng = random.Random(3)
        matrix = [[0.9, 0.4, 0.1], [-0.3, 0.8, 0.5], [0.2, -0.4, 1.1]]
        effect = [[0.3, 0.0], [0.5, -0.4], [0.1, 0.7]]
        found = controllable_sets(
            matrix,
            effect,
            controls=ConstrainedZonotope.from_box([(-1.0, 1.0)] * 2),
            target=ConstrainedZonotope.from_box([(-1.0, 1.0)] * 3),
            steps=4,
            limits=ConstrainedZonotope.from_box([(-3.0, 3.0)] * 3),
        ).sets[4]
        self.assertGreaterEqual(len(found.levels), 12)
        for _ in range(30):
            # Backwards from a corner of the target with nearly the largest inputs.
            x = [0.96 * rng.choice((-1.0, 1.0)) for _ in range(3)]
            for _ in range(4):
                u = [0.96 * rng.choice((-1.0, 1.0)) for _ in range(2)]
                right = [
                    v - math.fsum(b * w for b, w in zip(row, u, strict=True))
                    for v, row in zip(x, effect, strict=True)
                ]
                x = [v.midpoint for v in verified_solve(matrix, right)]
                if max(map(abs, x)) > 2.99:
                    break
            else:
                self.assertIs(found.contains(x), True)

    def test_limits_shrink_the_sets(self) -> None:
        """States that a measurement excludes are cut off."""
        start = ConstrainedZonotope.from_box([(-1.0, 1.0)] * 2)
        band = ConstrainedZonotope.from_box([(-0.2, 0.1), (-5.0, 5.0)])
        found = forward_sets(self.CLOSED, start, 1, limits=band)[1]
        self.assertAlmostEqual(found.support([1.0, 0.0]), 0.1, delta=1e-9)
        # The second state ``-0.4 a - 0.2 b`` is minus one half of the first one.
        self.assertAlmostEqual(found.support([0.0, 1.0]), 0.1, delta=1e-9)

    def test_controllable_sets_and_inputs(self) -> None:
        """The inputs lead into the target, and the count of steps is the least one."""
        matrix, effect = [[1.0, 1.0], [0.0, 1.0]], [[0.5], [1.0]]
        target = ConstrainedZonotope.from_box([(-0.2, 0.2)] * 2)
        found = controllable_sets(
            matrix,
            effect,
            ConstrainedZonotope.from_box([(-1.0, 1.0)]),
            target,
            8,
            ConstrainedZonotope.from_box([(-20.0, 20.0), (-4.0, 4.0)]),
        )
        x = [6.0, 0.5]
        inside = [s.contains(x) for s in found.sets]
        need = inside.index(True)
        self.assertEqual(need, 6)
        self.assertEqual(inside, [False] * 6 + [True] * 3)
        # One full push from the edge of the target.
        self.assertAlmostEqual(found.sets[1].support([1.0, 0.0]), 0.9, delta=1e-9)
        for k in range(need, 0, -1):
            u = found.control(x, k)
            self.assertLessEqual(abs(u[0]), 1.0 + 1e-9)
            x = [x[0] + x[1] + 0.5 * u[0], x[1] + u[0]]
        self.assertTrue(target.contains(x))
        with self.assertRaises(ValueError):
            found.control([15.0, 3.0], 3)
        with self.assertRaises(ValueError):
            found.control([0.0, 0.0], 9)


class InvariantTests(unittest.TestCase):
    """Sets that a disturbed system never leaves."""

    def test_smallest_set_against_the_series(self) -> None:
        """The set lies between the sum of all images and this sum plus the excess."""
        rng = random.Random(5)
        for trial in range(12):
            n = 1 + trial % 4
            a = stable(rng, n)
            center = tuple(rng.gauss(0.0, 0.2) for _ in range(n))
            columns = tuple(
                tuple(rng.gauss(0.0, 1.0) for _ in range(n))
                for _ in range(rng.randint(1, n))
            )
            noise = ConstrainedZonotope(center, columns)
            found = smallest_invariant_set(a, noise, tolerance=0.01)
            for _ in range(3):
                d = [rng.gauss(0.0, 1.0) for _ in range(n)]
                exact, back = 0.0, d
                for _ in range(600):
                    exact += math.fsum(p * q for p, q in zip(back, center, strict=True))
                    exact += math.fsum(
                        abs(math.fsum(p * q for p, q in zip(back, g, strict=True)))
                        for g in columns
                    )
                    back = applied(turned(a), back)
                value = found.region.support(d)
                self.assertGreaterEqual(value, exact - 1e-10)
                self.assertLessEqual(value, exact + found.excess(d) + 1e-10)
                # One more step does not leave the set.
                after = found.region.support(applied(turned(a), d)) + noise.support(d)
                self.assertLessEqual(after, value * (1.0 + 1e-12) + 1e-12)

    def test_unstable_systems_are_refused(self) -> None:
        """There is no bounded invariant set."""
        noise = ConstrainedZonotope.from_box([(-1.0, 1.0)])
        with self.assertRaises(ValueError):
            smallest_invariant_set([[1.0]], noise)
        with self.assertRaises(ArithmeticError):
            smallest_invariant_set([[0.99]], noise, tolerance=1e-9, max_steps=10)

    def test_largest_region(self) -> None:
        """Points are classified as by following the worst disturbance."""
        a = [[1.0, 0.5], [-0.4, 0.6]]
        box = [(-5.0, 5.0), (-2.0, 2.0)]
        limits = HalfSpaces(((0.4, 1.2), (-0.4, -1.2)), (1.5, 1.5))
        noise = ConstrainedZonotope.from_box([(-0.1, 0.1)] * 2)
        found = largest_invariant_region(a, box, limits=limits, disturbance=noise)
        self.assertGreater(found.steps, 1)
        rows = [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.4, 1.2],
            [-0.4, -1.2],
        ]
        ends = [5.0, 5.0, 2.0, 2.0, 1.5, 1.5]

        def kept(x: Sequence[float]) -> float:
            """Return the smallest room over sixty steps with the worst disturbances."""
            room = math.inf
            for h, k in zip(rows, ends, strict=True):
                back, lost = h, 0.0
                for _ in range(60):
                    value = sum(p * q for p, q in zip(back, x, strict=True))
                    room = min(room, k - lost - value)
                    lost += 0.1 * (abs(back[0]) + abs(back[1]))
                    back = applied(turned(a), back)
            return room

        rng = random.Random(7)
        seen = {True: 0, False: 0}
        for _ in range(500):
            x = [rng.uniform(-5.0, 5.0), rng.uniform(-2.0, 2.0)]
            room = kept(x)
            inside = all(
                sum(p * q for p, q in zip(h, x, strict=True)) <= k
                for h, k in zip(found.region.normals, found.region.levels, strict=True)
            )
            if abs(room) > 1e-6:
                self.assertIs(inside, room > 0.0)
                seen[inside] += 1
        self.assertGreater(min(seen.values()), 50)

    def test_no_region(self) -> None:
        """A disturbance that is too large leaves nothing."""
        noise = ConstrainedZonotope.from_box([(-1.0, 1.0)])
        with self.assertRaises(ValueError):
            largest_invariant_region([[0.5]], [(-1.0, 1.0)], disturbance=noise)
        with self.assertRaises(ArithmeticError):
            largest_invariant_region(
                [[1.0, 1.0], [0.0, 1.0]], [(-1.0, 1.0)] * 2, max_steps=20
            )


def pendulum(t, x):  # type: ignore[no-untyped-def]
    """Return the motion of a damped pendulum."""
    return (x[1], -admath.sin(x[0]) - 0.2 * x[1])


class WorstCaseTests(unittest.TestCase):
    """The largest output of linear systems in continuous time."""

    def test_closed_forms(self) -> None:
        """A first-order system and an oscillator with and without damping."""
        found = worst_case_output([[-0.7]], [[2.0]], [1.0], [0.3], 3.0)
        exact = 0.6 * -math.expm1(-2.1) / 0.7
        self.assertGreaterEqual(found.largest[-1], exact)
        self.assertLess(found.largest[-1] - exact, 1e-12)
        self.assertGreaterEqual(found.rounding, found.largest[-1] - exact)
        self.assertEqual(found.times[-1], 3.0)
        # Every half turn adds ``2/w^2``.
        w = 1.7
        push = [[0.0], [1.0]]
        free = [[0.0, 1.0], [-w * w, 0.0]]
        found = worst_case_output(free, push, [1.0, 0.0], [1.0], 5.0 * math.pi / w)
        self.assertAlmostEqual(found.largest[-1], 10.0 / w**2, delta=1e-11)
        damped = [[0.0, 1.0], [-w * w, -0.1 * w]]
        a, b = 0.05 * w, w * math.sqrt(1.0 - 0.05**2)
        exact = 1.0 / (w * w * math.tanh(0.5 * math.pi * a / b))
        found = worst_case_output(
            damped, push, [1.0, 0.0], [1.0], math.inf, tolerance=1e-9
        )
        self.assertEqual(found.times[-1], math.inf)
        self.assertGreaterEqual(found.peak, exact)
        self.assertLess(found.peak - exact, 1e-7)

    def test_forces_reach_the_bound(self) -> None:
        """The returned forces cause the largest value; others stay below."""
        rng = random.Random(8)
        n = 1.1e-3
        orbit = [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [3.0 * n * n, 0.0, 0.0, 2.0 * n],
            [0.0, 0.0, -2.0 * n, 0.0],
        ]
        thrust = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        sizes, span, steps = (1e-6, 2e-6), 5000.0, 4000
        goal = [0.3, 1.0, 0.0, 0.0]
        found = worst_case_output(orbit, thrust, goal, sizes, span)
        ends = []
        for worst in (True, False, False):
            x, h = [0.0] * 4, span / steps
            turns = [rng.uniform(1e-3, 1e-2) for _ in range(2)]
            for k in range(steps):
                w = found.forces(span - (k + 0.5) * h)
                if not worst:
                    w = tuple(
                        s * math.sin(t * k * h)
                        for s, t in zip(sizes, turns, strict=True)
                    )
                x = step_with_constant_force(orbit, thrust, x, w, h)
            ends.append(math.fsum(c * v for c, v in zip(goal, x, strict=True)))
        self.assertLess(ends[0], found.largest[-1])
        self.assertGreater(ends[0], found.largest[-1] * (1.0 - 1e-5))
        self.assertLess(max(ends[1:]), 0.9 * ends[0])

    def test_peak_between_the_ends(self) -> None:
        """With initial states and a constant part the largest value comes early."""
        system = [[0.0, 1.0], [-2.89, -0.17]]
        start = ConstrainedZonotope.from_box([(-1.0, 0.2), (-3.0, 3.0)])
        given = {
            "initial": start,
            "constant": [0.0, 0.4],
        }
        push = [[0.0], [1.0]]
        whole = worst_case_output(system, push, [1.0, 0.0], [0.2], 12.0, **given)
        values = [
            worst_case_output(system, push, [1.0, 0.0], [0.2], 0.1 * k, **given)
            for k in range(1, 24)
        ]
        highest = max(v.largest[-1] for v in values)
        self.assertGreater(whole.peak, highest)
        self.assertLess(whole.peak, highest * (1.0 + 3e-3))
        self.assertLess(values[-1].largest[-1], highest)
        self.assertGreater(whole.peak, whole.largest[-1] * 1.05)

    def test_refusals(self) -> None:
        """Unstable systems need an end, and all shapes have to fit."""
        one = [[1.0]]
        with self.assertRaisesRegex(ValueError, "stable"):
            worst_case_output(one, one, [1.0], [1.0], math.inf)
        for arguments in (
            ([[1.0, 0.0]], one, [1.0], [1.0], 1.0),
            (one, one, [1.0, 2.0], [1.0], 1.0),
            (one, one, [1.0], [-1.0], 1.0),
            (one, one, [1.0], [1.0], 0.0),
        ):
            with self.assertRaises(ValueError):
                worst_case_output(*arguments)
        with self.assertRaises(ArithmeticError):
            worst_case_output([[-1.0]], one, [1.0], [1.0], 1e6, max_steps=10)
        with self.assertRaises(ValueError):
            worst_case_output(one, one, [1.0], [1.0], 1.0).forces(1.5)


class NonlinearTests(unittest.TestCase):
    """Proofs for nonlinear systems."""

    START = ((0.5, 0.7), (0.2, 0.4))

    def test_safe_and_unsafe_limits(self) -> None:
        """The largest angle of the worst start separates both answers."""
        # The start with the most energy reaches the largest angle.
        x, h, largest = [0.7, 0.4], 1e-3, 0.0
        for _ in range(3000):
            k1 = pendulum(0.0, x)
            k2 = pendulum(0.0, [v + 0.5 * h * k for v, k in zip(x, k1, strict=True)])
            k3 = pendulum(0.0, [v + 0.5 * h * k for v, k in zip(x, k2, strict=True)])
            k4 = pendulum(0.0, [v + h * k for v, k in zip(x, k3, strict=True)])
            x = [
                v + h * (p + 2.0 * q + 2.0 * r + s) / 6.0
                for v, p, q, r, s in zip(x, k1, k2, k3, k4, strict=True)
            ]
            largest = max(largest, x[0])
        safe = verify_safety(
            pendulum, self.START, [lambda x: x[0] - largest - 0.01], 6.0
        )
        self.assertIs(safe.verdict, Verdict.SAFE)
        self.assertEqual(len(safe.tube), safe.parts - (safe.parts - 1) // 2)
        unsafe = verify_safety(
            pendulum, self.START, [lambda x: x[0] - largest + 0.03], 6.0
        )
        self.assertIs(unsafe.verdict, Verdict.UNSAFE)
        assert unsafe.witness is not None and unsafe.entered is not None
        self.assertTrue(
            all(
                a <= v <= b
                for v, (a, b) in zip(unsafe.witness, self.START, strict=True)
            )
        )
        near = verify_safety(
            pendulum, self.START, [lambda x: x[0] - largest + 1e-7], 6.0, max_parts=9
        )
        self.assertIs(near.verdict, Verdict.UNDECIDED)
        self.assertTrue(near.undecided)

    def test_region_with_two_conditions(self) -> None:
        """All conditions have to hold at once."""
        # The pendulum never has a large angle and a large rate at the same time.
        found = verify_safety(
            pendulum, self.START, [lambda x: x[0] - 0.5, lambda x: x[1] - 0.6], 6.0
        )
        self.assertIs(found.verdict, Verdict.SAFE)

    def test_corner_near_a_circle(self) -> None:
        """A path that passes a corner closely is told from one that cuts it."""

        def circle(t, x):  # type: ignore[no-untyped-def]
            """Return the speed on a circle."""
            return (-x[1], x[0])

        start = ((1.0, 1.0), (0.0, 0.0))
        for corner, expected in ((0.7, Verdict.UNSAFE), (0.7072, None)):
            found = verify_safety(
                circle,
                start,
                [
                    lambda x, corner=corner: x[0] - corner,
                    lambda x, corner=corner: x[1] - corner,
                ],
                1.5,
            )
            if expected is None:
                # At every time one of the conditions holds, but never both.
                self.assertIsNot(found.verdict, Verdict.UNSAFE)
            else:
                self.assertIs(found.verdict, expected)
                assert found.entered is not None
                self.assertAlmostEqual(found.entered, math.pi / 4.0, delta=0.011)

    def test_disturbed_solutions_stay_in_the_tube(self) -> None:
        """Random and resonant forces do not lead out of the boxes."""
        force = 0.05
        tube = disturbed_tube(pendulum, self.START, 5.0, [0.0, force])
        rng = random.Random(9)
        h = 0.01
        for trial in range(40):
            x = [rng.uniform(*side) for side in self.START]
            w, place = force, 0
            for step in range(500):
                if trial % 2 == 0:
                    w = math.copysign(force, x[1])
                elif rng.random() < 0.03:
                    w = -w

                def moved(v: Sequence[float], w: float = w) -> list[float]:
                    """Return the motion with a constant force."""
                    rate = pendulum(0.0, v)
                    return [rate[0], rate[1] + w]

                k1 = moved(x)
                k2 = moved([v + 0.5 * h * k for v, k in zip(x, k1, strict=True)])
                k3 = moved([v + 0.5 * h * k for v, k in zip(x, k2, strict=True)])
                k4 = moved([v + h * k for v, k in zip(x, k3, strict=True)])
                x = [
                    v + h * (p + 2.0 * q + 2.0 * r + s) / 6.0
                    for v, p, q, r, s in zip(x, k1, k2, k3, k4, strict=True)
                ]
                time = (step + 1) * h
                while tube.segments[place][1] < time and place < len(tube.segments) - 1:
                    place += 1
                for v, side in zip(x, tube.segments[place][2], strict=True):
                    self.assertTrue(side.lo <= v <= side.hi)
            for v, side in zip(x, tube.final, strict=True):
                self.assertTrue(side.lo <= v <= side.hi)

    def test_tube_of_a_known_system(self) -> None:
        """``x' = -x + w`` ends at most ``w (1 - exp(-T))`` away."""
        tube = disturbed_tube(lambda t, x: (-x[0],), [(1.0, 1.0)], 2.0, [0.3])
        exact = 0.3 * (1.0 - math.exp(-2.0))
        self.assertGreaterEqual(tube.deviation, exact)
        self.assertAlmostEqual(tube.deviation, exact, delta=1e-6)
        self.assertGreaterEqual(tube.final[0].hi, math.exp(-2.0) + exact)

    def test_refusals(self) -> None:
        """Arguments are checked."""
        with self.assertRaises(ValueError):
            verify_safety(pendulum, self.START, [], 1.0)
        with self.assertRaises(ValueError):
            disturbed_tube(pendulum, self.START, 1.0, [0.1])
        with self.assertRaises(ValueError):
            disturbed_tube(
                pendulum, self.START, 1.0, [0.1, 0.1], weight=[[1.0, 0.0], [0.0, -1.0]]
            )


if __name__ == "__main__":
    unittest.main()
