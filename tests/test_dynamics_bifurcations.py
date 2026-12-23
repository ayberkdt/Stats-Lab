"""Tests of continuation, equilibria and normal forms (ADR-0620).

The special points of the test problems are known in closed form. The
coefficient of the Hopf normal form is compared with an analytic value and,
independently, with the growth of the periodic orbits of the full equations.
"""

from __future__ import annotations

import math
import unittest

from uncertis.dynamics import (
    ContinuationError,
    continue_equilibria,
    find_equilibrium,
    fold_coefficient,
    hopf_coefficient,
    orbit_from_hopf,
    trace_curve,
)
from uncertis.numerics import TaylorFlow, admath


class Curves(unittest.TestCase):
    """Curves of solutions with located events."""

    def test_closed_curve(self) -> None:
        """An ellipse is followed all the way around."""

        def ellipse(u):
            return [u[0] ** 2 + 4 * u[1] ** 2 - 1], [[2 * u[0], 8 * u[1]]]

        curve = trace_curve(
            ellipse,
            [1.02, 0.0],
            direction=[0.0, 1.0],
            max_step=0.05,
            tests={"top": lambda p: p.tangent[1], "axis": lambda p: p.point[1]},
            stop=lambda p: p.arc_length > 4.7,
        )
        for point in curve.points:
            residual = ellipse(point.point)[0][0]
            self.assertLess(abs(residual), 1e-13)
        tops = [e.location.point for e in curve.events if e.kind == "top"]
        self.assertAlmostEqual(tops[0][1], 0.5, delta=1e-12)
        self.assertAlmostEqual(tops[1][1], -0.5, delta=1e-12)
        axis = [e.location for e in curve.events if e.kind == "axis"]
        self.assertAlmostEqual(axis[0].point[0], -1.0, delta=1e-12)
        # The arc length is the sum of straight steps, a little less than half
        # of the circumference 4.8442 of the ellipse.
        self.assertAlmostEqual(axis[0].arc_length, 2.4221, delta=5e-3)

    def test_crossing_lines(self) -> None:
        """A branch point is found with the direction of the other line."""

        def lines(u):
            a, b = u[0] - u[1], u[0] + 2 * u[1]
            return [a * b], [[a + b, -b + 2 * a]]

        curve = trace_curve(
            lines, [-1.0, -1.0], step=0.1, stop=lambda p: p.point[1] > 1
        )
        (event,) = curve.events
        self.assertEqual(event.kind, "branch")
        self.assertLess(max(map(abs, event.location.point)), 1e-8)
        other = event.other_direction
        # Normal to (1, 1); the second line has the direction (2, -1).
        self.assertAlmostEqual(other[0] + other[1], 0.0, delta=1e-6)
        second = trace_curve(
            lines, event.location.point, direction=other, step=0.1, max_points=6
        )
        x, y = second.points[-1].point
        self.assertAlmostEqual(x, -2 * y, delta=1e-10)

    def test_two_curves_that_nearly_cross(self) -> None:
        """A hyperbola with a gap of 0.01 turns the corner; the lines cross."""
        for gap, kinds in ((0.0, ["branch"]), (1e-4, ["turn"]), (1e-8, ["turn"])):

            def hyperbola(u, gap=gap):
                return [u[0] ** 2 - u[1] ** 2 - gap], [[2 * u[0], -2 * u[1]]]

            curve = trace_curve(
                hyperbola,
                [math.sqrt(1.0 + gap), -1.0],
                max_step=0.2,
                max_points=2000,
                tests={"turn": lambda p: p.point[1]} if gap else None,
                stop=lambda p: p.point[1] > 1.0,
            )
            with self.subTest(gap=gap):
                self.assertEqual([e.kind for e in curve.events], kinds)
                side = min(p.point[0] for p in curve.points)
                if gap:
                    self.assertGreaterEqual(side, math.sqrt(gap) * (1 - 1e-9))
                    place = curve.events[0].location.point[0]
                    self.assertAlmostEqual(place, math.sqrt(gap), delta=1e-10)
                else:
                    self.assertLess(side, -1.0)

    def test_two_events_within_a_step(self) -> None:
        """Both folds of ``p = x^3 - a x`` are found although they are close."""
        for a in (1e-2, 1e-4, 1e-6):
            curve = trace_curve(
                lambda u, a=a: (
                    [u[0] ** 3 - a * u[0] - u[1]],
                    [[3 * u[0] ** 2 - a, -1.0]],
                ),
                [-0.7, -0.343 + 0.7 * a],
                max_step=0.2,
                tests={"fold": lambda p: p.tangent[1]},
                stop=lambda p: p.point[0] > 0.7,
            )
            with self.subTest(a=a):
                self.assertEqual([e.kind for e in curve.events], ["fold", "fold"])
                for event, sign in zip(curve.events, (-1.0, 1.0), strict=True):
                    x = event.location.point[0]
                    self.assertAlmostEqual(x, sign * math.sqrt(a / 3.0), delta=1e-9)

    def test_two_branch_points_within_a_step(self) -> None:
        """The line ``x = 0`` meets the curve ``x^2 = p^2 - 1e-4`` twice."""

        def cubic(u):
            x, p = u
            g = p * p - 1e-4 - x * x
            return [x * g], [[g - 2 * x * x, 2 * x * p]]

        curve = trace_curve(
            cubic, [0.0, -0.95], max_step=0.2, stop=lambda p: p.point[1] > 0.9
        )
        self.assertEqual([e.kind for e in curve.events], ["branch", "branch"])
        for event, place in zip(curve.events, (-0.01, 0.01), strict=True):
            self.assertAlmostEqual(event.location.point[1], place, delta=1e-8)
            x, p = event.other_direction
            self.assertLess(abs(p), 1e-6 * abs(x))

    def test_a_step_that_ends_at_the_branch_point(self) -> None:
        """The points -1, -0.5, 0 would hit the crossing of the axes exactly."""
        for step in (0.25, 0.5, 1.0):
            curve = trace_curve(
                lambda u: ([u[0] * u[1]], [[u[1], u[0]]]),
                [0.0, -1.0],
                step=step,
                max_step=step,
                stop=lambda p: p.point[1] > 1.0,
            )
            with self.subTest(step=step):
                self.assertEqual([e.kind for e in curve.events], ["branch"])
                place = curve.events[0].location.point
                self.assertLess(max(map(abs, place)), 1e-12)
                self.assertGreater(curve.points[-1].point[1], 1.0)

    def test_branch_point_beside_a_strongly_bent_branch(self) -> None:
        """The place is right although corrections beside it find the other branch."""

        def pitchfork(u):
            x, y, p = u
            g = p + 0.3 * x - 0.1 * x * x - 4.0 * y * y
            return (
                [x - 0.5 * p - 0.2 * p * p, y * g],
                [
                    [1.0, 0.0, -0.5 - 0.4 * p],
                    [y * (0.3 - 0.2 * x), g - 8.0 * y * y, y],
                ],
            )

        curve = trace_curve(
            pitchfork,
            [-0.5 * 0.7 + 0.2 * 0.49, 0.0, -0.7],
            max_step=0.3,
            stop=lambda p: p.point[2] > 0.9,
        )
        (event,) = curve.events
        self.assertLess(max(map(abs, event.location.point)), 1e-10)

    def test_no_start(self) -> None:
        """A point without a curve near it is refused."""
        with self.assertRaises(ContinuationError):
            trace_curve(lambda u: ([u[0] ** 2 + 1], [[2 * u[0], 0.0]]), [0.5, 0.0])
        with self.assertRaises(ValueError):
            trace_curve(lambda u: ([u[0]], [[1.0, 0.0]]), [0.0, 0.0], direction=[0, 0])


class Equilibria(unittest.TestCase):
    """Branches with folds, branch points and Hopf points."""

    def test_folds_of_a_cubic(self) -> None:
        """``p + 3 x - x^3`` has folds at ``p = 2`` and ``p = -2``."""
        branch = continue_equilibria(
            lambda x, p: (p + 3 * x[0] - x[0] ** 3,),
            [-2.2],
            -4.0,
            parameter_range=(-5, 5),
        )
        self.assertEqual([b.kind for b in branch.bifurcations], ["fold", "fold"])
        for found, state, value, slope in zip(
            branch.bifurcations, (-1.0, 1.0), (2.0, -2.0), (3.0, -3.0), strict=True
        ):
            self.assertAlmostEqual(found.equilibrium.state[0], state, delta=1e-9)
            self.assertAlmostEqual(found.equilibrium.parameter, value, delta=1e-13)
            self.assertAlmostEqual(found.coefficient, slope, delta=1e-9)
        # The middle part of the branch is unstable.
        for point in branch.equilibria:
            self.assertEqual(point.stable, abs(point.state[0]) > 1.0)
            self.assertEqual(point.unstable, 0 if point.stable else 1)

    def test_poor_guess_does_not_move_the_parameter(self) -> None:
        """The branch starts at the parameter that was asked for."""

        def brusselator(x, b):
            rate = x[0] ** 2 * x[1]
            return (1.5 - (b + 1) * x[0] + rate, b * x[0] - rate)

        branch = continue_equilibria(
            brusselator, [1.5, 0.6], 2.0, parameter_range=(2.0, 4.0)
        )
        self.assertAlmostEqual(branch.equilibria[0].parameter, 2.0, delta=1e-12)
        self.assertAlmostEqual(branch.equilibria[0].state[1], 2.0 / 1.5, delta=1e-12)
        self.assertEqual([b.kind for b in branch.bifurcations], ["hopf"])
        # At a fold no equilibrium exists for the parameter itself nearby.
        fold = continue_equilibria(
            lambda x, p: (p + x[0] ** 2,),
            [0.1],
            1e-3,
            parameter_range=(-1.0, 1.0),
            direction=-1.0,
        )
        self.assertLess(fold.equilibria[-1].parameter, -1.0)

    def test_pitchfork_and_the_other_branch(self) -> None:
        """``p x - x^3`` branches at zero into ``x^2 = p``."""

        def field(x, p):
            return (p * x[0] - x[0] ** 3,)

        branch = continue_equilibria(field, [0.0], -1.0, parameter_range=(-1, 1))
        (point,) = branch.bifurcations
        self.assertEqual(point.kind, "branch")
        self.assertAlmostEqual(point.equilibrium.parameter, 0.0, delta=1e-12)
        for sign in (1, -1):
            other = continue_equilibria(
                field,
                point.equilibrium.state,
                point.equilibrium.parameter,
                parameter_range=(-1, 1),
                direction=[sign * v for v in point.other_direction],
            )
            last = other.equilibria[-1]
            self.assertAlmostEqual(last.state[0] ** 2, last.parameter, delta=1e-12)
            self.assertTrue(last.stable)

    def test_hopf_point_of_the_brusselator(self) -> None:
        """Place, frequency and coefficient have closed forms.

        For a unit eigenvector the coefficient is ``-(2 + a^2)/(2 a (1 + 2
        a^2))``; the familiar formula with ``1 + a^2`` belongs to another
        normalization.
        """
        for a in (0.7, 1.5):

            def field(x, b, a=a):
                rate = x[0] ** 2 * x[1]
                return (a - (b + 1) * x[0] + rate, b * x[0] - rate)

            branch = continue_equilibria(
                field, [a, 1.0 / a], 1.0, parameter_range=(0.5, 5)
            )
            (point,) = branch.bifurcations
            self.assertEqual(point.kind, "hopf")
            self.assertAlmostEqual(point.equilibrium.parameter, 1 + a * a, delta=1e-12)
            self.assertAlmostEqual(point.frequency, a, delta=1e-12)
            exact = -(2 + a * a) / (2 * a * (1 + 2 * a * a))
            self.assertAlmostEqual(point.coefficient, exact, delta=1e-12)

    def test_hopf_coefficient_predicts_the_orbits(self) -> None:
        """The amplitude of the full equations follows the normal form.

        With ``x = z q + c.c.`` the radius satisfies ``alpha' (b - b0) + w l1 r^2 =
        0`` and the prescribed distance is ``2 r |Re q|``.
        """
        a = 1.5

        def field(x, b):
            rate = x[0] ** 2 * x[1]
            return (a - (b + 1) * x[0] + rate, b * x[0] - rate)

        (point,) = continue_equilibria(
            field, [a, 1.0 / a], 2.0, parameter_range=(1, 6)
        ).bifurcations
        flow = TaylorFlow(lambda t, x, p: field(x, p[0]), 2, parameters=1)
        size = math.sqrt(sum(v.real**2 for v in point.vector))
        ratios = []
        for distance in (0.04, 0.02):
            orbit = orbit_from_hopf(flow, point, distance)
            radius = distance / (2 * size)
            predicted = -point.frequency * point.coefficient * radius**2 / 0.5
            shift = orbit.parameters[0] - point.equilibrium.parameter
            ratios.append(shift / predicted)
        # The quadratic terms move the centre of the orbit, so the error is of
        # first order in the distance.
        self.assertAlmostEqual(ratios[0], 1.0, delta=0.03)
        self.assertAlmostEqual(2 * ratios[1] - ratios[0], 1.0, delta=2e-3)

    def test_subcritical_hopf_point_of_the_lorenz_system(self) -> None:
        """The value of the parameter is ``470/19``; the orbits are unstable."""

        def field(x, r):
            return (
                10 * (x[1] - x[0]),
                x[0] * (r - x[2]) - x[1],
                x[0] * x[1] - 8 * x[2] / 3,
            )

        root = math.sqrt(8 / 3 * 19)
        branch = continue_equilibria(
            field, [root, root, 19.0], 20.0, parameter_range=(10, 30), max_step=1.0
        )
        (point,) = [b for b in branch.bifurcations if b.kind == "hopf"]
        self.assertAlmostEqual(point.equilibrium.parameter, 470 / 19, delta=1e-10)
        self.assertGreater(point.coefficient, 0.0)

    def test_neutral_saddle_is_not_a_hopf_point(self) -> None:
        """Real eigenvalues of opposite size are told apart."""
        branch = continue_equilibria(
            lambda x, p: (x[0], (p - 1) * x[1]),
            [0.0, 0.0],
            -1.0,
            parameter_range=(-1, 0.5),
        )
        self.assertEqual([b.kind for b in branch.bifurcations], ["neutral_saddle"])

    def test_normal_forms_with_known_coefficients(self) -> None:
        """Coefficients of equations that are normal forms already."""
        for sign in (1.0, -1.0):

            def hopf(x, p, sign=sign):
                r = x[0] ** 2 + x[1] ** 2
                return (
                    p * x[0] - 3 * x[1] + sign * x[0] * r,
                    3 * x[0] + p * x[1] + sign * x[1] * r,
                )

            # With a unit eigenvector r^2 = 2 |z|^2, and l1 = 2 sign / w.
            coefficient, frequency = hopf_coefficient(hopf, [0.0, 0.0], 0.0)
            self.assertAlmostEqual(coefficient, 2 * sign / 3, delta=1e-13)
            self.assertAlmostEqual(frequency, 3.0, delta=1e-13)
        value = fold_coefficient(
            lambda x, p: (p - 1.7 * x[0] ** 2 + x[0] * x[1], -x[1]), [0.0, 0.0], 0.0
        )
        self.assertAlmostEqual(value, -1.7, delta=1e-13)
        with self.assertRaises(ContinuationError):
            hopf_coefficient(lambda x, p: (-x[0], -2 * x[1]), [0.0, 0.0], 0.0)

    def test_two_hopf_points_that_are_close(self) -> None:
        """The damping ``p^2 - 1e-4`` is negative between ``-0.01`` and ``0.01``."""
        branch = continue_equilibria(
            lambda x, p: [
                (p * p - 1e-4) * x[0] - x[1],
                x[0] + (p * p - 1e-4) * x[1] - x[1] ** 3,
            ],
            [0.0, 0.0],
            -0.95,
            parameter_range=(-1.0, 1.0),
        )
        self.assertEqual([b.kind for b in branch.bifurcations], ["hopf", "hopf"])
        places = [b.equilibrium.parameter for b in branch.bifurcations]
        self.assertAlmostEqual(places[0], -0.01, delta=1e-12)
        self.assertAlmostEqual(places[1], 0.01, delta=1e-12)

    def test_newton_method(self) -> None:
        """An equilibrium is found, or its absence reported."""
        point = find_equilibrium(
            lambda x, p: (admath.exp(x[0]) - p, x[0] - x[1]), [0.0, 0.0], 3.0
        )
        self.assertAlmostEqual(point.state[1], math.log(3), delta=1e-14)
        with self.assertRaises(ContinuationError):
            find_equilibrium(lambda x, p: (x[0] ** 2 + 1,), [0.4])
        with self.assertRaises(ValueError):
            continue_equilibria(
                lambda x, p: (x[0],), [0.0], 2.0, parameter_range=(0, 1)
            )


if __name__ == "__main__":
    unittest.main()
