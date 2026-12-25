"""Lifted models with inputs: tubes and plans against true solutions."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.dynamics.control import ControlAffineSystem
from uncertis.dynamics.operators import LiftedController, lifted_predictor
from uncertis.numerics import admath


def pendulum() -> ControlAffineSystem:
    """Return a damped pendulum with a torque."""
    return ControlAffineSystem(
        2,
        (lambda x: [0.0 * x[0], 1.0 + 0.0 * x[0]],),
        drift=lambda x: [x[1], -1.0 * admath.sin(x[0]) - 0.3 * x[1]],
    )


def spinning_body() -> ControlAffineSystem:
    """Return the angular velocity of a body with three torques."""
    return ControlAffineSystem(
        3,
        tuple(
            lambda x, i=i: [float(i == k) + 0.0 * x[0] for k in range(3)]
            for i in range(3)
        ),
        drift=lambda x: [
            -0.5 * x[1] * x[2],
            0.8 * x[2] * x[0],
            -0.4 * x[0] * x[1],
        ],
    )


def path(system, start, inputs, step, *, force=None, parts=40):
    """Return states at the ends of the steps and all states in between."""
    x, ends, every = list(start), [tuple(start)], [tuple(start)]
    d = step / parts

    def rate(x, u, t):
        found = list(system.drift(x))
        for v, field in zip(u, system.inputs, strict=True):
            found = [a + v * b for a, b in zip(found, field(x), strict=True)]
        if force is not None:
            found = [a + b for a, b in zip(found, force(t), strict=True)]
        return found

    t = 0.0
    for u in inputs:
        for _ in range(parts):
            a = rate(x, u, t)
            b = rate([p + 0.5 * d * q for p, q in zip(x, a, strict=True)], u, t)
            c = rate([p + 0.5 * d * q for p, q in zip(x, b, strict=True)], u, t)
            e = rate([p + d * q for p, q in zip(x, c, strict=True)], u, t)
            x = [
                p + d / 6 * (q + 2 * r + 2 * s + w)
                for p, q, r, s, w in zip(x, a, b, c, e, strict=True)
            ]
            t += d
            every.append(tuple(x))
        ends.append(tuple(x))
    return ends, every


class PredictorTests(unittest.TestCase):
    """Tubes contain the truth, and more functions make them narrow."""

    def test_linear_system_has_no_residual(self) -> None:
        """A linear system is predicted without an error."""
        system = ControlAffineSystem(
            2,
            (lambda x: [0.0 * x[0], 2.0 + 0.0 * x[0]],),
            drift=lambda x: [x[1], -1.0 * x[0]],
        )
        model = lifted_predictor(system, [(-2, 2), (-3, 3)], 1)
        self.assertEqual(model.functions, 3)
        self.assertLess(max(model.residual), 1e-9)
        tube = model.tube((1.0, 0.0), [(0.0,)] * 10, 0.1)
        self.assertEqual(tube.valid, 10)
        self.assertAlmostEqual(tube.states[-1][0], math.cos(1.0), places=12)
        self.assertAlmostEqual(tube.states[-1][1], -math.sin(1.0), places=12)
        self.assertLess(max(tube.radii[-1]), 1e-8)

    def test_pendulum(self) -> None:
        """The width falls with the degree, but not without the products."""
        random_ = random.Random(1)
        system, region = pendulum(), [(-1.0, 1.0), (-1.0, 1.0)]
        inputs = [(random_.uniform(-0.3, 0.3),) for _ in range(30)]
        truth, _ = path(system, (0.4, 0.0), inputs, 0.05)
        widths = {}
        for degree, products in ((1, True), (3, True), (5, True), (5, False)):
            model = lifted_predictor(system, region, degree, products=products)
            tube = model.tube((0.4, 0.0), inputs, 0.05)
            self.assertEqual(tube.valid, 30)
            for k, state in enumerate(truth):
                self.assertTrue(tube.contains(k, state))
            widths[degree, products] = tube.radii[-1][0]
        self.assertLess(widths[3, True], widths[1, True] / 5)
        self.assertLess(widths[5, True], widths[3, True] / 10)
        self.assertGreater(widths[5, False], 20 * widths[5, True])

    def test_residuals_are_bounds(self) -> None:
        """No sampled residual is above its bound, and the bounds are not empty."""
        system = pendulum()
        model = lifted_predictor(system, [(-1.0, 1.0), (-0.5, 1.0)], 4)
        random_ = random.Random(3)
        largest = [0.0] * model.functions
        for _ in range(400):
            x = (random_.uniform(-1, 1), random_.uniform(-0.5, 1.0))
            value = model.lifted(x)
            slopes = [float(v) for v in model._slopes(x)]
            rate = system.drift(x)
            for i in range(model.functions):
                exact = sum(slopes[2 * i + k] * rate[k] for k in range(2))
                rest = exact - sum(
                    a * v for a, v in zip(model.matrix[i], value, strict=True)
                )
                largest[i] = max(largest[i], abs(rest))
        for found, bound in zip(largest, model.residual, strict=True):
            self.assertLessEqual(found, bound)
        worst = max(range(model.functions), key=lambda i: model.residual[i])
        self.assertGreater(largest[worst], 0.2 * model.residual[worst])

    def test_forces_and_errors_of_the_start(self) -> None:
        """Unknown forces and a start that is not known exactly stay in the tube."""
        system = pendulum()
        model = lifted_predictor(system, [(-1.0, 1.0), (-1.0, 1.0)], 5)
        inputs = [(0.1,)] * 20
        tube = model.tube(
            (0.3, 0.0), inputs, 0.05, start_error=(0.02, 0.01), force=(0.0, 0.05)
        )
        self.assertEqual(tube.valid, 20)
        widest = 0.0
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            for sign in (1, -1):
                start = (0.3 + 0.0199 * signs[0], 0.0099 * signs[1])
                ends, _ = path(
                    system, start, inputs, 0.05, force=lambda t, s=sign: (0.0, 0.05 * s)
                )
                for k, state in enumerate(ends):
                    self.assertTrue(tube.contains(k, state))
                widest = max(widest, abs(ends[-1][0] - tube.states[-1][0]))
        self.assertLess(tube.radii[-1][0], 1.3 * widest)

    def test_leaving_the_region(self) -> None:
        """The proof ends at the border of the region."""
        model = lifted_predictor(pendulum(), [(-1.0, 1.0), (-1.0, 1.0)], 3)
        tube = model.tube((0.8, 0.5), [(1.0,)] * 20, 0.05)
        ends, _ = path(pendulum(), (0.8, 0.5), [(1.0,)] * 20, 0.05)
        outside = next(k for k, x in enumerate(ends) if max(map(abs, x)) > 1.0)
        self.assertLess(tube.valid, outside)
        self.assertGreater(tube.valid, 2)
        self.assertFalse(tube.keeps([(-9.0, 9.0), (-9.0, 9.0)]))
        with self.assertRaisesRegex(ValueError, "outside of the region"):
            model.tube((1.5, 0.0), [(0.0,)], 0.05)

    def test_values_between_the_times(self) -> None:
        """Smallest and largest values cover the whole step."""
        system = pendulum()
        model = lifted_predictor(system, [(-1.0, 1.0), (-1.0, 1.0)], 5)
        inputs = [(0.4,), (-0.5,), (0.3,), (0.0,)]
        tube = model.tube((0.2, 0.3), inputs, 0.2)
        _, every = path(system, (0.2, 0.3), inputs, 0.2, parts=50)
        for k in range(4):
            for state in every[50 * k : 50 * (k + 1) + 1]:
                for x, a, b in zip(
                    state, tube.lower[k + 1], tube.upper[k + 1], strict=True
                ):
                    self.assertTrue(a <= x <= b)
        self.assertTrue(tube.keeps([(-1.0, 1.0), (-1.0, 1.0)]))
        self.assertFalse(tube.keeps([(-1.0, 0.25), (-1.0, 1.0)]))
        # The angle turns back during the step and is larger than at both ends.
        tube = model.tube((0.2, 0.2), [(-0.9,)], 0.35)
        ends, every = path(system, (0.2, 0.2), [(-0.9,)], 0.35)
        highest = max(x for x, _ in every)
        self.assertGreater(highest, max(ends[0][0], ends[1][0]) + 0.01)
        self.assertEqual(tube.valid, 1)
        self.assertGreaterEqual(tube.upper[1][0], highest)

    def test_other_functions(self) -> None:
        """Sine and cosine of the angle make a pendulum with large angles easy."""
        system, region = pendulum(), [(-2.5, 2.5), (-1.0, 1.0)]
        plain = lifted_predictor(system, region, 2)
        better = lifted_predictor(
            system, region, 2, extra=lambda x: [admath.sin(x[0]), admath.cos(x[0])]
        )
        self.assertEqual(better.functions, plain.functions + 2)
        self.assertLess(better.residual[2], 1e-6)
        self.assertGreater(plain.residual[2], 0.1)

    def test_spinning_body(self) -> None:
        """Three states with three inputs."""
        system = spinning_body()
        model = lifted_predictor(system, [(-1.0, 1.0)] * 3, 3)
        self.assertEqual(model.functions, 20)
        inputs = [(0.1, -0.2, 0.05)] * 10
        tube = model.tube((0.5, 0.3, -0.4), inputs, 0.1)
        ends, _ = path(system, (0.5, 0.3, -0.4), inputs, 0.1)
        self.assertEqual(tube.valid, 10)
        self.assertTrue(all(tube.contains(k, x) for k, x in enumerate(ends)))
        self.assertLess(max(tube.radii[-1]), 0.15)

    def test_wrong_arguments(self) -> None:
        """Shapes that do not fit are refused."""
        with self.assertRaises(ValueError):
            lifted_predictor(pendulum(), [(-1.0, 1.0)], 2)
        with self.assertRaises(ValueError):
            lifted_predictor(pendulum(), [(1.0, -1.0), (0.0, 1.0)], 2)
        model = lifted_predictor(pendulum(), [(-1.0, 1.0)] * 2, 1)
        with self.assertRaises(ValueError):
            model.tube((0.0,), [(0.0,)], 0.1)
        with self.assertRaises(ValueError):
            model.tube((0.0, 0.0), [(0.0, 1.0)], 0.1)
        with self.assertRaises(ValueError):
            model.tube((0.0, 0.0), [(0.0,)], 0.1, force=(-1.0, 0.0))


class ControllerTests(unittest.TestCase):
    """Plans keep the limits that they promise to keep."""

    def controller(
        self, degree: int, size: float = 1.5, **changes: object
    ) -> LiftedController:
        """Return a controller of a pendulum with limits."""
        model = lifted_predictor(pendulum(), [(-size, size)] * 2, degree)
        options = {
            "step": 0.1,
            "horizon": 12,
            "state_weights": (10.0, 1.0),
            "input_weights": (0.01,),
            "limits": [(-1.0, 0.5), (-0.8, 0.8)],
            "effort": [(-1.0, 1.0)],
            "target": (0.6, 0.0),
        }
        return LiftedController(model, **{**options, **changes})  # type: ignore[arg-type]

    def run_closed(self, control, start, steps, *, force=None):
        """Return the last state and the largest violation of the limits."""
        x, worst, left = tuple(start), -math.inf, []
        for _ in range(steps):
            action = control.act(x)
            left.append(action.guaranteed)
            ends, every = path(
                pendulum(), x, [action.inputs], control.step, force=force
            )
            x = ends[-1]
            for state in every:
                for v, (a, b) in zip(state, control.limits, strict=True):
                    worst = max(worst, a - v, v - b)
        return x, worst, left

    def test_limit_in_front_of_the_target(self) -> None:
        """The state comes close to a limit that lies before the target."""
        x, worst, left = self.run_closed(self.controller(3), (-0.8, 0.0), 25)
        self.assertLessEqual(worst, 0.0)
        self.assertEqual(min(left), 12)
        self.assertGreater(x[0], 0.48)

    def test_better_models_prove_more(self) -> None:
        """Only a model with a small residual proves a plan of three seconds."""
        safe = {}
        for degree in (1, 5):
            control = self.controller(
                degree,
                1.0,
                horizon=30,
                limits=[(-0.08, 0.08), (-0.3, 0.3)],
                target=(0.0, 0.0),
                rounds=3,
            )
            safe[degree] = control.plan((0.0, 0.0)).safe
        self.assertEqual(safe, {1: False, 5: True})

    def test_last_plan_is_continued(self) -> None:
        """If no new plan is found, the rest of the last one is used."""
        control = self.controller(3)
        first = control.act((-0.5, 0.0))
        self.assertEqual(first.guaranteed, 12)
        state = path(pendulum(), (-0.5, 0.0), [first.inputs], 0.1)[0][-1]
        control.limits = [(-1.0, -0.9), (-0.8, 0.8)]  # Nothing is safe any more.
        for k in range(1, 12):
            action = control.act(state)
            self.assertEqual(action.guaranteed, 12 - k)
            self.assertEqual(action.inputs, first.plan.inputs[k])
        self.assertEqual(control.act(state).guaranteed, 0)

    def test_a_missing_state(self) -> None:
        """A failed measurement is an error, not a reason to use the last plan."""
        control = self.controller(3)
        control.act((-0.5, 0.0))
        for state in ((math.nan, 0.0), (-0.5, math.inf)):
            with self.assertRaisesRegex(ValueError, "state must be finite"):
                control.act(state)
        self.assertEqual(control.act((-0.5, 0.0)).guaranteed, 12)

    def test_unknown_force(self) -> None:
        """With a force of known size the limits are kept for its worst signs."""
        control = self.controller(3, force=(0.0, 0.1), horizon=8)
        for sign in (1.0, -1.0):
            _, worst, left = self.run_closed(
                control, (-0.5, 0.0), 15, force=lambda t, s=sign: (0.0, 0.1 * s)
            )
            self.assertGreater(min(left), 0)
            self.assertLessEqual(worst, 0.0)

    def test_state_outside_of_the_limits(self) -> None:
        """Without a safe plan the answer says so."""
        action = self.controller(3).act((0.9, 0.7))
        self.assertEqual(action.guaranteed, 0)
        self.assertFalse(action.plan.safe)
        self.assertAlmostEqual(action.inputs[0], -1.0, places=6)

    def test_wrong_arguments(self) -> None:
        """Shapes and signs are checked."""
        for wrong in (
            {"limits": [(-1.0, 1.0)]},
            {"effort": [(1.0, -1.0)]},
            {"input_weights": (0.0,)},
            {"horizon": 0},
        ):
            with self.assertRaises(ValueError):
                self.controller(1, **wrong)
        with self.assertRaises(ValueError):
            self.controller(1).plan((0.0, 0.0), [(0.0,)])


if __name__ == "__main__":
    unittest.main()
