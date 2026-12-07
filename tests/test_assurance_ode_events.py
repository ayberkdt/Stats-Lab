"""Event screening and time-grid checks of the fixed-step integrators.

The references are closed forms: the zeros of ``0.5 + sin(20 t)`` are
``7 pi / 120`` and ``11 pi / 120`` (and later ones), the free-fall landing time
is ``(v0 + sqrt(v0^2 + 2 g h0)) / g``, and ``y' = -y`` reaches ``0.01`` at
``ln 100``. Event functions that depend on time only are paired with a constant
state (``y' = 0``), for which the cubic Hermite interpolant of the state is
exact.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import (
    UnresolvedEventError,
    integrate_fixed_step,
    integrate_to_event,
)
from uncertis.numerics.ode import event_sensitivity, fixed_step

METHODS = ("euler", "heun", "rk4")
LOCATIONS = ("step", "linear", "hermite")


def _constant(_t: float, _y: list[float]) -> list[float]:
    """Return a zero slope for a one-component state."""
    return [0.0]


class TwoCrossingsInOneStep(unittest.TestCase):
    """The event function crosses zero twice inside one step."""

    def test_oscillating_event_is_refused(self) -> None:
        """The first falling zero ``7 pi / 120`` lies inside the first step."""

        def event(t: float, _y: list[float]) -> float:
            return 0.5 + math.sin(20.0 * t)

        with self.assertRaises(UnresolvedEventError) as caught:
            integrate_to_event(_constant, [0.0], event, step=0.3)
        self.assertIn("reduce the step", str(caught.exception))
        self.assertIn("[0.0, 0.3]", str(caught.exception))

    def test_screen_off_restores_the_old_value(self) -> None:
        """With ``event_samples=0`` the third zero is returned as before."""

        def event(t: float, _y: list[float]) -> float:
            return 0.5 + math.sin(20.0 * t)

        solution = integrate_to_event(
            _constant, [0.0], event, step=0.3, event_samples=0
        )
        self.assertEqual(solution.steps, 2)
        self.assertAlmostEqual(solution.time, 19.0 * math.pi / 120.0, places=12)
        self.assertNotAlmostEqual(solution.time, 7.0 * math.pi / 120.0, places=3)

    def test_both_roots_inside_one_step_never_seen_on_the_grid(self) -> None:
        """``(t - 1)^2 - 1/4`` is positive at both grid points of ``[0, 2]``."""

        def event(t: float, _y: list[float]) -> float:
            return (t - 1.0) ** 2 - 0.25

        with self.assertRaises(UnresolvedEventError):
            integrate_to_event(_constant, [0.0], event, step=2.0, max_steps=5)
        with self.assertRaises(RuntimeError):
            integrate_to_event(
                _constant, [0.0], event, step=2.0, max_steps=5, event_samples=0
            )

    def test_dip_between_grid_points_for_several_phases(self) -> None:
        """A dip to -0.25 is refused wherever it sits inside the step."""
        for centre in (0.3, 0.4, 0.5, 0.625, 0.7):

            def event(t: float, _y: list[float], c: float = centre) -> float:
                return 1.0 - 1.25 * math.exp(-(((t - c) / 0.5) ** 2))

            with self.subTest(centre=centre):
                with self.assertRaises(UnresolvedEventError):
                    integrate_to_event(_constant, [0.0], event, step=1.0, max_steps=50)

    def test_narrow_dip_needs_more_samples(self) -> None:
        """A dip narrower than the sample spacing passes 3 samples, not 15."""

        def event(t: float, _y: list[float]) -> float:
            return (1.0 - 3.0 * math.exp(-(((t - 0.4) / 0.05) ** 2))) * (2.5 - t)

        coarse = integrate_to_event(_constant, [0.0], event, step=1.0, event_samples=3)
        self.assertAlmostEqual(coarse.time, 2.5, places=10)
        self.assertEqual(coarse.steps, 3)
        with self.assertRaises(UnresolvedEventError):
            integrate_to_event(_constant, [0.0], event, step=1.0, event_samples=15)

    def test_dip_before_the_crossing_on_the_event_step(self) -> None:
        """A dip-and-return before the located crossing is refused (hermite)."""

        def event(t: float, _y: list[float]) -> float:
            return (1.0 - 1.5 * math.exp(-(((t - 0.3) / 0.1) ** 2))) * (1.0 - t)

        with self.assertRaises(UnresolvedEventError):
            integrate_to_event(_constant, [0.0], event, step=1.0, location="hermite")
        # The step and linear locations take no extra slope: the last step is
        # not screened, as documented.
        for location in ("step", "linear"):
            with self.subTest(location=location):
                solution = integrate_to_event(
                    _constant, [0.0], event, step=1.0, location=location
                )
                self.assertEqual(solution.steps, 1)


class ScreenLeavesGoodRunsAlone(unittest.TestCase):
    """The screen changes nothing for a run it accepts."""

    def test_free_fall_identical_for_all_methods_and_locations(self) -> None:
        """Time, state, steps and evaluations equal those of ``event_samples=0``."""
        gravity, height, speed = 9.80665, 10.0, 5.0
        root = (speed + math.sqrt(speed**2 + 2.0 * gravity * height)) / gravity

        def rhs(_t: float, y: list[float]) -> list[float]:
            return [y[1], -gravity]

        def event(_t: float, y: list[float]) -> float:
            return y[0]

        for method in METHODS:
            for location in LOCATIONS:
                with self.subTest(method=method, location=location):
                    kwargs = {"step": 0.25, "method": method, "location": location}
                    off = integrate_to_event(
                        rhs, [height, speed], event, event_samples=0, **kwargs
                    )
                    on = integrate_to_event(rhs, [height, speed], event, **kwargs)
                    self.assertEqual(on.time, off.time)
                    self.assertEqual(on.state, off.state)
                    self.assertEqual(on.steps, off.steps)
                    self.assertEqual(on.evaluations, off.evaluations)
                    if location == "hermite" and method == "rk4":
                        self.assertAlmostEqual(on.time, root, places=12)

    def test_crossing_exactly_at_a_step_endpoint(self) -> None:
        """``g = 1 - t`` reaches zero on the grid point ``t = 1``."""

        def event(t: float, _y: list[float]) -> float:
            return 1.0 - t

        for step in (0.25, 0.5, 1.0):
            with self.subTest(step=step):
                solution = integrate_to_event(_constant, [0.0], event, step=step)
                self.assertEqual(solution.time, 1.0)

    def test_convex_decay_is_never_refused(self) -> None:
        """``y' = -y`` reaching ``0.01`` over many steps is located."""

        def rhs(_t: float, y: list[float]) -> list[float]:
            return [-y[0]]

        def event(_t: float, y: list[float]) -> float:
            return y[0] - 0.01

        for step, rk4_tolerance in ((0.3, 1e-3), (0.1, 1e-5), (0.01, 1e-9)):
            # Heun is second order: its error is bounded by one h^2 here.
            for method, tolerance in (("heun", step**2), ("rk4", rk4_tolerance)):
                with self.subTest(step=step, method=method):
                    solution = integrate_to_event(
                        rhs, [1.0], event, step=step, method=method
                    )
                    error = abs(solution.time - math.log(100.0))
                    self.assertLess(error, tolerance)


class InvalidEventSamples(unittest.TestCase):
    """``event_samples`` is a non-negative integer."""

    def test_refused_values(self) -> None:
        """Negative, float, boolean, string and ``None`` values are refused."""

        def event(t: float, _y: list[float]) -> float:
            return 1.0 - t

        for bad in (-1, 1.5, 3.0, True, "3", None):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    integrate_to_event(
                        _constant,
                        [0.0],
                        event,
                        step=0.25,
                        event_samples=bad,  # type: ignore[arg-type]
                    )


class TimeGridMustAdvance(unittest.TestCase):
    """A step that does not move the floating-point time is refused."""

    def test_fixed_step_at_1e16(self) -> None:
        """``1e16 + 1`` rounds back to ``1e16``."""
        with self.assertRaises(ValueError) as caught:
            integrate_fixed_step(_constant, 1e16, [0.0], step=1.0, steps=5)
        message = str(caught.exception)
        self.assertIn("1e+16", message)
        self.assertIn(repr(math.ulp(1e16)), message)
        self.assertIn("origin", message)

    def test_event_integration_at_1e16(self) -> None:
        """The same refusal in ``integrate_to_event``."""

        def event(_t: float, _y: list[float]) -> float:
            return 1.0

        with self.assertRaises(ValueError) as caught:
            integrate_to_event(_constant, [0.0], event, step=1.0, start=1e16)
        self.assertIn("origin", str(caught.exception))

    def test_rounded_advance_is_accepted(self) -> None:
        """``h = 3`` at ``1e16`` moves the time by a rounded 4."""
        trajectory = integrate_fixed_step(_constant, 1e16, [0.0], step=3.0, steps=3)
        times = trajectory.times
        self.assertTrue(all(b > a for a, b in zip(times, times[1:], strict=False)))

        def rhs(_t: float, _y: list[float]) -> list[float]:
            return [1.0]

        def event(_t: float, y: list[float]) -> float:
            return 10.0 - y[0]

        solution = integrate_to_event(rhs, [0.0], event, step=3.0, start=1e16)
        self.assertEqual(solution.steps, 4)


class SharedExceptionClass(unittest.TestCase):
    """The refusal class is one object under every import path."""

    def test_same_object(self) -> None:
        """Both modules and the package export the same class."""
        self.assertIs(fixed_step.UnresolvedEventError, UnresolvedEventError)
        self.assertIs(event_sensitivity.UnresolvedEventError, UnresolvedEventError)


if __name__ == "__main__":
    unittest.main()
