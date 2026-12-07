"""Guard branches of the fixed-step integrators and the event screen.

The expected values are closed forms. With ``y' = 1`` and ``y(0) = 0`` the
state is ``y = t`` and the cubic Hermite interpolant of it is exact, so the
event function ``g = (t - 0.375)**2 - 0.001`` is a parabola in the step
fraction. Sampled at ``0, 0.25, 0.5`` (step ``h = 1``, three interior points)
it gives ``0.139625, 0.014625, 0.014625``; the second difference is ``0.125``
and the parabola through the three values has the vertex value ``-0.001`` at
``t = 0.375``, which lies between two samples where no sample sees it.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import (
    UnresolvedEventError,
    integrate_fixed_step,
    integrate_to_event,
)


def _unit_slope(_t: float, _y: list[float]) -> list[float]:
    """Return the slope of ``y' = 1`` for a one-component state."""
    return [1.0]


class ParabolaBetweenSamples(unittest.TestCase):
    """The screen finds a dip of ``g`` that no sample reaches."""

    def test_dip_between_samples_is_refused_with_its_vertex(self) -> None:
        """A parabola with minimum ``-0.001`` between samples is refused."""

        def event(t: float, _y: list[float]) -> float:
            return (t - 0.375) ** 2 - 0.001

        with self.assertRaises(UnresolvedEventError) as caught:
            integrate_to_event(
                _unit_slope, [0.0], event, step=1.0, location="step", max_steps=3
            )
        message = str(caught.exception)
        self.assertIn("negative minimum", message)
        self.assertIn("-0.001", message)

    def test_parabola_above_zero_passes_the_screen(self) -> None:
        """The same parabola raised to a minimum ``+0.001`` is not refused.

        With no event in the single step the routine reports the exhausted
        step budget, not an unresolved event.
        """

        def event(t: float, _y: list[float]) -> float:
            return (t - 0.375) ** 2 + 0.001

        with self.assertRaisesRegex(RuntimeError, "no event within 1 steps"):
            integrate_to_event(
                _unit_slope, [0.0], event, step=1.0, location="step", max_steps=1
            )


class EventValuesMustBeFinite(unittest.TestCase):
    """A non-finite event value is refused where it is first computed."""

    def test_interior_sample_not_finite(self) -> None:
        """``g`` is nan only at the interior point ``t = 0.25``."""

        def event(t: float, _y: list[float]) -> float:
            return math.nan if abs(t - 0.25) < 1e-9 else 1.0

        with self.assertRaisesRegex(ValueError, "event function is not finite"):
            integrate_to_event(_unit_slope, [0.0], event, step=1.0, max_steps=3)

    def test_value_at_step_end_not_finite(self) -> None:
        """``g`` is infinite at the end ``t = 1`` of the first step."""

        def event(t: float, _y: list[float]) -> float:
            return math.inf if t >= 1.0 else 1.0

        with self.assertRaisesRegex(ValueError, "event function is not finite at t=1"):
            integrate_to_event(
                _unit_slope, [0.0], event, step=1.0, location="step", max_steps=3
            )


class FixedStepArguments(unittest.TestCase):
    """``integrate_fixed_step`` refuses a bad start time and state."""

    def test_start_time_not_finite(self) -> None:
        """``t0 = inf`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "t0 must be finite"):
            integrate_fixed_step(_unit_slope, math.inf, [0.0], step=0.1, steps=1)

    def test_empty_state(self) -> None:
        """A state without components is refused."""
        with self.assertRaisesRegex(ValueError, "y0 must not be empty"):
            integrate_fixed_step(_unit_slope, 0.0, [], step=0.1, steps=1)

    def test_state_not_finite(self) -> None:
        """A nan component of ``y0`` is refused."""
        with self.assertRaisesRegex(ValueError, "y0 is not finite"):
            integrate_fixed_step(_unit_slope, 0.0, [math.nan], step=0.1, steps=1)


if __name__ == "__main__":
    unittest.main()
