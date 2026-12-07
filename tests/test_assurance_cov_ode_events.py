"""Guard branches of the RK4 event sensitivity and event adjoint routines.

The flows are the simplest closed forms: ``x' = -1`` from ``x(0) = 1`` crosses
``g = x - 1/2`` at ``t* = 1/2`` whatever the parameter does; ``x' = -theta``
from ``x(0) = 1`` crosses it at ``t* = 1 / (2 theta)``, so for a start
``x(0) = x0(theta)`` the event time is ``t* = (x0 - 1/2) / theta`` with
``dt*/dtheta = x0' / theta - (x0 - 1/2) / theta^2``; for ``theta = 1``,
``x0 = 1`` and ``x0' = 2`` this is ``2 - 1/2 = 3/2``.

References:
    [EQ-NUM-ODE-005], [EQ-NUM-ODE-006], [EQ-NUM-ODE-009]. Every case names the
    closed form it checks.

"""

from __future__ import annotations

import unittest

from uncertis.numerics import (
    rk4_event_adjoint_gradient,
    rk4_event_sensitivity,
    rk4_state_sensitivity,
)
from uncertis.numerics.autodiff.forward import Dual


def _constant_fall(t: float, y: list[float], theta: list[float]) -> list[float]:
    """Return ``x' = -1``, a right-hand side that is a plain real number.

    References:
        [EQ-NUM-ODE-005]. The flow is ``x(t) = x0 - t``.

    """
    return [-1.0]


def _half_level(t: float, y: list[float], theta: list[float]) -> float:
    """Return the event function ``g = x - 1/2``.

    References:
        [EQ-NUM-ODE-005]. It crosses zero when ``x = 1/2``.

    """
    return y[0] - 0.5


class EventSensitivityRefusals(unittest.TestCase):
    """The forward event routine refuses bad options and non-finite values."""

    def test_unknown_event_derivative_is_refused(self) -> None:
        """Only ``"locator"`` and ``"flow"`` are modes of the derivative."""
        with self.assertRaisesRegex(ValueError, "event_derivative must be one of"):
            rk4_event_sensitivity(
                _constant_fall,
                _half_level,
                [1.0],
                [1.0],
                step=0.1,
                event_derivative="spline",
            )

    def test_event_returning_a_dual_of_the_wrong_width_is_refused(self) -> None:
        """A dual with one tangent entry does not fit ``1 + n + p = 3``."""
        with self.assertRaisesRegex(ValueError, "unexpected shape"):
            rk4_event_sensitivity(
                _constant_fall,
                lambda t, y, th: Dual(1.0, [0.0]),
                [1.0],
                [1.0],
                step=0.1,
            )

    def test_event_value_that_is_not_finite_is_refused(self) -> None:
        """A supplied event gradient does not excuse a nan event value."""
        with self.assertRaisesRegex(ValueError, "event function is not finite"):
            rk4_event_sensitivity(
                _constant_fall,
                lambda t, y, th: float("nan"),
                [1.0],
                [1.0],
                step=0.1,
                event_gradient=lambda t, y, th: (0.0, [1.0], [0.0]),
            )

    def test_state_that_overflows_in_a_step_is_refused(self) -> None:
        """A state that overflows within one step is refused.

        For ``x' = 1e308`` with step 1 the four stage slopes are finite but
        their weighted sum ``6e308`` overflows, so the new state is infinite.
        """
        with self.assertRaisesRegex(ValueError, "not finite after step 1"):
            rk4_event_sensitivity(
                lambda t, y, th: [1e308],
                lambda t, y, th: y[0] + 1.0,
                [1.0],
                [0.0],
                step=1.0,
            )
        with self.assertRaisesRegex(ValueError, "not finite after step 1"):
            rk4_state_sensitivity(
                lambda t, y, th: [1e308], [1.0], [0.0], step=1.0, steps=2
            )


class EventSensitivityValues(unittest.TestCase):
    """A right-hand side that is a plain number still gives exact event data."""

    def test_constant_flow_event_time_and_parameter_independence(self) -> None:
        """``x' = -1``, ``g = x - 1/2``: ``t* = 1/2`` and ``dt*/dtheta = 0``.

        The right-hand side and the event do not depend on ``theta`` (the
        right-hand side is not even a dual), so the time sensitivity vanishes
        exactly; the time is exact to the rounding of the locator (1e-12).
        """
        result = rk4_event_sensitivity(
            _constant_fall, _half_level, [1.0], [1.0], step=0.1
        )
        self.assertAlmostEqual(result.time, 0.5, delta=1e-12)
        self.assertEqual(result.time_sensitivity, (0.0,))


class EventAdjointRefusals(unittest.TestCase):
    """The reverse routine refuses non-finite states and gradients."""

    def test_state_that_overflows_in_a_step_is_refused(self) -> None:
        """The same overflow as for the forward routine, in the screening loop."""
        with self.assertRaisesRegex(ValueError, "state is not finite after step 1"):
            rk4_event_adjoint_gradient(
                lambda t, y, th: [1e308],
                lambda t, y, th: y[0] + 1.0,
                lambda t, x, th: t,
                [1.0],
                [0.0],
                step=1.0,
            )

    def test_initial_sensitivity_gives_the_hand_gradient(self) -> None:
        """``x' = -theta`` from ``x0 = 1`` with ``dx0/dtheta = 2``, cost ``4 t*``.

        ``t* = (x0 - 1/2) / theta``; at ``theta = 1`` the derivative is
        ``x0' / theta - (x0 - 1/2) / theta^2 = 2 - 1/2 = 3/2``, so the gradient
        of ``4 t*`` is ``6``. The event lies in the first step (step 1), so no
        smooth sweep precedes it.
        """
        result = rk4_event_adjoint_gradient(
            lambda t, y, th: [-th[0]],
            _half_level,
            lambda t, x, th: 4.0 * t,
            [1.0],
            [1.0],
            step=1.0,
            initial_sensitivity=[[2.0]],
        )
        self.assertAlmostEqual(result.objective, 2.0, delta=1e-12)
        self.assertAlmostEqual(result.gradient[0], 6.0, delta=1e-12)

    def test_gradient_that_overflows_is_refused(self) -> None:
        """An infinite gradient is refused, not returned.

        The same problem with ``dx0/dtheta = 1e308``: the term ``1e308 * 4``
        is infinite.
        """
        with self.assertRaisesRegex(ValueError, "gradient or the initial adjoint"):
            rk4_event_adjoint_gradient(
                lambda t, y, th: [-th[0]],
                _half_level,
                lambda t, x, th: 4.0 * t,
                [1.0],
                [1.0],
                step=1.0,
                initial_sensitivity=[[1e308]],
            )


if __name__ == "__main__":
    unittest.main()
