"""Acceptance tests of the event sensitivity routes against closed forms (ADR-0462).

The routes under test are ``rk4_event_sensitivity``, ``rk4_event_adjoint_gradient``,
``rk4_event_reset_sensitivity`` and ``rk4_event_reset_adjoint_gradient``. Every
expected value below is derived by hand in this file and evaluated with exact
:class:`fractions.Fraction` arithmetic or with ``math`` closed forms. Only
``test_jump_equals_the_saltation_matrix`` uses a value from the module under
test: it reads the event state sensitivity of the record returned by the
route and compares it with the saltation matrix formed by hand.

Three problems:

- a falling body with a ground impact and a restitution reset. The flow is a
  quadratic in time, which RK4 and the cubic Hermite locator reproduce, so the
  discrete object equals the exact one to rounding and the closed form is the
  reference without a discretisation allowance;
- a linear decay ``x' = -k x`` with the threshold ``x = c``: the time
  ``t* = ln(x0 / c) / k`` and its derivatives, with the discretisation error
  of RK4 and of the Hermite locator measured on a ladder of steps, and the
  same decay with a state reset to a level;
- grazing and near-grazing crossings, and the transversality threshold on a
  linear flow whose event rate can be tuned by one parameter, where the
  closed form is exact.

Fixture reference: document 08 of the infrastructure programme (requirement
rows MR-08-02 and MR-08-03; the event equation ``g(t, x, theta) = 0``, the
transversal condition ``g_t + g_x f != 0``).
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from typing import Any

from uncertis.numerics import (
    EventResetError,
    NonTransversalEventError,
    UnresolvedEventError,
    rk4_event_adjoint_gradient,
    rk4_event_reset_adjoint_gradient,
    rk4_event_reset_sensitivity,
    rk4_event_sensitivity,
)
from uncertis.numerics.ode.event_sensitivity import EventNotFoundError


def near(a: float, b: float, rel: float, floor: float = 1e-300) -> bool:
    """Return whether ``|a - b| <= rel * max(|a|, |b|, floor)``.

    References:
        No mathematical equation is evaluated.

    """
    return abs(a - b) <= rel * max(abs(a), abs(b), floor)


# ---------------------------------------------------------------------------
# The falling body. State (height, velocity), theta = (e, g, h0).
#
# Hand derivation. Free fall from rest at height h0 reaches the ground at
# t1 = sqrt(2 h0 / g) with the velocity -g t1. The reset sets the height to
# zero (it is zero already) and the velocity to e g t1. After the reset, for
# s = T - t1 (no second impact while s <= 2 e t1):
#   x(T) = e g t1 s - g s^2 / 2,     v(T) = e g t1 - g s.
# The impact time satisfies g t1^2 = 2 h0, so
#   dt1/dh0 = 1 / (g t1),  dt1/dg = -t1 / (2 g),  dt1/de = 0.
# Total derivatives follow by the chain rule through t1 and the explicit
# dependence on (e, g).
# ---------------------------------------------------------------------------

BALL_E = Fraction(3, 4)
BALL_G = Fraction(8)
BALL_H0 = Fraction(1)
BALL_T1 = Fraction(1, 2)  # sqrt(2 * 1 / 8), exact
BALL_T = Fraction(6, 5)  # no second impact: 2 e t1 = 3/4 > T - t1 = 7/10
BALL_THETA = [float(BALL_E), float(BALL_G), float(BALL_H0)]
BALL_Y0_SENSITIVITY = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]


def ball_rhs(t: Any, x: Any, th: Any) -> list[Any]:
    """Return ``(v, -g)``.

    References:
        No mathematical equation is evaluated.

    """
    return [x[1], -th[1]]


def ball_event(t: Any, x: Any, th: Any) -> Any:
    """Return the height.

    References:
        No mathematical equation is evaluated.

    """
    return x[0]


def ball_reset(t: Any, x: Any, th: Any) -> list[Any]:
    """Return ``(x, -e v)``.

    References:
        No mathematical equation is evaluated.

    """
    return [x[0], -th[0] * x[1]]


def exact_ball(
    e: Fraction, g: Fraction, h0: Fraction, t1: Fraction, final: Fraction
) -> dict[str, Any]:
    """Return the hand-derived values and derivatives of the falling body.

    ``t1`` must satisfy ``g t1^2 = 2 h0`` (the caller passes the exact root).

    References:
        No mathematical equation is evaluated.

    """
    assert g * t1 * t1 == 2 * h0
    s = final - t1
    dt = {"e": Fraction(0), "g": -t1 / (2 * g), "h0": 1 / (g * t1)}
    x_final = e * g * t1 * s - g * s * s / 2
    v_final = e * g * t1 - g * s
    # partial derivatives at fixed t1, then the chain rule through t1.
    dx_dt1 = e * g * (s - t1) + g * s
    dv_dt1 = e * g + g
    dx = {
        "e": g * t1 * s,
        "g": e * t1 * s - s * s / 2 + dx_dt1 * dt["g"],
        "h0": dx_dt1 * dt["h0"],
    }
    dv = {
        "e": g * t1,
        "g": e * t1 - s + dv_dt1 * dt["g"],
        "h0": dv_dt1 * dt["h0"],
    }
    # velocity just after the reset, v+ = e g t1
    dvp = {"e": g * t1, "g": e * t1 + e * g * dt["g"], "h0": e * g * dt["h0"]}
    return {
        "t": t1,
        "dt": dt,
        "x": x_final,
        "v": v_final,
        "dx": dx,
        "dv": dv,
        "v_plus": e * g * t1,
        "dvp": dvp,
        "s": s,
    }


def exact_ball_float(e: float, g: float, h0: float, final: float) -> dict[str, Any]:
    """Return the same hand-derived values for floats (irrational ``t1``).

    References:
        No mathematical equation is evaluated.

    """
    t1 = math.sqrt(2.0 * h0 / g)
    s = final - t1
    dt_g = -t1 / (2.0 * g)
    dt_h = 1.0 / (g * t1)
    dx_dt1 = e * g * (s - t1) + g * s
    dv_dt1 = e * g + g
    return {
        "t": t1,
        "dt": [0.0, dt_g, dt_h],
        "x": e * g * t1 * s - g * s * s / 2,
        "dx": [
            g * t1 * s,
            e * t1 * s - s * s / 2 + dx_dt1 * dt_g,
            dx_dt1 * dt_h,
        ],
        "dv": [g * t1, e * t1 - s + dv_dt1 * dt_g, dv_dt1 * dt_h],
    }


class FallingBodyEventTests(unittest.TestCase):
    """Impact time, its sensitivity and the event state, to rounding."""

    def run_event(self, theta: list[float], step: float, mode: str) -> Any:
        """Return the event record of the falling body.

        References:
            No mathematical equation is evaluated.

        """
        return rk4_event_sensitivity(
            ball_rhs,
            ball_event,
            theta,
            [theta[2], 0.0],
            step=step,
            initial_sensitivity=BALL_Y0_SENSITIVITY,
            event_derivative=mode,
        )

    def test_impact_time_and_sensitivity_are_exact(self) -> None:
        """MR-08-03: ``t* = 1/2``, ``dt*/d(e, g, h0) = (0, -1/32, 1/4)``."""
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        self.assertEqual(exact["dt"]["g"], Fraction(-1, 32))
        self.assertEqual(exact["dt"]["h0"], Fraction(1, 4))
        for mode in ("locator", "flow"):
            for step in (0.04, 0.0625, 0.3):
                with self.subTest(mode=mode, step=step):
                    r = self.run_event(BALL_THETA, step, mode)
                    self.assertAlmostEqual(r.time, 0.5, delta=1e-13)
                    for j, key in enumerate(("e", "g", "h0")):
                        self.assertAlmostEqual(
                            r.time_sensitivity[j], float(exact["dt"][key]), delta=1e-12
                        )

    def test_event_rate_is_minus_g_t1(self) -> None:
        """The denominator ``g_t + g_x f`` is the impact velocity ``-g t1``."""
        r = self.run_event(BALL_THETA, 0.04, "locator")
        self.assertAlmostEqual(r.event_rate, -float(BALL_G * BALL_T1), delta=1e-12)

    def test_event_state_sensitivity(self) -> None:
        """The height stays zero on the event surface; the velocity is ``-g t1``.

        ``d(-g t1)/d(e, g, h0) = (0, -t1 - g dt1/dg, -g dt1/dh0)``.
        """
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        r = self.run_event(BALL_THETA, 0.04, "locator")
        self.assertAlmostEqual(r.state[0], 0.0, delta=1e-13)
        self.assertAlmostEqual(r.state[1], -float(BALL_G * BALL_T1), delta=1e-12)
        dv = {
            "e": Fraction(0),
            "g": -BALL_T1 - BALL_G * exact["dt"]["g"],
            "h0": -BALL_G * exact["dt"]["h0"],
        }
        for j, key in enumerate(("e", "g", "h0")):
            self.assertAlmostEqual(
                r.total_state_sensitivity[0][j], 0.0, delta=1e-12, msg=key
            )
            self.assertAlmostEqual(
                r.total_state_sensitivity[1][j], float(dv[key]), delta=1e-12, msg=key
            )

    def test_irrational_impact_time(self) -> None:
        """A height and gravity with an irrational ``t1`` (step not a divisor)."""
        e, g, h0 = 0.8, 9.81, 2.3
        exact = exact_ball_float(e, g, h0, 1.0)
        r = self.run_event([e, g, h0], 0.07, "locator")
        self.assertTrue(near(r.time, exact["t"], 1e-13))
        self.assertAlmostEqual(r.time_sensitivity[0], 0.0, delta=1e-13)
        self.assertTrue(near(r.time_sensitivity[1], exact["dt"][1], 1e-11))
        self.assertTrue(near(r.time_sensitivity[2], exact["dt"][2], 1e-11))

    def test_adjoint_of_the_event_time_equals_the_sensitivity(self) -> None:
        """The gradient of the cost ``t*`` is ``dt*/dtheta`` (reverse route)."""
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        r = rk4_event_adjoint_gradient(
            ball_rhs,
            ball_event,
            lambda t, x, th: t,
            BALL_THETA,
            [BALL_THETA[2], 0.0],
            step=0.04,
            initial_sensitivity=BALL_Y0_SENSITIVITY,
        )
        self.assertAlmostEqual(r.objective, 0.5, delta=1e-13)
        for j, key in enumerate(("e", "g", "h0")):
            self.assertAlmostEqual(
                r.gradient[j], float(exact["dt"][key]), delta=1e-12, msg=key
            )
        # the cost t* has phi_t = 1, phi_x = 0, so mu = 1 / r = -1/(g t1).
        self.assertAlmostEqual(r.event_multiplier, -1.0 / 4.0, delta=1e-12)

    def test_adjoint_of_the_impact_velocity(self) -> None:
        """The gradient of ``v(t*) = -g t1`` against the hand derivation."""
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        r = rk4_event_adjoint_gradient(
            ball_rhs,
            ball_event,
            lambda t, x, th: x[1],
            BALL_THETA,
            [BALL_THETA[2], 0.0],
            step=0.04,
            initial_sensitivity=BALL_Y0_SENSITIVITY,
        )
        dv = {
            "e": Fraction(0),
            "g": -BALL_T1 - BALL_G * exact["dt"]["g"],
            "h0": -BALL_G * exact["dt"]["h0"],
        }
        for j, key in enumerate(("e", "g", "h0")):
            self.assertAlmostEqual(r.gradient[j], float(dv[key]), delta=1e-12, msg=key)


class FallingBodyResetTests(unittest.TestCase):
    """The jump of the sensitivity and of the adjoint at the restitution reset."""

    def forward(self, theta: list[float], step: float, final: float) -> Any:
        """Return the forward record through the impact.

        References:
            No mathematical equation is evaluated.

        """
        return rk4_event_reset_sensitivity(
            ball_rhs,
            ball_event,
            ball_reset,
            theta,
            [theta[2], 0.0],
            step=step,
            final_time=final,
            initial_sensitivity=BALL_Y0_SENSITIVITY,
        )

    def test_forward_sensitivity_and_jump_are_exact(self) -> None:
        """MR-08-02: ``dx(T)/dtheta``, ``dv(T)/dtheta`` and the jump of ``S``.

        The steps include one that divides ``t*`` (0.0625), and two that put
        the impact in the first step (0.5 lands on it, 1.0 passes it).
        """
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        for step in (0.04, 0.05, 0.11, 0.0625, 0.5, 1.0):
            with self.subTest(step=step):
                r = self.forward(BALL_THETA, step, float(BALL_T))
                self.assertAlmostEqual(r.event_time, 0.5, delta=1e-13)
                self.assertAlmostEqual(r.final_state[0], float(exact["x"]), delta=1e-12)
                self.assertAlmostEqual(r.final_state[1], float(exact["v"]), delta=1e-12)
                self.assertAlmostEqual(
                    r.reset_state[1], float(exact["v_plus"]), delta=1e-12
                )
                for j, key in enumerate(("e", "g", "h0")):
                    self.assertAlmostEqual(
                        r.final_sensitivity[0][j], float(exact["dx"][key]), delta=1e-11
                    )
                    self.assertAlmostEqual(
                        r.final_sensitivity[1][j], float(exact["dv"][key]), delta=1e-11
                    )
                    # before the reset the velocity is -g t1, after it e g t1:
                    # the jump of the sensitivity is the saltation of this map.
                    self.assertAlmostEqual(
                        r.reset_state_sensitivity[1][j],
                        float(exact["dvp"][key]),
                        delta=1e-11,
                    )
                    self.assertAlmostEqual(
                        r.reset_state_sensitivity[0][j], 0.0, delta=1e-11
                    )

    def test_jump_equals_the_saltation_matrix(self) -> None:
        """``S+ - S- = (R_x - I) d x-/dtheta + R_theta`` plus the time terms.

        For this reset ``R_x = diag(1, -e)``, ``R_t = 0`` and
        ``R_theta = (0, -v-)`` in the ``e`` column. With ``x-`` the event state
        and ``dx-/dtheta`` its total derivative the jump is checked entry by
        entry against that formula computed from the record's own event
        sensitivity: this is the structure of the jump, the values are
        checked against the closed form in the test above.
        """
        r = self.forward(BALL_THETA, 0.04, float(BALL_T))
        e = BALL_THETA[0]
        v_minus = r.event_state[1]
        for j in range(3):
            expected_pos = r.event_state_sensitivity[0][j]
            expected_vel = -e * r.event_state_sensitivity[1][j]
            if j == 0:
                expected_vel += -v_minus
            self.assertAlmostEqual(
                r.reset_state_sensitivity[0][j], expected_pos, delta=1e-12
            )
            self.assertAlmostEqual(
                r.reset_state_sensitivity[1][j], expected_vel, delta=1e-12
            )

    def test_reverse_gradient_and_adjoint_jump_are_exact(self) -> None:
        """The gradient of ``x(T)``, ``mu`` and the reset cotangent, by hand.

        ``J = x(T)``. The cotangent after the reset is
        ``dJ/dy+ = (1, s)`` with ``s = T - t1``. The multiplier is
        ``mu = (J_t + J_x v) / r`` with ``J_t = -v(T)``,
        ``J_x v = v- + e g s`` and ``r = -g t1``, so that
        ``mu = (1 + e) (v- + g s) / r``.
        """
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        for step in (0.04, 0.11, 0.0625, 0.5, 1.0):
            with self.subTest(step=step):
                r = rk4_event_reset_adjoint_gradient(
                    ball_rhs,
                    ball_event,
                    ball_reset,
                    lambda x, th: x[0],
                    BALL_THETA,
                    [BALL_THETA[2], 0.0],
                    step=step,
                    final_time=float(BALL_T),
                    initial_sensitivity=BALL_Y0_SENSITIVITY,
                )
                self.assertAlmostEqual(r.objective, float(exact["x"]), delta=1e-12)
                for j, key in enumerate(("e", "g", "h0")):
                    self.assertAlmostEqual(
                        r.gradient[j], float(exact["dx"][key]), delta=1e-11, msg=key
                    )
                s = exact["s"]
                self.assertAlmostEqual(r.reset_adjoint[0], 1.0, delta=1e-12)
                self.assertAlmostEqual(r.reset_adjoint[1], float(s), delta=1e-12)
                v_minus = -BALL_G * BALL_T1
                rate = -BALL_G * BALL_T1
                mu = (1 + BALL_E) * (v_minus + BALL_G * s) / rate
                self.assertAlmostEqual(r.event_multiplier, float(mu), delta=1e-11)

    def test_reverse_velocity_cost(self) -> None:
        """The gradient of ``v(T)`` against the hand derivation (restitution)."""
        exact = exact_ball(BALL_E, BALL_G, BALL_H0, BALL_T1, BALL_T)
        r = rk4_event_reset_adjoint_gradient(
            ball_rhs,
            ball_event,
            ball_reset,
            lambda x, th: x[1],
            BALL_THETA,
            [BALL_THETA[2], 0.0],
            step=0.05,
            final_time=float(BALL_T),
            initial_sensitivity=BALL_Y0_SENSITIVITY,
        )
        for j, key in enumerate(("e", "g", "h0")):
            self.assertAlmostEqual(
                r.gradient[j], float(exact["dv"][key]), delta=1e-11, msg=key
            )

    def test_irrational_impact_time_with_reset(self) -> None:
        """Gradient of ``x(T)`` for a height and gravity with irrational ``t1``."""
        e, g, h0, final = 0.8, 9.81, 2.3, 1.1
        exact = exact_ball_float(e, g, h0, final)
        self.assertLess(final - exact["t"], 2.0 * e * exact["t"])  # one impact
        r = rk4_event_reset_adjoint_gradient(
            ball_rhs,
            ball_event,
            ball_reset,
            lambda x, th: x[0],
            [e, g, h0],
            [h0, 0.0],
            step=0.06,
            final_time=final,
            initial_sensitivity=BALL_Y0_SENSITIVITY,
        )
        self.assertTrue(near(r.objective, exact["x"], 1e-11))
        for a, b in zip(r.gradient, exact["dx"], strict=True):
            self.assertTrue(near(a, b, 1e-9, 1e-12))

    def test_second_impact_is_refused(self) -> None:
        """A final time past the second impact is refused, never extrapolated."""
        with self.assertRaises(EventResetError):
            self.forward(BALL_THETA, 0.04, 1.5)


# ---------------------------------------------------------------------------
# Linear decay x' = -k x with the threshold x = c. theta = (k, c, x0).
# t* = ln(x0 / c) / k, dt*/dk = -t*/k, dt*/dc = -1 / (k c),
# dt*/dx0 = 1 / (k x0).
# ---------------------------------------------------------------------------

DECAY_THETA = [2.0, 0.5, 1.0]
DECAY_Y0_SENSITIVITY = [[0.0, 0.0, 1.0]]


def decay_rhs(t: Any, x: Any, th: Any) -> list[Any]:
    """Return ``-k x``.

    References:
        No mathematical equation is evaluated.

    """
    return [-th[0] * x[0]]


def decay_event(t: Any, x: Any, th: Any) -> Any:
    """Return ``x - c``.

    References:
        No mathematical equation is evaluated.

    """
    return x[0] - th[1]


def decay_exact(k: float, c: float, x0: float) -> tuple[float, list[float]]:
    """Return ``t*`` and ``dt*/d(k, c, x0)``.

    References:
        No mathematical equation is evaluated.

    """
    t = math.log(x0 / c) / k
    return t, [-t / k, -1.0 / (k * c), 1.0 / (k * x0)]


class DecayThresholdTests(unittest.TestCase):
    """A threshold crossing of an exponential decay, with discretisation error."""

    def errors(self, mode: str, step: float) -> tuple[float, float]:
        """Return the error of ``t*`` and of the worst ``dt*/dtheta`` entry.

        References:
            No mathematical equation is evaluated.

        """
        t, dt = decay_exact(*DECAY_THETA)
        r = rk4_event_sensitivity(
            decay_rhs,
            decay_event,
            DECAY_THETA,
            [DECAY_THETA[2]],
            step=step,
            initial_sensitivity=DECAY_Y0_SENSITIVITY,
            event_derivative=mode,
        )
        return abs(r.time - t), max(
            abs(a - b) for a, b in zip(r.time_sensitivity, dt, strict=True)
        )

    def test_small_step_agrees_with_the_closed_form(self) -> None:
        """At ``h = 0.01`` both derivative modes are within 1e-5 of the closed form."""
        for mode in ("locator", "flow"):
            time_error, derivative_error = self.errors(mode, 0.01)
            self.assertLess(time_error, 1e-9, mode)
            self.assertLess(derivative_error, 1e-5, mode)

    def test_error_decreases_with_the_step(self) -> None:
        """In the asymptotic range each halving cuts the derivative error.

        The locator derivative has the error order 3 (a factor 8 per halving),
        the flow derivative order 4 (a factor 16). The ladder ``h = 0.2, 0.1``
        is pre-asymptotic and the locator error is not monotone step by step
        (it depends on where the crossing falls in its step), so only the
        halvings ``0.05 -> 0.025 -> 0.0125`` are asserted. Measured ratios of
        those two halvings are 5.4 and 7.8 for the locator and 17.8 and 19.3
        for the flow; the bounds below leave a margin under them.
        """
        for mode, bound in (("locator", 4.0), ("flow", 12.0)):
            errors = [self.errors(mode, h)[1] for h in (0.05, 0.025, 0.0125)]
            ratios = [errors[0] / errors[1], errors[1] / errors[2]]
            with self.subTest(mode=mode, errors=errors, ratios=ratios):
                for ratio in ratios:
                    self.assertGreater(ratio, bound)

    def test_flow_mode_is_more_accurate_than_locator(self) -> None:
        """At ``h = 0.1`` the flow-mode derivative error is smaller."""
        self.assertLess(self.errors("flow", 0.1)[1], self.errors("locator", 0.1)[1])

    def test_adjoint_of_the_threshold_time(self) -> None:
        """The reverse gradient of the cost ``t*`` equals the closed form."""
        t, dt = decay_exact(*DECAY_THETA)
        r = rk4_event_adjoint_gradient(
            decay_rhs,
            decay_event,
            lambda tt, x, th: tt,
            DECAY_THETA,
            [DECAY_THETA[2]],
            step=0.01,
            initial_sensitivity=DECAY_Y0_SENSITIVITY,
        )
        self.assertAlmostEqual(r.objective, t, delta=1e-9)
        for a, b in zip(r.gradient, dt, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-5)

    def test_reset_to_a_level(self) -> None:
        """Decay to ``c``, reset to the level ``r``, decay on: ``x(T)`` and gradient.

        ``theta = (k, c, x0, r)``, ``x(T) = r exp(-k (T - t*))`` with
        ``t* = ln(x0 / c) / k``. The level ``r`` is above ``c`` and ``T`` is
        before the second crossing at ``t* + ln(r / c) / k``. Derivatives, by hand:
        ``d/dk = r e^{-k s} (-s + k dt*/dk)`` with ``s = T - t*`` and
        ``dt*/dk = -t*/k``; ``d/dc = r e^{-k s} k dt*/dc``;
        ``d/dx0 = r e^{-k s} k dt*/dx0``; ``d/dr = e^{-k s}``.
        """
        k, c, x0, level, final = 2.0, 0.5, 1.0, 0.9, 0.6
        t, dt = decay_exact(k, c, x0)
        s = final - t
        scale = level * math.exp(-k * s)
        expected_value = scale
        expected = [
            scale * (-s + k * dt[0]),
            scale * k * dt[1],
            scale * k * dt[2],
            math.exp(-k * s),
        ]
        sensitivity = [[0.0, 0.0, 1.0, 0.0]]
        gradients = []
        for step in (0.01, 0.005):
            r = rk4_event_reset_adjoint_gradient(
                decay_rhs,
                decay_event,
                lambda tt, x, th: [th[3]],
                lambda x, th: x[0],
                [k, c, x0, level],
                [x0],
                step=step,
                final_time=final,
                initial_sensitivity=sensitivity,
            )
            self.assertTrue(near(r.objective, expected_value, 1e-6))
            gradients.append(r.gradient)
            forward = rk4_event_reset_sensitivity(
                decay_rhs,
                decay_event,
                lambda tt, x, th: [th[3]],
                [k, c, x0, level],
                [x0],
                step=step,
                final_time=final,
                initial_sensitivity=sensitivity,
            )
            for a, b in zip(forward.final_sensitivity[0], r.gradient, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
        for a, b in zip(gradients[-1], expected, strict=True):
            self.assertTrue(near(a, b, 1e-4, 1e-6), (a, b))
        err = [
            max(abs(a - b) for a, b in zip(g, expected, strict=True)) for g in gradients
        ]
        self.assertLess(err[1], err[0])


# ---------------------------------------------------------------------------
# Transversality threshold on a tunable linear flow.
# x' = -1, g = x - c + s t with theta = (s,). The rate along the flow is
# g_t + g_x f = s - 1 = -eps, eps = 1 - s. The local scale of the rule is
# |g_t| + |g_x f| = s + 1 = 2 - eps. The crossing is refused when
# eps <= tol (2 - eps), i.e. when tol >= eps / (2 - eps).
# The state is linear in t, so RK4 and the Hermite cubic are exact and
# t* = (x0 - c) / eps, dt*/ds = (x0 - c) / eps^2.
# ---------------------------------------------------------------------------


def tunable_rhs(t: Any, x: Any, th: Any) -> list[Any]:
    """Return ``-1``.

    References:
        No mathematical equation is evaluated.

    """
    return [-1.0 + 0.0 * th[0]]


def tunable_event_with(c: float) -> Any:
    """Return the event ``x - c + s t``.

    References:
        No mathematical equation is evaluated.

    """

    def event(t: Any, x: Any, th: Any) -> Any:
        """Return ``x - c + s t``.

        References:
            No mathematical equation is evaluated.

        """
        return x[0] - c + th[0] * t

    return event


class TransversalityThresholdTests(unittest.TestCase):
    """The refusal rule, its threshold and the amplification below it."""

    EPS = 0.01
    X0 = 2.0
    C = 1.0

    def run_event(self, tol: float) -> Any:
        """Return the event record for the rate ``-EPS`` and tolerance ``tol``.

        References:
            No mathematical equation is evaluated.

        """
        return rk4_event_sensitivity(
            tunable_rhs,
            tunable_event_with(self.C),
            [1.0 - self.EPS],
            [self.X0],
            step=1.0,
            transversality_tolerance=tol,
            max_steps=1000,
        )

    def test_accepted_crossing_has_the_closed_form_derivative(self) -> None:
        """``t* = (x0 - c)/eps`` and ``dt*/ds = (x0 - c)/eps^2``, an amplification."""
        r = self.run_event(1e-3)
        self.assertAlmostEqual(r.time, (self.X0 - self.C) / self.EPS, delta=1e-9)
        self.assertAlmostEqual(r.event_rate, -self.EPS, delta=1e-12)
        self.assertTrue(
            near(r.time_sensitivity[0], (self.X0 - self.C) / self.EPS**2, 1e-9)
        )
        # the derivative is 1e4 although every entry of the model is O(1):
        # the rate threshold is a refusal rule, not an accuracy statement.
        self.assertGreater(abs(r.time_sensitivity[0]), 9e3)

    def test_threshold_is_where_the_rule_says(self) -> None:
        """Refused iff ``tol >= eps / (2 - eps)``, here ``0.0050251...``."""
        edge = self.EPS / (2.0 - self.EPS)
        self.run_event(edge * 0.99)  # accepted
        with self.assertRaises(NonTransversalEventError):
            self.run_event(edge * 1.01)
        with self.assertRaises(NonTransversalEventError):
            self.run_event(0.5)

    def test_vanishing_rate_never_crosses(self) -> None:
        """For ``s = 1`` the rate is zero and ``g`` is constant: no event, no value."""
        with self.assertRaises(EventNotFoundError):
            rk4_event_sensitivity(
                tunable_rhs,
                tunable_event_with(self.C),
                [1.0],
                [self.X0],
                step=1.0,
                max_steps=50,
            )

    def test_adjoint_refuses_the_same_crossing(self) -> None:
        """The reverse route applies the same rule at the same threshold."""
        edge = self.EPS / (2.0 - self.EPS)

        def run(tol: float) -> Any:
            """Return the reverse record at tolerance ``tol``."""
            return rk4_event_adjoint_gradient(
                tunable_rhs,
                tunable_event_with(self.C),
                lambda t, x, th: t,
                [1.0 - self.EPS],
                [self.X0],
                step=1.0,
                transversality_tolerance=tol,
                max_steps=1000,
            )

        r = run(edge * 0.99)
        self.assertTrue(near(r.gradient[0], (self.X0 - self.C) / self.EPS**2, 1e-9))
        with self.assertRaises(NonTransversalEventError):
            run(edge * 1.01)


# ---------------------------------------------------------------------------
# Grazing. A body thrown up with the apex height c - clearance... The event
# g = c - x is positive at the start. With initial velocity v0 the apex is
# x = v0^2 / (2 G); the apex reaches the threshold c exactly when
# v0 = sqrt(2 G c).
# ---------------------------------------------------------------------------

GRAVITY = 8.0
THRESHOLD = 1.0


def toss_rhs(t: Any, x: Any, th: Any) -> list[Any]:
    """Return ``(v, -8)``.

    References:
        No mathematical equation is evaluated.

    """
    return [x[1], -GRAVITY + 0.0 * th[0]]


def toss_event(t: Any, x: Any, th: Any) -> Any:
    """Return ``c - x`` with ``theta = (c,)``.

    References:
        No mathematical equation is evaluated.

    """
    return th[0] - x[0]


def toss_velocity(overshoot: float) -> float:
    """Return the launch velocity whose apex passes the threshold by ``overshoot``.

    References:
        No mathematical equation is evaluated.

    """
    return math.sqrt(2.0 * GRAVITY * (THRESHOLD + overshoot))


class GrazingTests(unittest.TestCase):
    """Touching the threshold is refused; a deep crossing is a normal event."""

    def toss(self, overshoot: float, step: float, **options: Any) -> Any:
        """Return the event record of the toss.

        References:
            No mathematical equation is evaluated.

        """
        options.setdefault("max_steps", 500)
        return rk4_event_sensitivity(
            toss_rhs,
            toss_event,
            [THRESHOLD],
            [0.0, toss_velocity(overshoot)],
            step=step,
            **options,
        )

    def test_exact_touch_is_refused(self) -> None:
        """The apex equals the threshold: ``g`` touches zero, refused."""
        for step in (0.01, 0.02, 0.0625, 0.03, 0.07):
            with self.subTest(step=step), self.assertRaises(NonTransversalEventError):
                self.toss(0.0, step)

    def test_touch_is_refused_in_every_route(self) -> None:
        """The reverse and reset routes refuse the same touch."""
        y0 = [0.0, toss_velocity(0.0)]
        with self.assertRaises(NonTransversalEventError):
            rk4_event_adjoint_gradient(
                toss_rhs,
                toss_event,
                lambda t, x, th: t,
                [THRESHOLD],
                y0,
                step=0.01,
                max_steps=500,
            )
        with self.assertRaises(NonTransversalEventError):
            rk4_event_reset_sensitivity(
                toss_rhs,
                toss_event,
                lambda t, x, th: [x[0], -x[1]],
                [THRESHOLD],
                y0,
                step=0.01,
                final_time=1.0,
                max_steps=500,
            )
        with self.assertRaises(NonTransversalEventError):
            rk4_event_reset_adjoint_gradient(
                toss_rhs,
                toss_event,
                lambda t, x, th: [x[0], -x[1]],
                lambda x, th: x[0],
                [THRESHOLD],
                y0,
                step=0.01,
                final_time=1.0,
                max_steps=500,
            )

    def test_dip_inside_one_step_is_unresolved(self) -> None:
        """Both crossings inside one step: refused as unresolved, not as an event.

        With the step 1.0 the grid values of ``g`` are both positive; the
        interpolated minimum is below zero by far more than the band.
        """
        with self.assertRaises(UnresolvedEventError):
            self.toss(1e-3, 1.0)

    def test_near_miss_is_not_an_event(self) -> None:
        """An apex 1e-3 short of the threshold never crosses: not found."""
        with self.assertRaises(EventNotFoundError):
            self.toss(-1e-3, 0.01)

    def test_resolved_shallow_crossing_is_amplified_not_hidden(self) -> None:
        """A crossing resolved by the grid is an event with the true derivative.

        With the overshoot ``1e-9`` the first crossing is at
        ``t* = v0/G - sqrt(2 d / G)`` with ``d`` the overshoot (``x = c``
        solved for the first root). Its derivative with respect to ``c`` is
        ``-1 / (x'(t*)) * (-1) `` in the convention ``g = c - x``:
        ``dt*/dc = 1 / x'(t*)`` where ``x'(t*) = sqrt(2 G d)``. The rate is
        ``-x'(t*)``; it is far below the grid rates, so the derivative is
        about ``8e3``, and tightening the tolerance past the ratio refuses.
        """
        overshoot = 1e-9
        v0 = toss_velocity(overshoot)
        speed = math.sqrt(2.0 * GRAVITY * overshoot)  # x'(t*) at the first root
        first = (v0 - speed) / GRAVITY
        r = self.toss(overshoot, 0.01)
        self.assertAlmostEqual(r.time, first, delta=1e-9)
        self.assertTrue(near(r.event_rate, -speed, 1e-4))
        self.assertTrue(near(r.time_sensitivity[0], 1.0 / speed, 1e-4))
        self.assertGreater(r.time_sensitivity[0], 5e3)
        # the rule compares the rate with the rates at the ends of the step
        # (about 0.08 in magnitude): a tolerance above their ratio refuses.
        with self.assertRaises(NonTransversalEventError):
            self.toss(overshoot, 0.01, transversality_tolerance=0.01)

    def test_deep_crossing_has_the_closed_form_derivative(self) -> None:
        """A clear crossing: ``t*`` and ``dt*/dc`` against the quadratic's root."""
        v0 = 6.0
        # x = v0 t - G t^2 / 2 = c, first root.
        c = 2.0
        root = (v0 - math.sqrt(v0 * v0 - 2.0 * GRAVITY * c)) / GRAVITY
        speed = v0 - GRAVITY * root
        r = rk4_event_sensitivity(
            toss_rhs, toss_event, [c], [0.0, v0], step=0.01, max_steps=500
        )
        self.assertAlmostEqual(r.time, root, delta=1e-12)
        self.assertTrue(near(r.time_sensitivity[0], 1.0 / speed, 1e-11))
        self.assertTrue(near(r.event_rate, -speed, 1e-11))


if __name__ == "__main__":
    unittest.main()
