"""Tests for a state reset at the located event of a fixed-step RK4 flow.

Expected values come from routes that do not use the code under test:

- the closed form of a bouncing ball with a coefficient of restitution (the
  flow is a quadratic, which RK4 and the cubic Hermite interpolant reproduce,
  so the discrete object equals the exact one to rounding and there is no
  discretisation error), and the closed form of a bouncing ball with linear
  drag, written with exponentials and a Newton root, differentiated by a
  complex step (the discretisation error of the discrete object against it
  is measured separately, on a ladder of steps);
- a complex-step derivative of an independent implementation of the whole
  discrete object (own RK4, own Hermite cubic, real bisection followed by
  complex Newton steps for the root, own reset and own post-reset RK4 with the
  step ``(T - t*)/N``), which is the derivative of the discrete object to
  rounding and shares no code with the module;
- central differences of the same discrete objective, built from
  :func:`probstat.numerics.integrate_to_event` (RK4, Hermite location) and an
  own RK4 after the reset;
- the forward route against the reverse route on the same object.

The bit-identity tests freeze the existing event routes against digests of
their results taken from the base commit (arithmetic-only models, so no
library function enters the hashes), because the reverse route's body was
moved into a shared private function.
"""

from __future__ import annotations

import cmath
import hashlib
import json
import math
import unittest
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

from probstat.numerics import (
    EventResetAdjointGradient,
    EventResetError,
    EventResetSensitivity,
    ExactOnlyProvider,
    GradientProvider,
    NonTransversalEventError,
    Rk4EventResetAdjointProvider,
    admath,
    integrate_to_event,
    rk4_adjoint_gradient,
    rk4_event_adjoint_gradient,
    rk4_event_reset_adjoint_gradient,
    rk4_event_reset_sensitivity,
    rk4_event_sensitivity,
)

Vector = Sequence[Any]

EPS = 1e-30


def close(a: float, b: float, rel: float, floor: float = 1.0) -> bool:
    """Return whether ``|a - b| <= rel * max(|a|, |b|, floor)``.

    References:
        [EQ-NUM-ODE-010]. No mathematical equation is evaluated.

    """
    return abs(a - b) <= rel * max(abs(a), abs(b), floor)


# ---------------------------------------------------------------------------
# Models. ``lib`` is ``admath`` for the library, ``cmath`` for the oracle and
# ``math`` for the central differences, so one text serves all three routes.
# ---------------------------------------------------------------------------


def ball_model(lib: Any) -> SimpleNamespace:
    """Return the bouncing ball with ``theta = (e, g, h0)``.

    The state is ``(height, velocity)``; the event is the height; the reset
    reverses the velocity and scales it by the restitution ``e``.

    References:
        [EQ-NUM-ODE-010].

    """
    return SimpleNamespace(
        rhs=lambda t, x, th: [x[1], -th[1]],
        event=lambda t, x, th: x[0],
        reset=lambda t, x, th: [x[0], -th[0] * x[1]],
        cost=lambda x, th: x[0] + 0.3 * x[1] + 0.1 * th[0],
        y0=lambda th: [th[2], 0.0],
        sensitivity=[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
    )


def hybrid_model(lib: Any) -> SimpleNamespace:
    """Return a forced pendulum with a time-dependent event and reset.

    ``theta = (a, b, k, e)``: ``x'' = -a sin x - b x' + k cos t``, the event
    ``x - 0.2 + 0.05 t`` (it depends on ``t``), the reset
    ``(x + 0.1 e, -e x' + 0.05 t)`` (it depends on ``t`` and ``theta``).

    References:
        [EQ-NUM-ODE-010].

    """
    return SimpleNamespace(
        rhs=lambda t, x, th: [
            x[1],
            -th[0] * lib.sin(x[0]) - th[1] * x[1] + th[2] * lib.cos(t),
        ],
        event=lambda t, x, th: x[0] - 0.2 + 0.05 * t,
        reset=lambda t, x, th: [x[0] + 0.1 * th[3], -th[3] * x[1] + 0.05 * t],
        cost=lambda x, th: x[0] * x[0] + 0.3 * x[1] + 0.1 * th[0] * th[3],
        y0=lambda th: [1.0, -0.5],
        sensitivity=None,
    )


def drag_model(lib: Any) -> SimpleNamespace:
    """Return the bouncing ball with linear drag, ``theta = (e, g, c)``.

    References:
        [EQ-NUM-ODE-010].

    """
    return SimpleNamespace(
        rhs=lambda t, x, th: [x[1], -th[1] - th[2] * x[1]],
        event=lambda t, x, th: x[0],
        reset=lambda t, x, th: [x[0], -th[0] * x[1]],
        cost=lambda x, th: x[0] + 0.3 * x[1],
        y0=lambda th: [2.0, 0.0],
        sensitivity=None,
    )


BALL_THETA = [0.8, 9.81, 2.0]
HYBRID_THETA = [1.5, 0.3, 0.4, 0.7]
DRAG_THETA = [0.8, 9.81, 0.5]


# ---------------------------------------------------------------------------
# Independent implementation of the discrete object (complex-step capable).
# ---------------------------------------------------------------------------


def rk4_step(
    rhs: Callable[..., Vector], t: Any, x: Vector, h: Any, th: Vector
) -> list[Any]:
    """Return one RK4 step (own arithmetic, complex capable).

    References:
        [EQ-NUM-ODE-001]. The Runge-Kutta step is evaluated.

    """
    k1 = list(rhs(t, x, th))
    k2 = list(rhs(t + h / 2, [a + h / 2 * k for a, k in zip(x, k1, strict=True)], th))
    k3 = list(rhs(t + h / 2, [a + h / 2 * k for a, k in zip(x, k2, strict=True)], th))
    k4 = list(rhs(t + h, [a + h * k for a, k in zip(x, k3, strict=True)], th))
    return [
        a + h / 6 * (p + 2 * q + 2 * r + w)
        for a, p, q, r, w in zip(x, k1, k2, k3, k4, strict=True)
    ]


def reference_run(
    model: SimpleNamespace,
    theta: Sequence[Any],
    h: float,
    final_time: float,
    after: int | None = None,
    t0: float = 0.0,
) -> tuple[Any, list[Any], list[Any], int]:
    """Return ``(t*, x^-, x(T), N)`` of the discrete object, complex capable.

    Own RK4 until the real part of ``g`` is not positive, own cubic Hermite
    interpolant, a real bisection of the real part of ``g`` on it followed by
    complex Newton steps (fixed real slope) for the root, the reset, and ``N``
    own RK4 steps of size ``(T - t*)/N`` after it. Nothing here uses ``probstat``.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-010]. The discrete
        object is evaluated.

    """
    th = list(theta)
    x = [complex(v) for v in model.y0(th)]
    f_old = list(model.rhs(t0, x, th))
    n = 0
    while True:
        t = t0 + n * h
        x_new = rk4_step(model.rhs, t, x, h, th)
        f_new = list(model.rhs(t + h, x_new, th))
        n += 1
        if model.event(t + h, x_new, th).real <= 0.0:
            break
        x, f_old = x_new, f_new
    x_end = x_new

    def on_cubic(s: Any) -> Any:
        """Return ``g`` on the cubic Hermite interpolant at fraction ``s``."""
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        state = [
            h00 * a + h10 * h * da + h01 * b + h11 * h * db
            for a, da, b, db in zip(x, f_old, x_end, f_new, strict=True)
        ]
        return model.event(t + s * h, state, th)

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if on_cubic(mid).real > 0.0:
            lo = mid
        else:
            hi = mid
    # Complex Newton with a fixed real slope (a central difference of the real
    # part): the fixed point is the exact complex root, whatever the slope.
    delta = 1e-6
    slope_g = (on_cubic(lo + delta).real - on_cubic(lo - delta).real) / (2 * delta)
    s1 = complex(lo)
    for _ in range(14):
        s1 = s1 - on_cubic(s1) / slope_g
    time = t + s1 * h
    h00 = 2 * s1**3 - 3 * s1**2 + 1
    h10 = s1**3 - 2 * s1**2 + s1
    h01 = -2 * s1**3 + 3 * s1**2
    h11 = s1**3 - s1**2
    minus = [
        h00 * a + h10 * h * da + h01 * b + h11 * h * db
        for a, da, b, db in zip(x, f_old, x_end, f_new, strict=True)
    ]
    state = list(model.reset(time, minus, th))
    count = (
        after if after is not None else max(1, math.ceil((final_time - time.real) / h))
    )
    h2 = (final_time - time) / count
    for k in range(count):
        state = rk4_step(model.rhs, time + k * h2, state, h2, th)
    return time, minus, state, count


def complex_gradient(
    model: SimpleNamespace,
    theta: Sequence[float],
    h: float,
    final_time: float,
    after: int | None = None,
    t0: float = 0.0,
) -> tuple[float, list[float], list[float], list[list[float]]]:
    """Return ``J``, ``dJ/dtheta``, ``dt*/dtheta`` and ``dx(T)/dtheta``.

    Every parameter in turn carries ``1e-30 i``; the cost is the model's own.

    References:
        [EQ-NUM-ODE-010]. The derivative of the discrete object is evaluated.

    """
    p = len(theta)
    grads: list[float] = []
    dts: list[float] = []
    columns: list[list[float]] = []
    value = 0.0
    for j in range(p):
        th = [complex(v, EPS if k == j else 0.0) for k, v in enumerate(theta)]
        time, _, state, _ = reference_run(model, th, h, final_time, after, t0)
        j_value = model.cost(state, th)
        value = j_value.real
        grads.append(j_value.imag / EPS)
        dts.append(time.imag / EPS)
        columns.append([a.imag / EPS for a in state])
    n = len(columns[0])
    return value, grads, dts, [[columns[j][i] for j in range(p)] for i in range(n)]


def float_objective(
    model: SimpleNamespace,
    theta: Sequence[float],
    h: float,
    final_time: float,
) -> float:
    """Return ``J`` of the discrete object with the library event integrator.

    The pre-reset part is :func:`integrate_to_event` (RK4, Hermite location);
    the post-reset part is the own RK4 above.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-010].

    """
    th = list(theta)
    solution = integrate_to_event(
        lambda t, y: model.rhs(t, y, th),
        model.y0(th),
        lambda t, y: model.event(t, y, th),
        step=h,
        max_steps=5000,
    )
    state = list(model.reset(solution.time, solution.state, th))
    count = max(1, math.ceil((final_time - solution.time) / h))
    h2 = (final_time - solution.time) / count
    for k in range(count):
        state = rk4_step(model.rhs, solution.time + k * h2, state, h2, th)
    return float(model.cost(state, th))


def central_difference(
    objective: Callable[[list[float]], float], theta: Sequence[float], delta: float
) -> list[float]:
    """Return the central difference of ``objective`` in every coordinate.

    References:
        [EQ-NUM-ODE-010]. A difference quotient is evaluated.

    """
    out = []
    for j in range(len(theta)):
        up = list(theta)
        down = list(theta)
        up[j] += delta
        down[j] -= delta
        out.append((objective(up) - objective(down)) / (2.0 * delta))
    return out


def library_gradient(
    model: SimpleNamespace,
    theta: Sequence[float],
    h: float,
    final_time: float,
    **options: Any,
) -> EventResetAdjointGradient:
    """Return the reverse-mode record of the library for a model.

    References:
        [EQ-NUM-ODE-010].

    """
    return rk4_event_reset_adjoint_gradient(
        model.rhs,
        model.event,
        model.reset,
        model.cost,
        theta,
        model.y0(list(theta)),
        step=h,
        final_time=final_time,
        initial_sensitivity=model.sensitivity,
        **options,
    )


def library_forward(
    model: SimpleNamespace,
    theta: Sequence[float],
    h: float,
    final_time: float,
    **options: Any,
) -> EventResetSensitivity:
    """Return the forward-mode record of the library for a model.

    References:
        [EQ-NUM-ODE-010].

    """
    return rk4_event_reset_sensitivity(
        model.rhs,
        model.event,
        model.reset,
        theta,
        model.y0(list(theta)),
        step=h,
        final_time=final_time,
        initial_sensitivity=model.sensitivity,
        **options,
    )


def forward_gradient(
    model: SimpleNamespace, record: EventResetSensitivity, theta: Sequence[float]
) -> list[float]:
    """Return ``psi_x' S + psi_theta`` of the forward record by a complex step.

    The partial derivatives of the cost are taken by a complex step in the
    test, so the contraction is independent of the library.

    References:
        [EQ-NUM-ODE-010]. The chain rule through the cost is evaluated.

    """
    n, p = len(record.final_state), len(theta)
    x = list(record.final_state)
    out = []
    for j in range(p):
        th = [complex(v, EPS if k == j else 0.0) for k, v in enumerate(theta)]
        explicit = model.cost([complex(v) for v in x], th).imag / EPS
        total = explicit
        for i in range(n):
            xs = [complex(v, EPS if k == i else 0.0) for k, v in enumerate(x)]
            dpsi = model.cost(xs, [complex(v) for v in theta]).imag / EPS
            total += dpsi * record.final_sensitivity[i][j]
        out.append(total)
    return out


# ---------------------------------------------------------------------------
# Closed forms.
# ---------------------------------------------------------------------------


def quadratic_ball(theta: Sequence[Any], final_time: float) -> list[Any]:
    """Return ``(t*, x(T), v(T), y^+)`` of the exact bouncing ball (complex ok).

    ``t_1 = sqrt(2 h0/g)``, the rebound velocity ``e g t_1`` and the flight
    ``x = v^+ s - g s^2/2`` over ``s = T - t_1``.

    References:
        [EQ-NUM-ODE-010]. The closed form of the ball is evaluated.

    """
    e, g, h0 = theta
    t1 = cmath.sqrt(2 * h0 / g)
    s = final_time - t1
    v_plus = e * g * t1
    return [t1, v_plus * s - g * s * s / 2, v_plus - g * s, v_plus]


def drag_ball(theta: Sequence[Any], final_time: float) -> list[Any]:
    """Return ``(t*, x(T), v(T))`` of the exact bouncing ball with drag.

    ``v(t) = (g/c)(exp(-c t) - 1)``, ``x(t) = h0 + (g/c)((1 - exp(-c t))/c -
    t)`` with ``h0 = 2``; the root of ``x`` by a real bisection and complex
    Newton steps; after the bounce ``v^+ = -e v^-`` and the same flow with
    that velocity.

    References:
        [EQ-NUM-ODE-010]. The closed form of the ball with drag is evaluated.

    """
    e, g, c = theta
    h0 = 2.0

    def height(t: Any) -> Any:
        """Return ``x(t)``."""
        return h0 + (g / c) * ((1 - cmath.exp(-c * t)) / c - t)

    def height_rate(t: Any) -> Any:
        """Return ``v(t)``."""
        return (g / c) * (cmath.exp(-c * t) - 1)

    lo, hi = 0.0, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if height(mid + 0j * c).real > 0.0:
            lo = mid
        else:
            hi = mid
    t1 = complex(lo) + 0 * c
    for _ in range(20):
        t1 = t1 - height(t1) / height_rate(t1)
    v_minus = height_rate(t1)
    v_plus = -e * v_minus
    s = final_time - t1
    a = v_plus + g / c
    x_end = (a / c) * (1 - cmath.exp(-c * s)) - (g / c) * s
    v_end = a * cmath.exp(-c * s) - g / c
    return [t1, x_end, v_end]


def exact_gradient(
    function: Callable[[list[Any]], Any], theta: Sequence[float]
) -> list[float]:
    """Return the complex-step gradient of a closed form (a scalar function).

    References:
        [EQ-NUM-ODE-010]. A complex-step derivative is evaluated.

    """
    out = []
    for j in range(len(theta)):
        th = [complex(v, EPS if k == j else 0.0) for k, v in enumerate(theta)]
        out.append(function(th).imag / EPS)
    return out


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


class TestQuadraticBall(unittest.TestCase):
    """The bouncing ball with restitution against its closed form."""

    T = 1.5
    H = 0.05

    def test_forward_matches_the_closed_form(self) -> None:
        """Time, states, ``dt*/dtheta`` and ``dx(T)/dtheta`` equal the closed form."""
        model = ball_model(admath)
        record = library_forward(model, BALL_THETA, self.H, self.T)
        t1, x_end, v_end, v_plus = quadratic_ball(BALL_THETA, self.T)
        self.assertTrue(close(record.event_time, t1.real, 1e-13))
        self.assertTrue(close(record.final_state[0], x_end.real, 1e-12))
        self.assertTrue(close(record.final_state[1], v_end.real, 1e-12))
        self.assertTrue(close(record.reset_state[1], v_plus.real, 1e-12))
        self.assertAlmostEqual(record.reset_state[0], 0.0, delta=1e-12)
        pieces = {
            "t": lambda th: quadratic_ball(th, self.T)[0],
            "x": lambda th: quadratic_ball(th, self.T)[1],
            "v": lambda th: quadratic_ball(th, self.T)[2],
            "vp": lambda th: quadratic_ball(th, self.T)[3],
        }
        dt = exact_gradient(pieces["t"], BALL_THETA)
        dx = exact_gradient(pieces["x"], BALL_THETA)
        dv = exact_gradient(pieces["v"], BALL_THETA)
        dvp = exact_gradient(pieces["vp"], BALL_THETA)
        for j in range(3):
            self.assertTrue(close(record.time_sensitivity[j], dt[j], 1e-11))
            self.assertTrue(close(record.final_sensitivity[0][j], dx[j], 1e-11))
            self.assertTrue(close(record.final_sensitivity[1][j], dv[j], 1e-11))
            self.assertTrue(close(record.reset_state_sensitivity[1][j], dvp[j], 1e-11))
            self.assertAlmostEqual(
                record.reset_state_sensitivity[0][j], 0.0, delta=1e-11
            )
            self.assertAlmostEqual(
                record.event_state_sensitivity[0][j], 0.0, delta=1e-11
            )

    def test_reverse_matches_the_closed_form(self) -> None:
        """The gradient of a terminal cost equals the closed-form chain rule."""
        model = ball_model(admath)

        def objective(th: list[Any]) -> Any:
            """Return ``psi`` of the closed form."""
            _, x_end, v_end, _ = quadratic_ball(th, self.T)
            return model.cost([x_end, v_end], th)

        record = library_gradient(model, BALL_THETA, self.H, self.T)
        self.assertTrue(close(record.objective, objective(BALL_THETA).real, 1e-12))
        for a, b in zip(
            record.gradient, exact_gradient(objective, BALL_THETA), strict=True
        ):
            self.assertTrue(close(a, b, 1e-11))
        # dJ/dx_0 is dJ/dh0 here: the initial height is the third parameter.
        self.assertTrue(close(record.initial_adjoint[0], record.gradient[2], 1e-11))

    def test_forward_equals_reverse(self) -> None:
        """Forward and reverse agree to near rounding on the same object."""
        model = ball_model(admath)
        forward = library_forward(model, BALL_THETA, self.H, self.T)
        reverse = library_gradient(model, BALL_THETA, self.H, self.T)
        chained = forward_gradient(model, forward, BALL_THETA)
        for a, b in zip(chained, reverse.gradient, strict=True):
            self.assertTrue(close(a, b, 1e-12))
        self.assertEqual(forward.event_time, reverse.event_time)
        self.assertEqual(forward.steps_after, reverse.steps_after)
        self.assertEqual(forward.final_state, reverse.final_state)

    def test_the_post_reset_step_depends_on_the_event_time(self) -> None:
        """The step ``(T - t*)/N`` is a function of ``theta`` and is differentiated.

        With ``N`` fixed the whole flow after the reset is a function of the
        post-reset start time; a gradient that held the step fixed would miss
        the term, and the closed form here reveals it: the derivative of
        ``x(T)`` with respect to ``g`` changes by an amount far above rounding
        when the step is held fixed.
        """
        model = ball_model(admath)
        record = library_forward(model, BALL_THETA, self.H, self.T)
        t1 = record.event_time
        # Closed-form pieces by hand: x(T) = e g t1 s - g s^2/2, s = T - t1.
        e, g, h0 = BALL_THETA
        s = self.T - t1
        dt_dg = -t1 / (2.0 * g)
        by_hand = (
            e * t1 * s
            + e * g * dt_dg * s
            - e * g * t1 * dt_dg
            - s * s / 2.0
            + g * s * dt_dg
        )
        self.assertTrue(close(record.final_sensitivity[0][1], by_hand, 1e-11))

    def test_saltation_matrix_of_the_exact_ball(self) -> None:
        """The jump of the flow sensitivity equals the saltation matrix.

        For the exact ball (``x'' = -g``, ``g_event = x``, reset
        ``(x, -e v)``) the derivative of ``x(T)`` with respect to the initial
        height is ``Phi_y Sigma D`` with ``D = (1, 0)``, ``Phi_y = [[1, s],
        [0, 1]]`` (``s = T - t*``) and the saltation matrix of the module
        derivation, ``Sigma = R_x + (f+ - R_x f- - R_t) g_x / (g_t + g_x f-)``,
        written out by hand here: its first column is ``(-e, (1 + e) / t*)``,
        so ``dx(T)/dh0 = -e + (1 + e) s / t*``.
        """
        model = ball_model(admath)
        record = library_forward(model, BALL_THETA, self.H, self.T)
        e = BALL_THETA[0]
        t_star = record.event_time
        s = self.T - t_star
        self.assertTrue(
            close(record.final_sensitivity[0][2], -e + (1 + e) * s / t_star, 1e-11)
        )
        # The rebound velocity e g t* has dt*/dh0 = 1/(g t*), so d v+/dh0 = e/t*.
        self.assertTrue(close(record.reset_state_sensitivity[1][2], e / t_star, 1e-11))

    def test_event_state_has_no_height_derivative(self) -> None:
        """The event ``g = x_0`` pins the event height: its derivative is zero."""
        model = ball_model(admath)
        record = library_forward(model, BALL_THETA, self.H, self.T)
        for j in range(3):
            self.assertAlmostEqual(
                record.event_state_sensitivity[0][j], 0.0, delta=1e-12
            )
        # The rebound velocity depends on all three parameters.
        self.assertGreater(abs(record.reset_state_sensitivity[1][0]), 1.0)

    def test_after_steps_overrides_the_default_count(self) -> None:
        """An explicit ``after_steps`` is used, and the result stays exact."""
        model = ball_model(admath)
        default = library_forward(model, BALL_THETA, self.H, self.T)
        self.assertEqual(
            default.steps_after,
            math.ceil((self.T - default.event_time) / self.H),
        )
        self.assertAlmostEqual(
            default.step_after * default.steps_after,
            self.T - default.event_time,
            delta=1e-13,
        )
        coarse = library_forward(model, BALL_THETA, self.H, self.T, after_steps=3)
        self.assertEqual(coarse.steps_after, 3)
        # A quadratic flow is reproduced by RK4 whatever the step.
        for a, b in zip(coarse.final_state, default.final_state, strict=True):
            self.assertTrue(close(a, b, 1e-12))
        reverse = library_gradient(model, BALL_THETA, self.H, self.T, after_steps=3)
        self.assertEqual(reverse.steps_after, 3)
        for a, b in zip(
            reverse.gradient,
            library_gradient(model, BALL_THETA, self.H, self.T).gradient,
            strict=True,
        ):
            self.assertTrue(close(a, b, 1e-11))


class TestHybridModel(unittest.TestCase):
    """A forced pendulum with an event and a reset that depend on ``t``."""

    T = 2.8
    H = 0.05

    def test_forward_against_the_complex_step_oracle(self) -> None:
        """The forward sensitivities equal the derivative of the discrete object."""
        library = hybrid_model(admath)
        oracle = hybrid_model(cmath)
        record = library_forward(library, HYBRID_THETA, self.H, self.T)
        _, grads, dts, columns = complex_gradient(
            oracle, HYBRID_THETA, self.H, self.T, record.steps_after
        )
        for j in range(4):
            self.assertTrue(close(record.time_sensitivity[j], dts[j], 1e-13))
            for i in range(2):
                self.assertTrue(
                    close(record.final_sensitivity[i][j], columns[i][j], 1e-13)
                )
        chained = forward_gradient(library, record, HYBRID_THETA)
        for a, b in zip(chained, grads, strict=True):
            self.assertTrue(close(a, b, 1e-13))

    def test_reverse_against_the_complex_step_oracle(self) -> None:
        """The reverse gradient equals the derivative of the discrete object."""
        library = hybrid_model(admath)
        oracle = hybrid_model(cmath)
        record = library_gradient(library, HYBRID_THETA, self.H, self.T)
        value, grads, _, _ = complex_gradient(
            oracle, HYBRID_THETA, self.H, self.T, record.steps_after
        )
        self.assertTrue(close(record.objective, value, 1e-13))
        for a, b in zip(record.gradient, grads, strict=True):
            self.assertTrue(close(a, b, 1e-13))
        time, minus, state, count = reference_run(
            oracle, HYBRID_THETA, self.H, self.T, record.steps_after
        )
        self.assertEqual(count, record.steps_after)
        self.assertTrue(close(record.event_time, time.real, 1e-13))
        for a, b in zip(record.final_state, state, strict=True):
            self.assertTrue(close(a, b.real, 1e-13))

    def test_a_nonzero_start_time(self) -> None:
        """With ``t0 = 0.37`` both routes equal the oracle started at ``t0``."""
        library = hybrid_model(admath)
        oracle = hybrid_model(cmath)
        t0 = 0.37
        final_time = 3.1
        forward = library_forward(library, HYBRID_THETA, self.H, final_time, t0=t0)
        reverse = library_gradient(library, HYBRID_THETA, self.H, final_time, t0=t0)
        _, grads, dts, _ = complex_gradient(
            oracle, HYBRID_THETA, self.H, final_time, forward.steps_after, t0
        )
        for a, b in zip(reverse.gradient, grads, strict=True):
            self.assertTrue(close(a, b, 1e-13))
        for a, b in zip(forward.time_sensitivity, dts, strict=True):
            self.assertTrue(close(a, b, 1e-13))
        self.assertGreater(forward.event_time, t0)

    def test_forward_equals_reverse(self) -> None:
        """The two modes agree to near rounding."""
        model = hybrid_model(admath)
        forward = library_forward(model, HYBRID_THETA, self.H, self.T)
        reverse = library_gradient(model, HYBRID_THETA, self.H, self.T)
        chained = forward_gradient(model, forward, HYBRID_THETA)
        for a, b in zip(chained, reverse.gradient, strict=True):
            self.assertTrue(close(a, b, 1e-13))
        self.assertEqual(forward.event_time, reverse.event_time)
        self.assertEqual(forward.reset_state, reverse.reset_state)

    def test_central_differences_of_the_same_objective(self) -> None:
        """Both routes agree with central differences of the discrete objective."""
        model = hybrid_model(admath)
        plain = hybrid_model(math)
        record = library_gradient(model, HYBRID_THETA, self.H, self.T)
        reference = central_difference(
            lambda th: float_objective(plain, th, self.H, self.T), HYBRID_THETA, 1e-5
        )
        for a, b in zip(record.gradient, reference, strict=True):
            self.assertTrue(close(a, b, 1e-9))

    def test_gradient_is_bitwise_independent_of_the_checkpoint_interval(self) -> None:
        """Checkpoint intervals change the counts, not the numbers."""
        model = hybrid_model(admath)
        base = library_gradient(model, HYBRID_THETA, self.H, self.T)
        for interval in (2, 3, 7, 40, 500):
            other = library_gradient(
                model, HYBRID_THETA, self.H, self.T, checkpoint_interval=interval
            )
            self.assertEqual(other.gradient, base.gradient)
            self.assertEqual(other.objective, base.objective)
            self.assertEqual(other.initial_adjoint, base.initial_adjoint)
        small = library_gradient(
            model, HYBRID_THETA, self.H, self.T, checkpoint_interval=7
        )
        self.assertGreater(small.recomputed_steps, 0)
        self.assertLess(small.checkpoints_stored, base.checkpoints_stored)
        self.assertEqual(base.recomputed_steps, 0)

    def test_work_does_not_depend_on_the_number_of_parameters(self) -> None:
        """Extra unused parameters leave the evaluation counts unchanged."""
        model = hybrid_model(admath)
        few = library_gradient(model, HYBRID_THETA, self.H, self.T)
        more = rk4_event_reset_adjoint_gradient(
            lambda t, x, th: model.rhs(t, x, th[:4]),
            model.event,
            model.reset,
            lambda x, th: model.cost(x, th[:4]),
            [*HYBRID_THETA, 0.1, 0.2, 0.3, 0.4, 0.5],
            model.y0(HYBRID_THETA),
            step=self.H,
            final_time=self.T,
        )
        self.assertEqual(few.rhs_evaluations, more.rhs_evaluations)
        self.assertEqual(few.vjp_evaluations, more.vjp_evaluations)
        self.assertEqual(few.event_evaluations, more.event_evaluations)
        for a, b in zip(more.gradient[:4], few.gradient, strict=True):
            self.assertTrue(close(a, b, 1e-13))
        for value in more.gradient[4:]:
            self.assertEqual(value, 0.0)

    def test_screening_steps_are_reported(self) -> None:
        """The screening pass is the number of steps after the reset."""
        model = hybrid_model(admath)
        record = library_gradient(model, HYBRID_THETA, self.H, self.T)
        self.assertEqual(record.screening_steps, record.steps_after)
        forward = library_forward(model, HYBRID_THETA, self.H, self.T)
        self.assertEqual(forward.screening_steps, forward.steps_after)
        self.assertLess(forward.steps_before, 40)


class TestDiscretisationError(unittest.TestCase):
    """The ball with drag: the discrete gradient against the exact flow."""

    T = 1.2

    def exact(self) -> tuple[float, list[float]]:
        """Return the exact ``J`` and gradient of the ball with drag."""
        model = drag_model(cmath)

        def objective(th: list[Any]) -> Any:
            """Return ``psi`` of the closed form."""
            _, x_end, v_end = drag_ball(th, self.T)
            return model.cost([x_end, v_end], th)

        return objective(DRAG_THETA).real, exact_gradient(objective, DRAG_THETA)

    def test_orders_against_the_exact_flow(self) -> None:
        """``J`` is fourth order and its gradient third order, with a constant.

        The discrete gradient is not the gradient of the exact flow: it differs
        by the discretisation error. ``J`` follows the order of RK4 and of the
        Hermite cubic; the gradient is limited to third order by the time slope
        of the cubic, with a constant that oscillates with the fraction of the
        step at which ``t*`` falls. A least-squares slope over a few steps
        mixes the two and is not quoted; the ratios ``err_J / h^4`` and
        ``err_grad / h^3`` are bounded over a ladder, and ``err_grad / h^4``
        grows (the gradient is not fourth order).
        """
        model = drag_model(admath)
        value, gradient = self.exact()
        steps = [0.1, 0.07, 0.05, 0.035, 0.025, 0.0175, 0.0125, 0.00875, 0.00625]
        ratio_value = []
        ratio_gradient = []
        ratio_gradient_4 = []
        for h in steps:
            record = library_gradient(model, DRAG_THETA, h, self.T)
            error_j = abs(record.objective - value)
            error_g = max(
                abs(a - b) for a, b in zip(record.gradient, gradient, strict=True)
            )
            ratio_value.append(error_j / h**4)
            ratio_gradient.append(error_g / h**3)
            ratio_gradient_4.append(error_g / h**4)
        # Measured: err_J/h^4 in [4.4e-3, 1.2e-2], err_grad/h^3 in [5.5e-4, 6.3e-3].
        self.assertTrue(all(1e-3 < r < 3e-2 for r in ratio_value))
        self.assertTrue(all(1e-4 < r < 2e-2 for r in ratio_gradient))
        self.assertGreater(ratio_gradient_4[-1], 2.0 * ratio_gradient_4[0])

    def test_forward_matches_the_exact_flow_at_a_fine_step(self) -> None:
        """The forward sensitivities approach the exact ones as the step falls."""
        model = drag_model(admath)

        def pieces(th: list[Any]) -> list[Any]:
            """Return the closed-form final state."""
            return drag_ball(th, self.T)

        errors = []
        for h in (0.05, 0.0125):
            record = library_forward(model, DRAG_THETA, h, self.T)
            exact_x = exact_gradient(lambda th: pieces(th)[1], DRAG_THETA)
            errors.append(
                max(abs(record.final_sensitivity[0][j] - exact_x[j]) for j in range(3))
            )
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 1e-4)


class TestExistingRoutesAreUnchanged(unittest.TestCase):
    """Digests of the existing event routes taken from the base commit."""

    @staticmethod
    def rhs(t: float, x: Vector, th: Vector) -> list[Any]:
        """Return an arithmetic-only drag model."""
        return [x[1], -th[0] - th[1] * x[1] * x[1] * 0.5]

    @staticmethod
    def event(t: float, x: Vector, th: Vector) -> Any:
        """Return the height."""
        return x[0]

    @staticmethod
    def cost(t: Any, x: Vector, th: Vector) -> Any:
        """Return a cost with ``t``, ``x`` and ``theta`` dependence."""
        return x[1] * x[1] + 0.5 * t * x[0] + th[0] * th[1] + t * t

    @staticmethod
    def hexed(value: Any) -> Any:
        """Return a nested structure with floats as hexadecimal strings."""
        if isinstance(value, (list, tuple)):
            return [TestExistingRoutesAreUnchanged.hexed(v) for v in value]
        if isinstance(value, float):
            return value.hex()
        return value

    @staticmethod
    def digest(value: Any) -> str:
        """Return the SHA-256 of the JSON text of a hexadecimal structure."""
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()

    def test_forward_event_sensitivity(self) -> None:
        """Both derivative modes of ``rk4_event_sensitivity`` are unchanged."""
        expected = {
            "locator": (
                "39c43a793620ef2f98517d1f7691170e29a88e062bd94e5acd2cd268c5408338"
            ),
            "flow": "b47913950086354c08ae29bbb339f8fb71a82b9e36dc4fa49b5ec24180c0ae80",
        }
        for mode, digest in expected.items():
            r = rk4_event_sensitivity(
                self.rhs,
                self.event,
                [9.0, 0.3],
                [2.0, 0.5],
                step=0.07,
                event_derivative=mode,
                initial_sensitivity=[[0.0, 0.0], [0.0, 0.0]],
            )
            value = self.hexed(
                [
                    r.time,
                    r.state,
                    r.time_sensitivity,
                    r.total_state_sensitivity,
                    r.event_rate,
                    r.steps,
                    r.rhs_evaluations,
                    r.event_evaluations,
                ]
            )
            self.assertEqual(self.digest(value), digest, mode)

    def test_reverse_event_adjoint(self) -> None:
        """``rk4_event_adjoint_gradient`` is unchanged for two intervals."""
        expected = {
            1: "b4bb721cc86d7644c15869579d6e5fd109e1d5e8051034d35e559cc1f7483579",
            3: "0082e269fa8a4cb9246f4a25a07c50d4c7afb1f9f51b5c06ba65795fdad38f5e",
        }
        for interval, digest in expected.items():
            a = rk4_event_adjoint_gradient(
                self.rhs,
                self.event,
                self.cost,
                [9.0, 0.3],
                [2.0, 0.5],
                step=0.07,
                checkpoint_interval=interval,
            )
            value = self.hexed(
                [
                    a.objective,
                    a.gradient,
                    a.initial_adjoint,
                    a.event_time,
                    a.event_state,
                    a.event_rate,
                    a.event_multiplier,
                    a.steps,
                    a.rhs_evaluations,
                    a.vjp_evaluations,
                    a.event_evaluations,
                ]
            )
            self.assertEqual(self.digest(value), digest, interval)

    def test_user_derivatives_and_messages(self) -> None:
        """The user-derivative branches and four refusal messages are unchanged.

        Digests taken at the base commit of arithmetic-only models with
        ``vjp_y``, ``vjp_theta``, ``event_gradient``, ``jacobian_y``,
        ``jacobian_theta`` and an initial sensitivity. The search error keeps
        the type name ``RuntimeError`` for the comparison (it is now a subclass).
        """
        rhs, ev, cost = self.rhs, self.event, self.cost
        vjp_y = lambda t, x, th, w: [0.0, w[0] - w[1] * th[1] * x[1]]  # noqa: E731
        vjp_t = lambda t, x, th, w: [-w[1], -w[1] * x[1] * x[1] * 0.5]  # noqa: E731
        egrad = lambda t, x, th: (0.0, [1.0, 0.0], [0.0, 0.0])  # noqa: E731
        jy = lambda t, x, th: [[0.0, 1.0], [0.0, -th[1] * x[1]]]  # noqa: E731
        jt = lambda t, x, th: [[0.0, 0.0], [-1.0, -x[1] * x[1] * 0.5]]  # noqa: E731
        a = rk4_event_adjoint_gradient(
            rhs,
            ev,
            cost,
            [9.0, 0.3],
            [2.0, 0.5],
            step=0.07,
            vjp_y=vjp_y,
            vjp_theta=vjp_t,
            event_gradient=egrad,
            checkpoint_interval=2,
            initial_sensitivity=[[0.0, 0.1], [0.2, 0.0]],
        )
        reverse = self.hexed(
            [
                a.objective,
                a.gradient,
                a.initial_adjoint,
                a.event_time,
                a.event_state,
                a.event_rate,
                a.event_multiplier,
                a.steps,
                a.rhs_evaluations,
                a.vjp_evaluations,
                a.event_evaluations,
            ]
        )
        self.assertEqual(
            self.digest(reverse),
            "b2efa4ca294ed07e9c356dddd2ea7b98b92b19e7cdf81c1780f8680425bfe38f",
        )
        r = rk4_event_sensitivity(
            rhs,
            ev,
            [9.0, 0.3],
            [2.0, 0.5],
            step=0.07,
            jacobian_y=jy,
            jacobian_theta=jt,
            event_gradient=egrad,
        )
        forward = self.hexed(
            [
                r.time,
                r.state,
                r.time_sensitivity,
                r.total_state_sensitivity,
                r.event_rate,
                r.steps,
                r.rhs_evaluations,
                r.jacobian_evaluations,
                r.event_evaluations,
            ]
        )
        self.assertEqual(
            self.digest(forward),
            "f09a35766e72aaf81bd215a46d645d3c99672854cb3053072153cc8c5cc6e331",
        )
        never = lambda t, x, th: x[0] + 9.0  # noqa: E731
        calls = [
            lambda: rk4_event_adjoint_gradient(
                rhs, never, cost, [9.0, 0.3], [2.0, 0.5], step=0.07, max_steps=4
            ),
            lambda: rk4_event_sensitivity(
                rhs, never, [9.0, 0.3], [2.0, 0.5], step=0.07, max_steps=4
            ),
            lambda: rk4_event_adjoint_gradient(
                rhs, ev, cost, [9.0, 0.3], [0.0, 0.5], step=0.07
            ),
            lambda: rk4_event_adjoint_gradient(
                rhs, ev, cost, [9.0, 0.3], [2.0, 0.5], step=0.0
            ),
        ]
        messages = []
        for call in calls:
            try:
                call()
                messages.append("none")
            except Exception as error:
                name = (
                    "RuntimeError"
                    if isinstance(error, RuntimeError)
                    else type(error).__name__
                )
                messages.append(f"{name}: {error}")
        self.assertEqual(
            self.digest(messages),
            "2b78523a520fafc0f50995ada88b3fac50890eec24dd2a9ef22b9647fc98b814",
        )

    def test_plain_adjoint(self) -> None:
        """``rk4_adjoint_gradient`` is unchanged."""
        s = rk4_adjoint_gradient(
            self.rhs,
            [9.0, 0.3],
            [2.0, 0.5],
            step=0.05,
            steps=6,
            terminal_cost=lambda x, th: x[0] * x[1] + th[0],
        )
        value = self.hexed([s.objective, s.gradient, s.initial_adjoint, s.final_state])
        self.assertEqual(
            self.digest(value),
            "56a7bb9671c649cb87e191296be9d58f5099f542cb725b7e0ff9c93b179eb9a0",
        )


class TestRefusals(unittest.TestCase):
    """What the routes refuse, with the reason."""

    H = 0.05

    def both(
        self,
        model: SimpleNamespace,
        theta: Sequence[float],
        final_time: float,
        **options: Any,
    ) -> list[Callable[[], Any]]:
        """Return the two routes as thunks for the same inputs."""
        return [
            lambda: library_forward(model, theta, self.H, final_time, **options),
            lambda: library_gradient(model, theta, self.H, final_time, **options),
        ]

    def assert_reason(self, thunks: list[Callable[[], Any]], reason: str) -> None:
        """Assert that every thunk raises ``EventResetError`` with the reason."""
        for thunk in thunks:
            with self.assertRaises(EventResetError) as context:
                thunk()
            self.assertEqual(context.exception.reason, reason)

    def test_a_second_event_before_the_final_time(self) -> None:
        """A ball that bounces twice before ``T`` is refused (several resets)."""
        model = ball_model(admath)
        # t1 = 0.6385, rebound flight 2 e t1 = 1.02: second impact near 1.66.
        self.assert_reason(self.both(model, BALL_THETA, 2.5), "second-event")
        self.assert_reason(self.both(model, BALL_THETA, 1.7), "second-event")
        # Just before the second impact the same run is accepted.
        self.assertIsInstance(
            library_forward(model, BALL_THETA, self.H, 1.6), EventResetSensitivity
        )

    def test_a_second_crossing_on_the_grid(self) -> None:
        """A second crossing seen at a grid value is refused."""
        model = hybrid_model(admath)
        self.assert_reason(self.both(model, HYBRID_THETA, 4.0), "second-event")

    @staticmethod
    def bump(tc: float, amplitude: float) -> SimpleNamespace:
        """Return a flow whose event ``g`` has a narrow dip after the reset.

        ``x' = -0.1``, the reset adds one, and ``g = x - A / (1 + ((t -
        tc)/0.02)^2)``: a bump of width about ``0.02`` against a step of
        ``0.05``.
        """

        def event(t: Any, x: Vector, th: Vector) -> Any:
            """Return ``x - A / (1 + ((t - tc)/w)^2)``."""
            z = (t - tc) / 0.02
            return x[0] - amplitude / (1 + z * z)

        return SimpleNamespace(
            rhs=lambda t, x, th: [-th[0]],
            event=event,
            reset=lambda t, x, th: [x[0] + 1.0],
        )

    def run_bump(self, tc: float, amplitude: float) -> list[Callable[[], Any]]:
        """Return the two routes on the bump flow."""
        flow = self.bump(tc, amplitude)
        return [
            lambda: rk4_event_reset_sensitivity(
                flow.rhs,
                flow.event,
                flow.reset,
                [0.1],
                [0.05],
                step=0.05,
                final_time=3.0,
            ),
            lambda: rk4_event_reset_adjoint_gradient(
                flow.rhs,
                flow.event,
                flow.reset,
                lambda x, th: x[0],
                [0.1],
                [0.05],
                step=0.05,
                final_time=3.0,
            ),
        ]

    def test_the_in_step_dip_screen_is_a_heuristic(self) -> None:
        """The dip of the interpolated ``g`` inside one step is refused, with limits.

        ``tc = 2.00822`` puts a true double crossing inside one step and
        the interpolated ``g`` dips (the message says so): refused as a second
        event. The screen is a heuristic: with ``tc = 2.0`` the same bump has a
        true dip to about ``-0.15`` that the step does not resolve and the run
        is accepted; and a bump that never reaches zero (amplitude 0.8499) is
        refused at ``tc = 2.01233`` because the cubic through the end values
        dips. Both are pinned so that a change of the rule is seen.
        """
        for thunk in self.run_bump(2.00822, 1.0):
            with self.assertRaises(EventResetError) as context:
                thunk()
            self.assertEqual(context.exception.reason, "second-event")
            self.assertIn("dips", str(context.exception))
        for thunk in self.run_bump(2.0, 1.0):
            thunk()
        for thunk in self.run_bump(2.01233, 0.8499):
            with self.assertRaises(EventResetError) as context:
                thunk()
            self.assertIn("dips", str(context.exception))

    def test_a_touch_of_zero_after_the_reset(self) -> None:
        """An apex that touches the event surface after the reset is non-transversal.

        ``g = x (4.5 - x)^2`` with restitution 1.5 and initial height 2: the
        ball rebounds to exactly 4.5, where ``g`` touches zero. With the default
        band the dip of the cubic is refused as a pair of crossings; with a
        band as wide as the local values it is a touch.
        """
        rhs = lambda t, x, th: [x[1], -th[1]]  # noqa: E731
        event = lambda t, x, th: x[0] * (4.5 - x[0]) * (4.5 - x[0])  # noqa: E731
        reset = lambda t, x, th: [x[0], -th[0] * x[1]]  # noqa: E731
        theta = [1.5, 9.81, 2.0]
        for options in ({}, {"grazing_tolerance": 1.0}):
            expected = EventResetError if not options else NonTransversalEventError
            with self.assertRaises(expected):
                rk4_event_reset_sensitivity(
                    rhs,
                    event,
                    reset,
                    theta,
                    [2.0, 0.0],
                    step=0.02,
                    final_time=2.0,
                    **options,
                )
            with self.assertRaises(expected):
                rk4_event_reset_adjoint_gradient(
                    rhs,
                    event,
                    reset,
                    lambda x, th: x[0],
                    theta,
                    [2.0, 0.0],
                    step=0.02,
                    final_time=2.0,
                    **options,
                )

    def test_no_event_before_the_final_time(self) -> None:
        """A final time before the crossing: nothing resets."""
        model = ball_model(admath)
        self.assert_reason(
            self.both(model, BALL_THETA, 0.5), "no-event-before-final-time"
        )
        never = SimpleNamespace(**{**vars(model), "event": lambda t, x, th: x[0] + 5.0})
        self.assert_reason(
            self.both(never, BALL_THETA, 1.0), "no-event-before-final-time"
        )

    def test_a_cut_search_is_not_reported_as_no_event(self) -> None:
        """``max_steps`` smaller than the steps to ``T`` has its own reason."""
        model = ball_model(admath)
        self.assert_reason(
            self.both(model, BALL_THETA, 1.5, max_steps=5), "step-budget-exhausted"
        )
        # A budget that reaches T and finds nothing is still "no event".
        never = SimpleNamespace(**{**vars(model), "event": lambda t, x, th: x[0] + 5.0})
        self.assert_reason(
            self.both(never, BALL_THETA, 1.0, max_steps=1000),
            "no-event-before-final-time",
        )

    def test_errors_of_user_functions_are_not_mapped_to_a_refusal(self) -> None:
        """A ``RuntimeError`` from a user function keeps its type and message."""
        model = ball_model(admath)

        def raising(error: Exception) -> Callable[..., Any]:
            """Return a function that raises ``error``."""

            def function(*args: Any) -> Any:
                raise error

            return function

        for error in (
            RuntimeError("user failure"),
            NotImplementedError("user failure"),
            RecursionError("user failure"),
        ):
            cases = {
                "reset": SimpleNamespace(**{**vars(model), "reset": raising(error)}),
                "rhs": SimpleNamespace(**{**vars(model), "rhs": raising(error)}),
                "event": SimpleNamespace(**{**vars(model), "event": raising(error)}),
            }
            for name, flow in cases.items():
                for thunk in self.both(flow, BALL_THETA, 1.5):
                    with self.assertRaises(type(error), msg=name) as context:
                        thunk()
                    self.assertNotIsInstance(context.exception, EventResetError)
                    self.assertEqual(str(context.exception), "user failure")
        # The cost runs inside the reverse route only, after the event is found.
        with self.assertRaises(RuntimeError) as context:
            rk4_event_reset_adjoint_gradient(
                model.rhs,
                model.event,
                model.reset,
                raising(RuntimeError("cost failed")),
                BALL_THETA,
                [2.0, 0.0],
                step=self.H,
                final_time=1.5,
            )
        self.assertNotIsInstance(context.exception, EventResetError)
        self.assertEqual(str(context.exception), "cost failed")

    def test_an_event_at_the_final_time(self) -> None:
        """A crossing within the horizon margin of ``T`` is refused."""
        model = ball_model(admath)
        t1 = math.sqrt(2.0 * BALL_THETA[2] / BALL_THETA[1])
        self.assert_reason(self.both(model, BALL_THETA, t1), "event-at-final-time")
        self.assert_reason(
            self.both(model, BALL_THETA, t1 + 1e-9), "event-at-final-time"
        )
        self.assert_reason(
            self.both(model, BALL_THETA, t1 - 1e-9), "event-at-final-time"
        )
        # With a larger margin a nearby final time is refused too.
        self.assert_reason(
            self.both(model, BALL_THETA, t1 + 0.02, horizon_margin=0.5),
            "event-at-final-time",
        )

    def test_a_reset_that_returns_to_the_surface(self) -> None:
        """A sticking reset (zero restitution) and the identity reset are refused.

        These are degenerate resets: the state stays on the surface and the
        flow does not leave it. A real Zeno sequence is a different case, refused
        at its second impact (``test_a_zeno_sequence_is_refused_at_its_second_impact``).
        """
        model = ball_model(admath)
        sticky = [0.0, 9.81, 2.0]
        self.assert_reason(self.both(model, sticky, 1.5), "immediate-recrossing")
        identity = SimpleNamespace(
            **{**vars(model), "reset": lambda t, x, th: [x[0], x[1]]}
        )
        self.assert_reason(self.both(identity, BALL_THETA, 1.5), "immediate-recrossing")
        # A tiny rebound still leaves the surface (the rate is clear against
        # its own scale), so it is not an immediate re-crossing; the next
        # impact follows within the horizon and is refused as a second event.
        weak = [1e-9, 9.81, 2.0]
        self.assert_reason(self.both(model, weak, 1.5), "second-event")

    def test_a_zeno_sequence_is_refused_at_its_second_impact(self) -> None:
        """Restitution 0.5 accumulates at ``t1 (1 + e)/(1 - e) = 1.92``.

        With ``T = 2.5`` the run passes that time, but the second impact comes
        first and is refused as a second event; with ``T`` before it the run
        is accepted.
        """
        model = ball_model(admath)
        zeno = [0.5, 9.81, 2.0]
        self.assert_reason(self.both(model, zeno, 2.5), "second-event")
        self.assertIsInstance(
            library_forward(model, zeno, self.H, 1.2), EventResetSensitivity
        )

    def test_a_reset_slightly_inside_the_band_is_accepted(self) -> None:
        """A reset to ``g`` in ``(-band, 0)`` with a positive rate is accepted.

        The band is ``grazing_tolerance * g(t0) = 2e-6`` here, the tolerance
        of the position of the reset state; a reset to ``-1e-7`` is inside it
        and the run goes on, one to ``-1e-4`` is outside it and is refused.
        """
        model = ball_model(admath)
        inside = SimpleNamespace(
            **{**vars(model), "reset": lambda t, x, th: [x[0] - 1e-7, -th[0] * x[1]]}
        )
        for thunk in self.both(inside, BALL_THETA, 1.2):
            thunk()
        outside = SimpleNamespace(
            **{**vars(model), "reset": lambda t, x, th: [x[0] - 1e-4, -th[0] * x[1]]}
        )
        self.assert_reason(self.both(outside, BALL_THETA, 1.2), "immediate-recrossing")

    def test_a_reset_that_lands_in_the_event_region(self) -> None:
        """A reset that moves the state below the surface is refused."""
        model = ball_model(admath)
        below = SimpleNamespace(
            **{**vars(model), "reset": lambda t, x, th: [x[0] - 0.5, -th[0] * x[1]]}
        )
        self.assert_reason(self.both(below, BALL_THETA, 1.2), "immediate-recrossing")

    def test_a_non_transversal_crossing(self) -> None:
        """An event that only touches zero is refused as in the plain routes."""
        rhs = lambda t, x, th: [x[1], -th[0]]  # noqa: E731
        event = lambda t, x, th: 5.0 - x[0]  # noqa: E731
        reset = lambda t, x, th: [x[0], x[1]]  # noqa: E731
        for route in ("forward", "reverse"):
            with self.assertRaises(NonTransversalEventError):
                if route == "forward":
                    rk4_event_reset_sensitivity(
                        rhs,
                        event,
                        reset,
                        [10.0],
                        [0.0, 10.0],
                        step=0.05,
                        final_time=3.0,
                    )
                else:
                    rk4_event_reset_adjoint_gradient(
                        rhs,
                        event,
                        reset,
                        lambda x, th: x[0],
                        [10.0],
                        [0.0, 10.0],
                        step=0.05,
                        final_time=3.0,
                    )

    def test_invalid_arguments(self) -> None:
        """Bad settings and shapes are ``ValueError``, a bad type ``TypeError``."""
        model = ball_model(admath)
        bad: list[dict[str, Any]] = [
            {"final_time": 0.0},
            {"final_time": -1.0},
            {"final_time": math.inf},
            {"final_time": math.nan},
            {"after_steps": 0},
            {"after_steps": True},
            {"after_steps": 2.5},
            {"horizon_margin": 0.0},
            {"horizon_margin": -1.0},
            {"max_steps": 0},
            {"step": 0.0},
            {"step": math.inf},
            {"transversality_tolerance": 0.0},
            {"grazing_tolerance": -1.0},
            {"t0": math.nan},
        ]
        for change in bad:
            args = {"step": self.H, "final_time": 1.5, **change}
            for route in ("forward", "reverse"):
                with self.assertRaises(ValueError, msg=f"{route} {change}"):
                    if route == "forward":
                        rk4_event_reset_sensitivity(
                            model.rhs,
                            model.event,
                            model.reset,
                            BALL_THETA,
                            [2.0, 0.0],
                            **args,
                        )
                    else:
                        rk4_event_reset_adjoint_gradient(
                            model.rhs,
                            model.event,
                            model.reset,
                            model.cost,
                            BALL_THETA,
                            [2.0, 0.0],
                            **args,
                        )
        with self.assertRaises(ValueError):
            rk4_event_reset_adjoint_gradient(
                model.rhs,
                model.event,
                model.reset,
                model.cost,
                BALL_THETA,
                [2.0, 0.0],
                step=self.H,
                final_time=1.5,
                checkpoint_interval=0,
            )

    def test_reset_with_the_wrong_length_or_type(self) -> None:
        """A reset that returns the wrong number of entries is refused."""
        model = ball_model(admath)
        short = SimpleNamespace(**{**vars(model), "reset": lambda t, x, th: [x[0]]})
        for thunk in self.both(short, BALL_THETA, 1.5):
            with self.assertRaises(ValueError):
                thunk()
        text = SimpleNamespace(**{**vars(model), "reset": lambda t, x, th: ["a", "b"]})
        for thunk in self.both(text, BALL_THETA, 1.5):
            with self.assertRaises(TypeError):
                thunk()
        nan = SimpleNamespace(
            **{**vars(model), "reset": lambda t, x, th: [x[0], x[1] * math.nan]}
        )
        for thunk in self.both(nan, BALL_THETA, 1.5):
            with self.assertRaises(ValueError):
                thunk()

    def test_event_not_positive_at_the_start(self) -> None:
        """``g(t0) <= 0`` is refused as for the plain routes."""
        model = ball_model(admath)
        for thunk in self.both(model, [0.8, 9.81, 0.0], 1.5):
            with self.assertRaises(ValueError):
                thunk()

    def test_math_functions_on_a_dual_time_are_refused_after_the_reset(self) -> None:
        """A ``math`` call on the time of the post-reset run is not traceable."""
        model = hybrid_model(admath)
        broken = SimpleNamespace(
            **{
                **vars(model),
                "rhs": lambda t, x, th: [x[1], -th[0] * x[0] + th[2] * math.cos(t)],
            }
        )
        for thunk in self.both(broken, HYBRID_THETA, 2.0):
            with self.assertRaises(Exception) as context:
                thunk()
            self.assertIn(
                type(context.exception).__name__,
                ("AutodiffUnsupportedError", "TypeError"),
            )


class TestProvider(unittest.TestCase):
    """The adapter of ``GradientProvider`` for the reset route."""

    def test_adapter_returns_the_route_numbers(self) -> None:
        """The provider is the function, unchanged, with exact and counts."""
        model = hybrid_model(admath)
        provider = Rk4EventResetAdjointProvider(
            model.rhs,
            model.event,
            model.reset,
            model.cost,
            model.y0(HYBRID_THETA),
            step=0.05,
            final_time=2.8,
            checkpoint_interval=3,
        )
        self.assertIsInstance(provider, GradientProvider)
        result = provider.value_and_grad(HYBRID_THETA)
        direct = library_gradient(model, HYBRID_THETA, 0.05, 2.8, checkpoint_interval=3)
        self.assertEqual(result.value, direct.objective)
        self.assertEqual(result.gradient, direct.gradient)
        self.assertEqual(result.method, "adjoint")
        self.assertTrue(result.exact)
        self.assertEqual(result.backward_sweeps, 1)
        self.assertEqual(
            result.function_evaluations,
            direct.rhs_evaluations + direct.event_evaluations,
        )
        counts = dict(result.counts)
        self.assertEqual(counts["steps_after"], direct.steps_after)
        self.assertEqual(counts["steps_before"], direct.steps_before)
        self.assertEqual(counts["vjp_evaluations"], direct.vjp_evaluations)
        self.assertEqual(provider.route, "rk4_event_reset_adjoint_gradient")

    def test_adapter_passes_the_exact_only_policy(self) -> None:
        """The strict wrapper accepts it, and a refusal propagates unchanged."""
        model = ball_model(admath)
        provider = Rk4EventResetAdjointProvider(
            model.rhs,
            model.event,
            model.reset,
            model.cost,
            [2.0, 0.0],
            step=0.05,
            final_time=1.5,
        )
        strict = ExactOnlyProvider(provider)
        result = strict.value_and_grad(BALL_THETA)
        self.assertTrue(result.exact)
        late = Rk4EventResetAdjointProvider(
            model.rhs,
            model.event,
            model.reset,
            model.cost,
            [2.0, 0.0],
            step=0.05,
            final_time=2.5,
        )
        with self.assertRaises(EventResetError):
            late.value_and_grad(BALL_THETA)


if __name__ == "__main__":
    unittest.main()
