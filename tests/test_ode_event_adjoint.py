"""Tests for the reverse-mode gradient at a terminal event of fixed-step RK4.

Expected values come from routes that do not use the code under test:

- the closed form of a falling body hitting the ground (the flow is a
  quadratic, which RK4 and the cubic Hermite interpolant reproduce, so the
  discrete event time is the exact one to rounding and there is no
  discretisation error), with the derivatives of ``t* = (v0 + sqrt(v0^2 + 2 g
  h0)) / g`` written out by hand;
- the closed form ``t* = ln 2 / theta`` of the linear decay event, for which
  the discrete event differs from the exact one by a discretisation error that
  is measured separately (a ladder of steps);
- a complex-step derivative of an independent RK4, Hermite and secant locator
  (``complex_locator_derivative`` of ``test_ode_event_sensitivity``), which is
  the derivative of the computed event time to rounding;
- the forward-mode routine :func:`uncertis.numerics.rk4_event_sensitivity` on
  the same discrete object, combined with the cost by the chain rule written
  in the test with hand-coded partial derivatives;
- central differences of the same discrete objective, built from
  :func:`uncertis.numerics.integrate_to_event` (RK4, Hermite location), with
  the order read from a least-squares slope of log error against log step.

The bit-identity tests freeze the existing routines against digests of their
results taken from the base commit (arithmetic-only models, so no library
function enters the digests).
"""

from __future__ import annotations

import cmath
import hashlib
import math
import unittest
from collections.abc import Callable, Sequence

from test_ode_event_sensitivity import complex_locator_derivative, slope

from uncertis.numerics import (
    AutodiffUnsupportedError,
    EventAdjointGradient,
    NonTransversalEventError,
    UnresolvedEventError,
    admath,
    integrate_to_event,
    rk4_adjoint_gradient,
    rk4_event_adjoint_gradient,
    rk4_event_sensitivity,
    rk4_state_sensitivity,
)

Vector = Sequence[float]


def close(a: float, b: float, rel: float, floor: float = 1.0) -> bool:
    """Return whether ``|a - b| <= rel * max(|a|, |b|, floor)``.

    References:
        [EQ-NUM-ODE-009]. No mathematical equation is evaluated.

    """
    return abs(a - b) <= rel * max(abs(a), abs(b), floor)


def fall_rhs(t: float, x: Vector, th: Vector) -> list[float]:
    """Return the falling body ``(v, -g)`` with ``th = (g, h0, v0)``.

    References:
        [EQ-NUM-ODE-009].

    """
    return [x[1], -th[0]]


def fall_event(t: float, x: Vector, th: Vector) -> float:
    """Return the height, positive until the body reaches the ground.

    References:
        [EQ-NUM-ODE-009].

    """
    return x[0]  # type: ignore[no-any-return]


FALL_THETA = [9.81, 20.0, 3.0]
FALL_Y0 = [20.0, 3.0]
FALL_S0 = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def fall_exact(th: Vector) -> tuple[float, list[float], float]:
    """Return ``t*``, ``dt*/dtheta`` and the impact speed term ``D``.

    ``t* = (v0 + D) / g`` with ``D = sqrt(v0^2 + 2 g h0)``; the partial
    derivatives are those of that closed form.

    References:
        [EQ-NUM-ODE-009]. The closed-form event time of a falling body is
        evaluated.

    """
    g, h0, v0 = th
    d = math.sqrt(v0 * v0 + 2.0 * g * h0)
    t_star = (v0 + d) / g
    dt = [
        -(v0 + d) / (g * g) + (h0 / d) / g,
        1.0 / (d),
        (1.0 + v0 / d) / g,
    ]
    return t_star, dt, d


def pendulum_rhs(t: float, x: Vector, th: Vector) -> list[float]:
    """Return ``(x_1, -th_0 sin x_0 - th_1 x_1)`` (damped pendulum).

    References:
        [EQ-NUM-ODE-009].

    """
    return [x[1], -th[0] * admath.sin(x[0]) - th[1] * x[1]]


def pendulum_event(t: float, x: Vector, th: Vector) -> float:
    """Return ``x_0 + th_2 t - 0.1`` (depends on ``t`` and on ``theta``).

    References:
        [EQ-NUM-ODE-009].

    """
    return x[0] + th[2] * t - 0.1  # type: ignore[no-any-return]


def pendulum_cost(t: float, x: Vector, th: Vector) -> float:
    """Return ``t^2 + th_0 x_1^2 + th_2 sin x_0``.

    References:
        [EQ-NUM-ODE-009].

    """
    return t * t + th[0] * x[1] * x[1] + th[2] * admath.sin(x[0])  # type: ignore[no-any-return]


def complex_event_oracle(theta: Vector, h: float, j: int) -> tuple[float, float]:
    """Return ``J`` and ``dJ/dtheta_j`` of the pendulum event by a complex step.

    Everything is written here and nothing of ``uncertis`` is used: RK4 with
    ``theta_j + 1e-30 i``, the grid search on the real parts, the cubic
    Hermite interpolant of the event step, a bisection on the real part
    followed by Newton steps on the complex event equation (hand-written
    ``g_t = th_2``, ``g_x = (1, 0)``), and the cost at the complex event time
    and state. The imaginary part over ``1e-30`` is the derivative of the
    computed event to rounding, with the root polished to convergence (so the
    truncation of the root finder plays no role).

    References:
        [EQ-NUM-ODE-009]. The Runge-Kutta step of [EQ-NUM-ODE-001], the
        Hermite cubic of [EQ-NUM-ODE-002] and the implicit derivative of
        [EQ-NUM-ODE-009] by a complex step are evaluated.

    """
    eps = 1e-30
    th = [complex(v) for v in theta]
    th[j] = complex(theta[j], eps)

    def rhs(x: list[complex]) -> list[complex]:
        """Return the complex pendulum slopes.

        References:
            [EQ-NUM-ODE-009].

        """
        return [x[1], -th[0] * cmath.sin(x[0]) - th[1] * x[1]]

    def event(t: float, x: list[complex]) -> complex:
        """Return the complex event function.

        References:
            [EQ-NUM-ODE-009].

        """
        return x[0] + th[2] * t - 0.1

    x = [1.0 + 0.1 * th[1], complex(0.0)]
    t = 0.0
    while True:
        k1 = rhs(x)
        k2 = rhs([a + h / 2 * k for a, k in zip(x, k1, strict=True)])
        k3 = rhs([a + h / 2 * k for a, k in zip(x, k2, strict=True)])
        k4 = rhs([a + h * k for a, k in zip(x, k3, strict=True)])
        new = [
            a + h / 6 * (p + 2 * q + 2 * r + w)
            for a, p, q, r, w in zip(x, k1, k2, k3, k4, strict=True)
        ]
        if event(t + h, new).real <= 0.0:
            break
        x, t = new, t + h
    f0, f1 = rhs(x), rhs(new)

    def state(u: complex) -> list[complex]:
        """Return the Hermite interpolant at the fraction ``u``.

        References:
            [EQ-NUM-ODE-002].

        """
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        return [
            h00 * a + h10 * h * da + h01 * b + h11 * h * db
            for a, da, b, db in zip(x, f0, new, f1, strict=True)
        ]

    def g_of(u: complex) -> complex:
        """Return ``g`` along the interpolant.

        References:
            [EQ-NUM-ODE-002].

        """
        return event(t + u.real * h, state(u)) + th[2] * (u - u.real) * h

    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if g_of(complex(mid)).real > 0.0:
            lo = mid
        else:
            hi = mid
    u = complex(0.5 * (lo + hi))
    for _ in range(40):
        d_state = [
            (6 * u**2 - 6 * u) * (a - b) / h
            + (3 * u**2 - 4 * u + 1) * da
            + (3 * u**2 - 2 * u) * db
            for a, da, b, db in zip(x, f0, new, f1, strict=True)
        ]
        slope_g = th[2] + d_state[0]
        u = u - g_of(u) / (h * slope_g)
    time = t + u * h
    point = state(u)
    value = time * time + th[0] * point[1] * point[1] + th[2] * cmath.sin(point[0])
    return value.real, value.imag / eps


def decay_rhs(t: float, x: Vector, th: Vector) -> list[float]:
    """Return ``-theta x``.

    References:
        [EQ-NUM-ODE-009].

    """
    return [-th[0] * x[0]]


def decay_event(t: float, x: Vector, th: Vector) -> float:
    """Return ``x - 1/2`` (event at ``t* = ln 2 / theta``).

    References:
        [EQ-NUM-ODE-009].

    """
    return x[0] - 0.5  # type: ignore[no-any-return]


def forced_rhs(t: float, x: Vector, th: Vector) -> list[float]:
    """Return a forced damped oscillator, three parameters, time dependent.

    References:
        [EQ-NUM-ODE-009].

    """
    return [x[1], -th[0] * x[0] - th[1] * x[1] + th[2] * t]


def forced_event(t: float, x: Vector, th: Vector) -> float:
    """Return ``x_0 + 0.1 theta_0 t`` (depends on ``t`` and on ``theta``).

    References:
        [EQ-NUM-ODE-009].

    """
    return x[0] + 0.1 * th[0] * t  # type: ignore[no-any-return]


def lotka_rhs(t: float, x: Vector, th: Vector) -> list[float]:
    """Return Lotka-Volterra slopes with four parameters.

    References:
        [EQ-NUM-ODE-009].

    """
    return [
        th[0] * x[0] - th[1] * x[0] * x[1],
        -th[2] * x[1] + th[3] * x[0] * x[1],
    ]


def lotka_event(t: float, x: Vector, th: Vector) -> float:
    """Return ``1.3 - x_0`` (the prey reaches 1.3 from below).

    References:
        [EQ-NUM-ODE-009].

    """
    return 1.3 - x[0]  # type: ignore[no-any-return]


def cost_value(t: float, x: Vector, th: Vector) -> float:
    """Return ``t^2 th_1 + th_2 x_1^2 + th_0 x_0 / 2`` (needs three parameters).

    References:
        [EQ-NUM-ODE-009].

    """
    return t * t * th[1] + th[2] * x[1] * x[1] + 0.5 * th[0] * x[0]  # type: ignore[no-any-return]


def cost_partials(
    t: float, x: Vector, th: Vector
) -> tuple[float, list[float], list[float]]:
    """Return ``phi_t``, ``phi_x`` and ``phi_theta`` of :func:`cost_value` by hand.

    References:
        [EQ-NUM-ODE-009]. The hand-written partial derivatives are evaluated.

    """
    return (
        2.0 * t * th[1],
        [0.5 * th[0], 2.0 * th[2] * x[1]],
        [0.5 * x[0], t * t, x[1] * x[1]],
    )


def forward_gradient(
    rhs: Callable[..., Sequence[float]],
    event: Callable[..., float],
    partials: Callable[..., tuple[float, list[float], list[float]]],
    theta: Vector,
    y0: Vector,
    h: float,
    s0: Sequence[Sequence[float]] | None = None,
) -> tuple[float, list[float]]:
    """Return ``t*`` and ``dJ/dtheta`` from the forward-mode routine.

    Chain rule written here: ``phi_theta + phi_t dt* + phi_x (S + v dt*)`` with
    the total event-state sensitivity of the forward routine.

    References:
        [EQ-NUM-ODE-005]. The chain rule through the event is evaluated.

    """
    forward = rk4_event_sensitivity(
        rhs, event, theta, y0, step=h, initial_sensitivity=s0, max_steps=2000
    )
    t, x = forward.time, forward.state
    phi_t, phi_x, phi_th = partials(t, x, theta)
    grad = [
        phi_th[j]
        + phi_t * forward.time_sensitivity[j]
        + sum(phi_x[i] * forward.total_state_sensitivity[i][j] for i in range(len(x)))
        for j in range(len(theta))
    ]
    return t, grad


def discrete_objective(
    rhs: Callable[..., Sequence[float]],
    event: Callable[..., float],
    cost: Callable[..., float],
    theta: Vector,
    y0: Callable[[Vector], Vector],
    h: float,
) -> float:
    """Return ``phi(t*, x(t*), theta)`` of the discrete flow.

    The objective is evaluated by the existing event integrator (RK4, Hermite
    location), not by the routine under test.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002].

    """
    th = list(theta)
    solution = integrate_to_event(
        lambda t, y: rhs(t, y, th),
        y0(th),
        lambda t, y: event(t, y, th),
        step=h,
        max_steps=5000,
    )
    return cost(solution.time, solution.state, th)


def central_difference(
    objective: Callable[[Vector], float], theta: Vector, delta: float
) -> list[float]:
    """Return the central difference of ``objective`` in every coordinate.

    References:
        [EQ-NUM-ODE-009]. A difference quotient is evaluated.

    """
    out = []
    for j in range(len(theta)):
        up = list(theta)
        down = list(theta)
        up[j] += delta
        down[j] -= delta
        out.append((objective(up) - objective(down)) / (2.0 * delta))
    return out


# Taken from the base commit fc630761 by running the same calls there.
BASE_DIGESTS: dict[str, str] = {
    "adjoint_dec": ("5d36c8ef7f286d3d188deb03bdd900ccb01d57d713b7d8b88036efeab71b361c"),
    "adjoint_poly": (
        "4211e9f99289d663d6596fc3a59f5e9be8697b7fda1e2206545dab86a960c548"
    ),
    "event_dec_flow": (
        "b530df169f330823481b32d4a7464782b21a731254ef92b07b2060e8e53c9c03"
    ),
    "event_dec_locator": (
        "cabe6fc68aefa658afaaccf5755b73a8bc8a3d331462d091d9c3ca6ff7006348"
    ),
    "event_poly_flow": (
        "9fb100c4c37b73f9dc50fc6cbf95f4366ccd83c9413c9d6ef7e4070982083466"
    ),
    "event_poly_locator": (
        "43716519c8441d89337b2d3087430203ebddabb3eeb75ae8416e4b7ae8e8b1cf"
    ),
    "state_dec": ("cbcceb522cdb831420d9ac1d91b42ba28a71ca57246c26bacc73e2fe291d7972"),
    "state_poly": ("8a4b4c177771d5ca0493dfd1627440ea95f7922b4dbb76ea726c6bee1d7eea64"),
}
BASE_MESSAGES: dict[str, str] = {
    "unresolved": (
        "the interpolated g dips to -1.4260128509519313e-05 and returns inside "
        "one step [0.30000000000000004, 0.4]: two crossings closer than the "
        "step, or a graze the step cannot resolve; reduce the step"
    ),
    "rate": (
        "the crossing at t*=0.34657693188911814 is not clearly transversal: "
        "dg/dt=0.0 is not below -1e-06 times the local scale 0.0; no "
        "derivative is given"
    ),
}


class FallingBodyTests(unittest.TestCase):
    """A falling body: the discrete event is the exact event (no truncation)."""

    def run_cost(
        self, cost: Callable[..., object], interval: int = 1, h: float = 0.1
    ) -> EventAdjointGradient:
        """Return the gradient of ``cost`` for the falling body.

        References:
            [EQ-NUM-ODE-009].

        """
        return rk4_event_adjoint_gradient(
            fall_rhs,
            fall_event,
            cost,  # type: ignore[arg-type]
            FALL_THETA,
            FALL_Y0,
            step=h,
            max_steps=100,
            initial_sensitivity=FALL_S0,
            checkpoint_interval=interval,
        )

    def test_event_time_gradient_is_the_closed_form(self) -> None:
        """``phi = t*``: the gradient is the closed-form ``dt*/dtheta``.

        The RK4 flow of a quadratic is exact and so is its Hermite
        interpolant, so the agreement is to rounding.
        """
        result = self.run_cost(lambda t, x, th: t)
        t_star, dt, _ = fall_exact(FALL_THETA)
        self.assertTrue(close(result.event_time, t_star, 1e-12))
        self.assertTrue(close(result.objective, t_star, 1e-12))
        for got, want in zip(result.gradient, dt, strict=True):
            self.assertTrue(close(got, want, 1e-11, floor=0.0), (got, want))
        self.assertLess(result.event_rate, 0.0)
        self.assertEqual(result.steps, math.ceil(t_star / 0.1 - 1e-9))

    def test_impact_velocity_gradient_is_the_closed_form(self) -> None:
        """``phi = v(t*) = v0 - g t*``: gradient from the product rule."""
        result = self.run_cost(lambda t, x, th: x[1])
        t_star, dt, d = fall_exact(FALL_THETA)
        g = FALL_THETA[0]
        want = [
            -t_star - g * dt[0],
            -g * dt[1],
            1.0 - g * dt[2],
        ]
        self.assertTrue(close(result.objective, -d, 1e-12))
        for got, w in zip(result.gradient, want, strict=True):
            self.assertTrue(close(got, w, 1e-11, floor=0.0), (got, w))
        # v(t*) = -D, so d v*/dtheta = -dD/dtheta: an independent check.
        dd = [
            FALL_THETA[1] / d,
            FALL_THETA[0] / d,
            FALL_THETA[2] / d,
        ]
        for got, w in zip(result.gradient, dd, strict=True):
            self.assertTrue(close(got, -w, 1e-11, floor=0.0), (got, -w))

    def test_cost_with_explicit_time_and_parameter_dependence(self) -> None:
        """``phi = t^2 th_1 + th_2 v^2 + g t``: every term of the jump term."""

        def cost(t: float, x: Vector, th: Vector) -> float:
            """Return ``t^2 th_1 + th_2 x_1^2 + th_0 t``.

            References:
                [EQ-NUM-ODE-009].

            """
            return t * t * th[1] + th[2] * x[1] * x[1] + th[0] * t  # type: ignore[no-any-return]

        result = self.run_cost(cost)
        g, h0, v0 = FALL_THETA
        t_star, dt, d = fall_exact(FALL_THETA)
        dv = [-t_star - g * dt[0], -g * dt[1], 1.0 - g * dt[2]]
        v_star = -d
        want = []
        for j in range(3):
            explicit = [t_star, t_star * t_star, v_star * v_star][j]
            total = (
                explicit + (2.0 * t_star * h0 + g) * dt[j] + 2.0 * v0 * v_star * dv[j]
            )
            want.append(total)
        for got, w in zip(result.gradient, want, strict=True):
            self.assertTrue(close(got, w, 1e-11), (got, w))

    def test_initial_adjoint_is_the_derivative_in_the_initial_state(self) -> None:
        """``dJ/dx_0`` of ``phi = t*``: height and velocity columns."""
        result = self.run_cost(lambda t, x, th: t)
        _, dt, _ = fall_exact(FALL_THETA)
        self.assertTrue(close(result.initial_adjoint[0], dt[1], 1e-11, floor=0.0))
        self.assertTrue(close(result.initial_adjoint[1], dt[2], 1e-11, floor=0.0))

    def test_every_checkpoint_interval_gives_the_same_bits(self) -> None:
        """The gradient does not depend on ``checkpoint_interval``."""
        base = self.run_cost(lambda t, x, th: t * x[1] + th[0])
        for interval in (2, 3, 5, base.smooth_steps, base.smooth_steps + 7):
            other = self.run_cost(lambda t, x, th: t * x[1] + th[0], interval)
            self.assertEqual(other.gradient, base.gradient)
            self.assertEqual(other.initial_adjoint, base.initial_adjoint)
            self.assertEqual(other.objective, base.objective)
            before = base.smooth_steps
            kept = math.ceil(before / interval)
            self.assertEqual(other.checkpoints_stored, kept)
            self.assertEqual(other.recomputed_steps, before - kept)
            self.assertEqual(other.peak_states_stored, kept + min(interval, before) - 1)

    def test_work_counts_follow_the_equations(self) -> None:
        """Counts of the event search and of the reverse sweep, by hand.

        Event search: ``1 + 2 steps`` right-hand-side evaluations (a slope at
        every grid point and the four stages of every step is
        ``1 + 5 steps``); the event step adds three stage points. The sweep
        before it follows [EQ-NUM-ODE-008]. Vector-Jacobian products: two for
        the interpolant ends, four for the event step, ``4 (steps - 1)``.
        """
        result = self.run_cost(lambda t, x, th: t, interval=4)
        steps = result.steps
        before = steps - 1
        kept = math.ceil(before / 4)
        search = 1 + 5 * steps
        event_step = 3
        sweep = 4 * before + 4 * (before - kept) + 3 * before
        self.assertEqual(result.rhs_evaluations, search + event_step + sweep)
        self.assertEqual(result.vjp_evaluations, 2 + 4 + 4 * before)
        self.assertEqual(result.smooth_steps, before)


class DecayTests(unittest.TestCase):
    """The linear decay event ``x = 1/2`` at ``t* = ln 2 / theta`` (AF-08)."""

    def gradient(self, cost: Callable[..., object], h: float) -> EventAdjointGradient:
        """Return the reverse gradient for ``theta = 2``.

        References:
            [EQ-NUM-ODE-009].

        """
        return rk4_event_adjoint_gradient(
            decay_rhs,
            decay_event,
            cost,  # type: ignore[arg-type]
            [2.0],
            [1.0],
            step=h,
            max_steps=1000,
        )

    def test_matches_the_complex_step_derivative_of_the_computed_time(self) -> None:
        """``phi = t*`` against ``Im t*(theta + 1e-30 i) / 1e-30`` (independent)."""
        for h in (0.2, 0.05, 0.0173):
            result = self.gradient(lambda t, x, th: t, h)
            time, derivative = complex_locator_derivative(
                decay_rhs, decay_event, [2.0], [1.0], h, result.steps
            )
            self.assertAlmostEqual(result.event_time, time, delta=1e-13)
            self.assertAlmostEqual(result.gradient[0], derivative, delta=1e-10)

    def ladder(
        self, cost: Callable[..., object], fraction: float, exact: float
    ) -> tuple[list[float], list[float]]:
        """Return the step sizes and ``|gradient - exact|`` with a pinned event.

        The steps are ``h = (ln 2 / 2) / (m + fraction)`` for ``m = 8, 16, 32,
        64``, so the event sits at the same fraction of its step in every run.

        References:
            [EQ-NUM-ODE-009].

        """
        hs = [math.log(2.0) / 2.0 / (m + fraction) for m in (8, 16, 32, 64)]
        errors = [abs(self.gradient(cost, h).gradient[0] - exact) for h in hs]
        return hs, errors

    def test_discretisation_error_of_the_gradient_is_third_order(self) -> None:
        """``phi = t*`` against the continuum ``-ln 2 / theta^2``.

        This is the discretisation error of the discrete object (the time
        slope of a cubic Hermite interpolant), stated apart from the
        agreement with the same discrete object tested above. The event is
        pinned at the fraction 0.3 of its step (the fraction 0.5 is treated
        next). Measured: ``error / h^3`` falls from 0.01173 to 0.00994 over
        ``h`` from 0.0417 to 0.0054 and the log-log slope is 3.080. The
        asserted bands (slope 2.9 to 3.2, ratio 0.009 to 0.013) exclude order
        2 and order 4 clearly: order 4 would give a slope near 4 and a ratio
        falling by a factor 2 per halving of ``h``.
        """
        hs, errors = self.ladder(lambda t, x, th: t, 0.3, -math.log(2.0) / 4.0)
        for h, err in zip(hs, errors, strict=True):
            self.assertGreater(err / h**3, 0.009)
            self.assertLess(err / h**3, 0.013)
        self.assertGreater(slope(hs, errors), 2.9)
        self.assertLess(slope(hs, errors), 3.2)

    def test_error_at_the_middle_of_the_step_is_of_higher_order(self) -> None:
        """At the fraction 0.5 the leading term of the slope error vanishes.

        The error of the time slope of a cubic Hermite interpolant contains the
        factor ``s (1 - s) (1 - 2 s)``; at ``s = 1/2`` the measured slope is
        4.07 (asserted above 3.8).
        """
        hs, errors = self.ladder(lambda t, x, th: t, 0.5, -math.log(2.0) / 4.0)
        self.assertGreater(slope(hs, errors), 3.8)

    def test_time_parameter_product_has_a_vanishing_continuum_gradient(self) -> None:
        """``phi = theta t* = ln 2``: the continuum gradient is zero.

        The jump term cancels the explicit term: the discrete gradient is the
        discretisation error of the jump term, a gradient without the jump
        term would be ``ln 2 / 2``. With the event pinned at the fraction 0.3
        the measured values are 1.81e-6, 2.12e-7, 2.56e-8, 3.14e-9 (ratio to
        ``h^3`` 0.0249 to 0.0200, slope 3.10); the bounds are a factor 1.6
        to 2 around those, not an order of magnitude.
        """
        hs, errors = self.ladder(lambda t, x, th: th[0] * t, 0.3, 0.0)
        for h, err in zip(hs, errors, strict=True):
            self.assertGreater(err / h**3, 0.015)
            self.assertLess(err / h**3, 0.04)
        self.assertGreater(slope(hs, errors), 2.9)
        self.assertLess(slope(hs, errors), 3.3)
        self.assertGreater(abs(math.log(2.0) / 2.0), 1e4 * errors[0])
        result = self.gradient(lambda t, x, th: th[0] * t, hs[0])
        self.assertAlmostEqual(result.objective, math.log(2.0), delta=1e-4)


class ForwardModeAgreementTests(unittest.TestCase):
    """The reverse gradient is the forward gradient of the same discrete object."""

    def check(
        self,
        rhs: Callable[..., Sequence[float]],
        event: Callable[..., float],
        theta: Vector,
        y0: Vector,
        h: float,
        s0: Sequence[Sequence[float]] | None = None,
        rel: float = 1e-11,
    ) -> EventAdjointGradient:
        """Compare reverse and forward gradients for the test cost.

        References:
            [EQ-NUM-ODE-009].

        """
        reverse = rk4_event_adjoint_gradient(
            rhs,
            event,
            cost_value,
            theta,
            y0,
            step=h,
            max_steps=2000,
            initial_sensitivity=s0,
            checkpoint_interval=3,
        )
        time, grad = forward_gradient(rhs, event, cost_partials, theta, y0, h, s0)
        self.assertEqual(reverse.event_time, time)
        for got, want in zip(reverse.gradient, grad, strict=True):
            self.assertTrue(close(got, want, rel), (got, want))
        return reverse

    def test_forced_oscillator_with_time_and_parameter_dependent_event(self) -> None:
        """Three parameters, an event that depends on ``t`` and on ``theta``."""
        for h in (0.1, 0.05, 0.013):
            self.check(forced_rhs, forced_event, [3.0, 0.4, 0.2], [1.0, 0.3], h)

    def test_initial_state_that_depends_on_the_parameters(self) -> None:
        """``x_0 = (0.7 + 0.3 th_0, 0.3 th_1)`` through ``initial_sensitivity``."""
        theta = [3.0, 0.4, 0.2]
        s0 = [[0.3, 0.0, 0.0], [0.0, 0.3, 0.0]]
        y0 = [0.7 + 0.3 * theta[0], 0.3 * theta[1]]
        self.check(forced_rhs, forced_event, theta, y0, 0.05, s0)

    def test_nonlinear_four_parameter_system(self) -> None:
        """Lotka-Volterra with an event on the prey.

        The cost takes three parameters; the fourth enters only through the
        flow, so its gradient entry is the pure flow term.
        """

        def partials(
            t: float, x: Vector, th: Vector
        ) -> tuple[float, list[float], list[float]]:
            """Return the hand partials of :func:`cost_value` with 4 parameters.

            References:
                [EQ-NUM-ODE-009].

            """
            phi_t, phi_x, phi_th = cost_partials(t, x, th)
            return phi_t, phi_x, [*phi_th, 0.0]

        theta = [1.0, 0.5, 1.5, 0.75]
        reverse = rk4_event_adjoint_gradient(
            lotka_rhs,
            lotka_event,
            cost_value,
            theta,
            [1.0, 0.8],
            step=0.05,
            max_steps=2000,
        )
        _, grad = forward_gradient(
            lotka_rhs, lotka_event, partials, theta, [1.0, 0.8], 0.05
        )
        self.assertGreater(reverse.steps, 3)
        for got, want in zip(reverse.gradient, grad, strict=True):
            self.assertTrue(close(got, want, 1e-11), (got, want))

    def test_event_in_the_first_step(self) -> None:
        """A step so long that the crossing lies in step 1: no smooth sweep."""
        result = rk4_event_adjoint_gradient(
            decay_rhs,
            decay_event,
            lambda t, x, th: t + x[0] * th[0],
            [2.0],
            [1.0],
            step=0.5,
            max_steps=5,
        )
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.smooth_steps, 0)
        self.assertEqual(result.checkpoints_stored, 0)
        forward = rk4_event_sensitivity(decay_rhs, decay_event, [2.0], [1.0], step=0.5)
        t = forward.time
        x = forward.state[0]
        want = (
            x
            + (1.0 + 2.0 * 0.0) * forward.time_sensitivity[0]
            + 2.0 * forward.total_state_sensitivity[0][0]
        )
        self.assertEqual(result.event_time, t)
        self.assertTrue(close(result.gradient[0], want, 1e-12), result.gradient)

    def test_event_exactly_on_a_grid_point(self) -> None:
        """``g = 0.3 - t`` with ``h = 0.1``: ``g_3 = 0`` up to rounding.

        The event is located at the end of a step (fraction 1) or just inside
        it; either way ``t* = 0.3`` and the gradient is the exact one of the
        event time of a pure-time event, which does not depend on ``theta``.
        """
        result = rk4_event_adjoint_gradient(
            decay_rhs,
            lambda t, x, th: 0.3 - t,
            lambda t, x, th: t + x[0] * th[0],
            [2.0],
            [1.0],
            step=0.1,
            max_steps=10,
        )
        self.assertAlmostEqual(result.event_time, 0.3, delta=1e-15)
        self.assertEqual(result.steps, 3)
        forward = rk4_event_sensitivity(
            decay_rhs, lambda t, x, th: 0.3 - t, [2.0], [1.0], step=0.1
        )
        x = forward.state[0]
        want = x + 1.0 * 0.0 + 2.0 * forward.total_state_sensitivity[0][0]
        self.assertEqual(result.event_time, forward.time)
        self.assertTrue(close(result.gradient[0], want, 1e-12), result.gradient)

    def test_user_products_and_event_gradient_equal_the_tape(self) -> None:
        """Supplied ``vjp_y``, ``vjp_theta`` and ``event_gradient``, same bits-ish."""

        def vjp_y(t: float, x: Vector, th: Vector, w: Vector) -> list[float]:
            """Return ``w' f_x`` of the forced oscillator.

            References:
                [EQ-NUM-ODE-009].

            """
            return [-th[0] * w[1], w[0] - th[1] * w[1]]

        def vjp_theta(t: float, x: Vector, th: Vector, w: Vector) -> list[float]:
            """Return ``w' f_theta`` of the forced oscillator.

            References:
                [EQ-NUM-ODE-009].

            """
            return [-x[0] * w[1], -x[1] * w[1], t * w[1]]

        def gradient(
            t: float, x: Vector, th: Vector
        ) -> tuple[float, list[float], list[float]]:
            """Return ``(g_t, g_x, g_theta)`` of the forced event.

            References:
                [EQ-NUM-ODE-009].

            """
            return 0.1 * th[0], [1.0, 0.0], [0.1 * t, 0.0, 0.0]

        theta = [3.0, 0.4, 0.2]
        args = (forced_rhs, forced_event, cost_value, theta, [1.0, 0.3])
        tape = rk4_event_adjoint_gradient(*args, step=0.05, max_steps=400)
        user = rk4_event_adjoint_gradient(
            *args,
            step=0.05,
            max_steps=400,
            vjp_y=vjp_y,
            vjp_theta=vjp_theta,
            event_gradient=gradient,
        )
        self.assertEqual(user.event_time, tape.event_time)
        for a, b in zip(user.gradient, tape.gradient, strict=True):
            self.assertTrue(close(a, b, 1e-12), (a, b))

    def test_sixteen_parameters_of_a_linear_system(self) -> None:
        """``x' = A x`` with ``theta = vec(A)`` (4 x 4): reverse equals forward."""

        def rhs(t: float, x: Vector, th: Vector) -> list[float]:
            """Return ``A x`` with ``A`` the row-major ``theta``.

            References:
                [EQ-NUM-ODE-009].

            """
            return [sum(th[4 * i + j] * x[j] for j in range(4)) for i in range(4)]

        def event(t: float, x: Vector, th: Vector) -> float:
            """Return ``x_0 - 0.3 + 0 t``.

            References:
                [EQ-NUM-ODE-009].

            """
            return x[0] - 0.3  # type: ignore[no-any-return]

        def cost(t: float, x: Vector, th: Vector) -> float:
            """Return ``t + x_1 x_2 + theta_5``.

            References:
                [EQ-NUM-ODE-009].

            """
            return t + x[1] * x[2] + th[5]  # type: ignore[no-any-return]

        theta = [
            -0.9, 0.1, 0.0, 0.2,
            0.0, -0.5, 0.3, 0.0,
            0.1, 0.0, -0.4, 0.2,
            0.0, 0.2, 0.0, -0.3,
        ]  # fmt: skip
        y0 = [1.0, 0.5, -0.4, 0.8]
        reverse = rk4_event_adjoint_gradient(
            rhs, event, cost, theta, y0, step=0.05, max_steps=500, checkpoint_interval=4
        )
        forward = rk4_event_sensitivity(rhs, event, theta, y0, step=0.05, max_steps=500)
        t, x = forward.time, forward.state
        phi_x = [0.0, x[2], x[1], 0.0]
        phi_th = [0.0] * 16
        phi_th[5] = 1.0
        for j in range(16):
            want = (
                phi_th[j]
                + 1.0 * forward.time_sensitivity[j]
                + sum(
                    phi_x[i] * forward.total_state_sensitivity[i][j] for i in range(4)
                )
            )
            self.assertTrue(close(reverse.gradient[j], want, 1e-10), (j,))
        self.assertEqual(reverse.event_time, t)


class ComplexStepOracleTests(unittest.TestCase):
    """The full jump term against an independent complex-step oracle."""

    def test_pendulum_gradient_with_every_term_active(self) -> None:
        """Damped pendulum with an event that depends on ``t`` and ``theta``.

        Event ``x_0 + th_2 t = 0.1``, a cost with ``t``, ``x`` and ``theta``,
        initial state ``(1 + 0.1 th_1, 0)``.

        Every term of the jump term is active (``g_t``, ``g_theta``,
        ``phi_t``, ``phi_x``, ``phi_theta``, ``S_0``). The oracle
        (``complex_event_oracle``) shares no code with the module and polishes
        the root to convergence; measured relative agreement 9e-16 to 6.3e-14,
        asserted to 1e-12.
        """
        theta = [4.0, 0.3, 0.05]
        s0 = [[0.0, 0.1, 0.0], [0.0, 0.0, 0.0]]
        for h in (0.07, 0.013):
            y0 = [1.0 + 0.1 * theta[1], 0.0]
            result = rk4_event_adjoint_gradient(
                pendulum_rhs,
                pendulum_event,
                pendulum_cost,
                theta,
                y0,
                step=h,
                max_steps=2000,
                initial_sensitivity=s0,
                checkpoint_interval=4,
            )
            for j in range(3):
                value, derivative = complex_event_oracle(theta, h, j)
                self.assertTrue(close(result.objective, value, 1e-13), (h, j))
                self.assertTrue(close(result.gradient[j], derivative, 1e-12), (h, j))


class FiniteDifferenceTests(unittest.TestCase):
    """Central differences of the same discrete objective."""

    def test_forced_oscillator_against_central_differences(self) -> None:
        """Gradient of the discrete objective against ``integrate_to_event``."""
        theta = [3.0, 0.4, 0.2]
        y0 = [1.0, 0.3]
        h = 0.05

        def objective(th: Vector) -> float:
            """Return the discrete objective for the parameters ``th``.

            References:
                [EQ-NUM-ODE-009].

            """
            return discrete_objective(
                forced_rhs, forced_event, cost_value, th, lambda _: y0, h
            )

        reverse = rk4_event_adjoint_gradient(
            forced_rhs, forced_event, cost_value, theta, y0, step=h, max_steps=400
        )
        self.assertTrue(close(reverse.objective, objective(theta), 1e-12))
        fd = central_difference(objective, theta, 1e-5)
        for got, want in zip(reverse.gradient, fd, strict=True):
            self.assertTrue(close(got, want, 1e-8), (got, want))

    def test_taylor_slope_of_the_difference_quotient_is_two(self) -> None:
        """The error of a central difference falls like ``delta^2``."""
        theta = [3.0, 0.4, 0.2]
        y0 = [1.0, 0.3]
        h = 0.05

        def objective(th: Vector) -> float:
            """Return the discrete objective for the parameters ``th``.

            References:
                [EQ-NUM-ODE-009].

            """
            return discrete_objective(
                forced_rhs, forced_event, cost_value, th, lambda _: y0, h
            )

        reverse = rk4_event_adjoint_gradient(
            forced_rhs, forced_event, cost_value, theta, y0, step=h, max_steps=400
        )
        deltas = (0.04, 0.02, 0.01, 0.005)
        errors = [
            abs(central_difference(objective, theta, d)[0] - reverse.gradient[0])
            for d in deltas
        ]
        self.assertGreater(slope(deltas, errors), 1.8)
        self.assertLess(slope(deltas, errors), 2.2)

    def test_initial_adjoint_against_central_differences_in_the_state(self) -> None:
        """``dJ/dx_0`` of the lotka problem against differences in ``y0``."""
        theta = [1.0, 0.5, 1.5, 0.75]
        y0 = [1.0, 0.8]
        h = 0.05
        reverse = rk4_event_adjoint_gradient(
            lotka_rhs, lotka_event, cost_value, theta, y0, step=h, max_steps=1000
        )
        delta = 1e-5
        for i in range(2):
            up = list(y0)
            down = list(y0)
            up[i] += delta
            down[i] -= delta
            quotient = (
                discrete_objective(
                    lotka_rhs, lotka_event, cost_value, theta, lambda _, v=up: v, h
                )
                - discrete_objective(
                    lotka_rhs, lotka_event, cost_value, theta, lambda _, v=down: v, h
                )
            ) / (2.0 * delta)
            self.assertTrue(close(reverse.initial_adjoint[i], quotient, 1e-7))

    def test_lotka_volterra_four_parameters_against_central_differences(self) -> None:
        """A nonlinear system, every parameter."""
        theta = [1.0, 0.5, 1.5, 0.75]
        y0 = [1.0, 0.8]
        h = 0.05
        reverse = rk4_event_adjoint_gradient(
            lotka_rhs, lotka_event, cost_value, theta, y0, step=h, max_steps=1000
        )

        def objective(th: Vector) -> float:
            """Return the discrete objective for the parameters ``th``.

            References:
                [EQ-NUM-ODE-009].

            """
            return discrete_objective(
                lotka_rhs, lotka_event, cost_value, th, lambda _: y0, h
            )

        fd = central_difference(objective, theta, 1e-5)
        for got, want in zip(reverse.gradient, fd, strict=True):
            self.assertTrue(close(got, want, 1e-7), (got, want))


class ExistingBehaviourTests(unittest.TestCase):
    """The routines that existed before are bit-identical to the base commit."""

    @staticmethod
    def digest(obj: object) -> str:
        """Return a SHA-256 digest of the hex floats and integers of a result.

        References:
            [EQ-NUM-ODE-009]. No mathematical equation is evaluated.

        """
        out: list[str] = []

        def walk(o: object) -> None:
            """Collect the numbers of a nested result in order.

            References:
                [EQ-NUM-ODE-009]. No mathematical equation is evaluated.

            """
            if isinstance(o, float):
                out.append(o.hex())
            elif isinstance(o, (int, str)):
                out.append(str(o))
            elif isinstance(o, (tuple, list)):
                for item in o:
                    walk(item)
            elif hasattr(o, "__slots__"):
                for name in o.__slots__:  # type: ignore[attr-defined]
                    walk(getattr(o, name))

        walk(obj)
        return hashlib.sha256("\n".join(out).encode()).hexdigest()

    def test_event_sensitivity_is_unchanged(self) -> None:
        """Both derivative modes, three models, against base-commit digests."""
        cases = {
            "poly": (
                forced_rhs,
                forced_event,
                [3.0, 0.4, 0.2],
                [1.0, 0.3],
                0.05,
            ),
            "dec": (decay_rhs, decay_event, [2.0], [1.0], 0.1),
        }
        for name, (rhs, ev, th, y0, h) in cases.items():
            for mode in ("locator", "flow"):
                got = self.digest(
                    rk4_event_sensitivity(
                        rhs, ev, th, y0, step=h, event_derivative=mode
                    )
                )
                self.assertEqual(
                    got, BASE_DIGESTS[f"event_{name}_{mode}"], (name, mode)
                )

    def test_state_sensitivity_and_adjoint_are_unchanged(self) -> None:
        """The fixed-time tangent and the plain adjoint, against digests."""
        for name, (rhs, th, y0, h) in {
            "poly": (forced_rhs, [3.0, 0.4, 0.2], [1.0, 0.3], 0.05),
            "dec": (decay_rhs, [2.0], [1.0], 0.1),
        }.items():
            state = rk4_state_sensitivity(rhs, th, y0, step=h, steps=7)
            self.assertEqual(self.digest(state), BASE_DIGESTS[f"state_{name}"], name)
            adjoint = rk4_adjoint_gradient(
                rhs,
                th,
                y0,
                step=h,
                steps=9,
                terminal_cost=lambda x, t: x[0] * x[0] + t[0],
                checkpoint_interval=2,
            )
            self.assertEqual(
                self.digest(adjoint), BASE_DIGESTS[f"adjoint_{name}"], name
            )

    def test_refusal_messages_of_the_forward_routine_are_unchanged(self) -> None:
        """The messages built by the extracted helpers are those of the base."""
        with self.assertRaises(UnresolvedEventError) as caught:
            rk4_event_sensitivity(
                decay_rhs,
                lambda t, x, th: (x[0] - 0.5) * (x[0] - 0.5) + 1e-7,
                [2.0],
                [1.0],
                step=0.1,
                max_steps=200,
            )
        self.assertEqual(
            str(caught.exception), BASE_MESSAGES["unresolved"], str(caught.exception)
        )
        with self.assertRaises(NonTransversalEventError) as caught:
            rk4_event_sensitivity(
                decay_rhs,
                decay_event,
                [2.0],
                [1.0],
                step=0.1,
                event_gradient=lambda t, x, th: (0.0, [0.0], [0.0]),
            )
        self.assertEqual(
            str(caught.exception), BASE_MESSAGES["rate"], str(caught.exception)
        )


class RefusalTests(unittest.TestCase):
    """Refusals: reset, non-transversal, unresolved, no event, bad input."""

    def call(self, **overrides: object) -> EventAdjointGradient:
        """Call the routine on the decay event with ``overrides``.

        References:
            [EQ-NUM-ODE-009].

        """
        arguments: dict[str, object] = {
            "rhs": decay_rhs,
            "event": decay_event,
            "cost": lambda t, x, th: t,
            "theta": [2.0],
            "y0": [1.0],
            "step": 0.1,
            "max_steps": 50,
        }
        arguments.update(overrides)
        return rk4_event_adjoint_gradient(
            arguments.pop("rhs"),  # type: ignore[arg-type]
            arguments.pop("event"),  # type: ignore[arg-type]
            arguments.pop("cost"),  # type: ignore[arg-type]
            arguments.pop("theta"),  # type: ignore[arg-type]
            arguments.pop("y0"),  # type: ignore[arg-type]
            **arguments,  # type: ignore[arg-type]
        )

    def test_a_reset_cannot_be_requested(self) -> None:
        """The signature has no reset keyword: Python refuses it as unknown."""
        with self.assertRaises(TypeError):
            self.call(reset=lambda x: [0.5 * x[0]])

    def test_no_event_within_the_horizon_is_refused(self) -> None:
        """``x = 1/2`` is reached at ``t = 0.35``: not within two steps."""
        with self.assertRaises(RuntimeError) as caught:
            self.call(max_steps=2)
        self.assertIn("no event within 2 steps", str(caught.exception))
        self.assertEqual(self.call(max_steps=4).steps, 4)

    def test_a_zero_or_upward_rate_is_refused(self) -> None:
        """A user event gradient with ``dg/dt >= 0`` is not transversal."""
        for gradient in (
            lambda t, x, th: (0.0, [0.0], [0.0]),
            lambda t, x, th: (0.0, [-1.0], [0.0]),
        ):
            with self.assertRaises(NonTransversalEventError) as caught:
                self.call(event_gradient=gradient)
            self.assertIn("not clearly transversal", str(caught.exception))

    def test_a_touch_is_refused_like_the_forward_routine(self) -> None:
        """``g = 1 + x`` on ``x'' = -x`` touches zero at ``x = -1``."""

        def rhs(t: float, x: Vector, th: Vector) -> list[float]:
            """Return the harmonic oscillator ``(v, -x)``.

            References:
                [EQ-NUM-ODE-009].

            """
            return [x[1], -x[0]]

        for h in (0.1, 0.05):
            with self.assertRaises(NonTransversalEventError):
                self.call(
                    rhs=rhs,
                    event=lambda t, x, th: 1.0 + x[0],
                    theta=[1.0],
                    y0=[1.0, 0.0],
                    step=h,
                    max_steps=400,
                )
            with self.assertRaises(NonTransversalEventError):
                rk4_event_sensitivity(
                    rhs,
                    lambda t, x, th: 1.0 + x[0],
                    [1.0],
                    [1.0, 0.0],
                    step=h,
                    max_steps=400,
                )

    def test_two_crossings_in_one_step_are_unresolved(self) -> None:
        """``g = x + 1 - 1e-3`` on ``x'' = -x`` at ``h = 0.2``: reduce the step."""

        def rhs(t: float, x: Vector, th: Vector) -> list[float]:
            """Return the harmonic oscillator ``(v, -x)``.

            References:
                [EQ-NUM-ODE-009].

            """
            return [x[1], -x[0]]

        with self.assertRaises(UnresolvedEventError) as caught:
            self.call(
                rhs=rhs,
                event=lambda t, x, th: x[0] + 1.0 - 1e-3,
                theta=[1.0],
                y0=[1.0, 0.0],
                step=0.2,
                max_steps=100,
            )
        self.assertIn("reduce the step", str(caught.exception))

    def test_event_must_start_positive(self) -> None:
        """``g(t0) <= 0`` is refused."""
        with self.assertRaises(ValueError):
            self.call(y0=[0.4])

    def test_invalid_arguments(self) -> None:
        """Steps, intervals, shapes and finiteness."""
        for overrides in (
            {"step": 0.0},
            {"step": -0.1},
            {"step": math.nan},
            {"max_steps": 0},
            {"max_steps": True},
            {"max_steps": 2.0},
            {"checkpoint_interval": 0},
            {"checkpoint_interval": 1.5},
            {"theta": []},
            {"theta": [math.inf]},
            {"y0": []},
            {"y0": [math.nan]},
            {"t0": math.inf},
            {"transversality_tolerance": 0.0},
            {"grazing_tolerance": -1.0},
            {"initial_sensitivity": [[1.0, 2.0]]},
            {"rhs": lambda t, x, th: [x[0], x[0]]},
        ):
            with self.assertRaises(ValueError, msg=str(overrides)):
                self.call(**overrides)
        with self.assertRaises(TypeError):
            self.call(theta=["a"])
        with self.assertRaises(ValueError):
            self.call(vjp_y=lambda t, x, th, w: [0.0])

    def test_untraceable_functions_are_named(self) -> None:
        """``math.exp`` on a tape variable raises ``AutodiffUnsupportedError``."""
        with self.assertRaises(AutodiffUnsupportedError) as caught:
            self.call(rhs=lambda t, x, th: [-th[0] * math.exp(x[0] * 0.0) * x[0]])
        self.assertIn("right-hand side", str(caught.exception))
        with self.assertRaises(AutodiffUnsupportedError) as caught:
            self.call(event=lambda t, x, th: math.exp(x[0]) - 1.6)
        self.assertIn("event function", str(caught.exception))
        with self.assertRaises(AutodiffUnsupportedError) as caught:
            self.call(cost=lambda t, x, th: math.exp(t))
        self.assertIn("cost function", str(caught.exception))

    def test_blow_up_is_refused(self) -> None:
        """A state that overflows is refused rather than differentiated."""
        with self.assertRaises(ValueError):
            self.call(
                rhs=lambda t, x, th: [x[0] * x[0] * 1e10],
                event=lambda t, x, th: 1.0 - x[0] * 0.0,
                max_steps=500,
                step=0.5,
            )

    def test_result_labels_the_differentiated_object(self) -> None:
        """The result states that it is the located event of the discrete flow."""
        result = self.call()
        self.assertIn("discrete RK4 flow", result.derivative_of)
        self.assertEqual(result.method, "rk4")
