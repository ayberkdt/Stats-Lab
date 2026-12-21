"""Reverse-mode gradient of a cost at the terminal event of a fixed-step RK4 flow.

For ``x' = f(t, x, theta)`` integrated by the classical fixed-step RK4 of
:func:`uncertis.numerics.integrate_fixed_step`, an event function
``g(t, x, theta)`` that is positive at ``t0`` and a cost
``phi(t, x, theta)``, the function :func:`rk4_event_adjoint_gradient` returns
``J(theta) = phi(t*, x(t*), theta)`` and its gradient, where ``t*`` is
the time of the first sign change of ``g`` on the grid, from positive to
non-positive, by one forward search and one reverse sweep. The number of
right-hand-side evaluations and of vector-Jacobian products does not depend
on the number of parameters; the work of each product still grows with it, so
this is a statement about counts, not about wall time.

Which object is differentiated. It is the located event of the discrete flow,
the same object whose derivative the forward routine
:func:`~uncertis.numerics.rk4_event_sensitivity` returns with
``event_derivative="locator"``: the grid states ``x_k`` and slopes
``f_k = f(t_k, x_k, theta)`` of the RK4 map, the step ``n`` that holds the first
sign change of ``g`` on the grid, the cubic Hermite interpolant ``x_h`` of that
step, and the root ``t*`` of ``g(t, x_h(t), theta) = 0`` found by the same
locator (the Hermite cubic and the Illinois root of
:func:`~uncertis.numerics.integrate_to_event`). The grid, the step ``n`` and
the branch of ``g`` are held fixed, so the derivative is that of a smooth
function of ``theta`` between changes of the event step. ``t*`` is treated as
the exact root of ``g(t, x_h(t), theta) = 0`` on the cubic: the Illinois
iterate agrees with that root to rounding (its bracket is below ``1e-15`` of
the step), and the formula below is the implicit-function derivative of the
root, evaluated at the iterate (error ``O(|s_I - s*|)`` in the step fraction,
rounding level in practice); the iterate itself, a bracketing program, has no
useful derivative. It is not the
derivative of the continuous event time of the exact flow, from which it
differs by the discretisation error of the method and of the interpolant
(``O(h^3)`` for the time slope of the cubic, [EQ-NUM-ODE-005]).

The jump term, derived here ([EQ-NUM-ODE-009]). With ``D = dx_h/dtheta`` at
fixed ``t`` and ``v = dx_h/dt`` at ``t*``, the implicit function theorem gives
``dt*/dtheta = -(g_x D + g_theta) / r`` with ``r = g_t + g_x v``, so
``dJ/dtheta = phi_theta + phi_x D + (phi_t + phi_x v) dt*/dtheta
= (phi_theta - mu g_theta) + (phi_x - mu g_x) D`` with the scalar multiplier
``mu = (phi_t + phi_x v) / r``. The cotangent ``c = phi_x - mu g_x`` of the
interpolated state is pulled back through the Hermite weights to the ends of
the event step, through the four stages of the event step by the backward step
of :func:`~uncertis.numerics.rk4_adjoint_gradient`, and then through the steps
before it by the checkpointed reverse sweep of that function (it is called
with a terminal cost that is linear in the pulled-back cotangent, so the smooth
part is not written twice).

Status and limits (ADR-0369, experimental inside a stable package)
    * Only RK4 with a fixed step, one terminal event and a parameter vector
      constant in time. The derivative of the event time itself is not
      returned (only the gradient of a scalar cost at the event); use
      :func:`~uncertis.numerics.rk4_event_sensitivity` for ``dt*/dtheta`` of
      every parameter. Only the ``"locator"`` derivative exists here.
    * No resets, no adaptive steps, no second event: the first crossing ends
      the run. The signature has no way to express a reset map, so a reset
      cannot be requested; a reset and a run to a final time are
      :func:`~uncertis.numerics.rk4_event_reset_adjoint_gradient`
      (ADR-0378), which calls the body of this function with the value and
      the partial derivatives of the run after the reset as the cost.
    * The crossing must be transversal (rule of [EQ-NUM-ODE-006], the same
      helper as the forward routine). A touch, an unresolved pair of crossings
      and a rate that is not clearly negative are refused, as is the absence
      of an event within ``max_steps`` steps.
    * The event function and the cost are differentiated on the reverse tape
      (arithmetic operators and :class:`~uncertis.numerics.admath`) unless an
      ``event_gradient`` is supplied; the right-hand side on the tape or with
      user ``vjp_y`` and ``vjp_theta`` as in
      :func:`~uncertis.numerics.rk4_adjoint_gradient`.
    * The event search is one forward pass, and the smooth part repeats it
      inside the checkpointed sweep: the forward work is about twice that of
      a plain sweep; this is reported in the counts.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
    [EQ-NUM-ODE-007], [EQ-NUM-ODE-008], [EQ-NUM-ODE-009], [EQ-AD-REVERSE-001],
    [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6] (Runge-Kutta
    methods and dense output), [REF-GRIEWANK-WALTHER-2008, Chapter 3]
    (derivatives of a fixed program); both are cited as classical background
    and were not read for this module, whose jump term is derived in ADR-0369.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_float as _positive
from uncertis.core._dense import plain_dot as _dot
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError
from uncertis.numerics.autodiff.reverse import reverse_value_and_gradient
from uncertis.numerics.ode.adjoint import (
    StateCost,
    StateVjp,
    _backward_step,
    _forward_step,
    _positive_int,
    _real_value,
    _Vjp,
    rk4_adjoint_gradient,
)
from uncertis.numerics.ode.event_sensitivity import (
    DEFAULT_GRAZING_TOLERANCE,
    DEFAULT_TRANSVERSALITY_TOLERANCE,
    EventGradient,
    EventNotFoundError,
    ParametricEvent,
    ParametricRhs,
    _hermite_slope,
    _locate_fraction,
    _matrix,
    _Model,
    _require_transversal,
    _screen_step,
    _vector,
)
from uncertis.numerics.ode.fixed_step import _hermite

EventCost = Callable[[Any, Sequence[Any], Sequence[Any]], Any]
"""``phi(t, x, theta)`` returning a real number (a variable during the sweep)."""


@dataclass(frozen=True, slots=True)
class EventAdjointGradient:
    """Cost at a terminal event, its gradient and the work of the sweep.

    Args:
        objective: ``J = phi(t*, x(t*), theta)`` at the located event.
        gradient: ``dJ/dtheta`` (length ``p``): the derivative of ``J``
            for the located event of the discrete RK4 flow, the root of the
            event equation on the cubic taken as exact (see the module
            docstring), the jump term included.
        initial_adjoint: ``dJ/dx_0`` (length ``n``) at fixed ``theta``.
        event_time: The located ``t*``.
        event_state: The interpolated state ``x_h(t*)``.
        event_rate: ``r = g_t + g_x v`` at ``t*`` (negative), ``v`` the time
            slope of the cubic Hermite interpolant of the state.
        event_multiplier: ``mu = (phi_t + phi_x v) / r``, the weight of the
            event gradient in the jump term.
        steps: Number of RK4 steps taken; the last one holds the crossing.
        step: Step size ``h``.
        checkpoint_interval: The interval ``c`` that was requested for the
            steps before the event step.
        smooth_steps: ``steps - 1``, the steps swept by the checkpointed
            reverse sweep (zero if the crossing is in the first step).
        recomputed_steps: Forward steps repeated inside that sweep.
        checkpoints_stored: States kept by its forward sweep.
        peak_states_stored: Largest number of states it held at one time.
        rhs_evaluations: Plain evaluations of the right-hand side in the
            event search, the event step and the sweep.
        vjp_evaluations: Evaluations of the vector-Jacobian product pair
            (two for the ends of the interpolant, four for the stages of the
            event step and ``4 (steps - 1)`` in the sweep).
        event_evaluations: Evaluations of the event function (with its
            gradient).
        method: Always ``"rk4"``.
        derivative_of: States which object is differentiated.

    References:
        [EQ-NUM-ODE-009].

    """

    objective: float
    gradient: tuple[float, ...]
    initial_adjoint: tuple[float, ...]
    event_time: float
    event_state: tuple[float, ...]
    event_rate: float
    event_multiplier: float
    steps: int
    step: float
    checkpoint_interval: int
    smooth_steps: int
    recomputed_steps: int
    checkpoints_stored: int
    peak_states_stored: int
    rhs_evaluations: int
    vjp_evaluations: int
    event_evaluations: int
    method: str = "rk4"
    derivative_of: str = (
        "the located event of the discrete RK4 flow: root of g on the cubic "
        "Hermite interpolant of the event step, grid and event step held fixed"
    )


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-009")
def _event_data(
    model: _Model, t: float, y: Sequence[float]
) -> tuple[float, float, list[float], list[float]]:
    """Return ``g``, ``g_t``, ``g_x`` and ``g_theta`` at ``(t, x)``.

    The user ``event_gradient`` is used when present; otherwise the event is
    recorded on the reverse tape once, so the cost does not grow with the
    number of parameters.

    Raises:
        AutodiffUnsupportedError: If the event converts a variable to
            ``float``.
        ValueError: If the value or a derivative is not finite.

    References:
        [EQ-NUM-ODE-009], [EQ-AD-REVERSE-001].

    """
    if model.event_gradient is not None:
        return model.event_data(t, y)
    event = model.event
    assert event is not None
    n = model.size
    model.event_calls += 1

    def scalar(v: Sequence[Any]) -> Any:
        """Return ``g`` on the concatenated inputs ``(t, x, theta)``.

        References:
            [EQ-NUM-ODE-009]. The event function is evaluated.

        """
        return event(v[0], tuple(v[1 : 1 + n]), tuple(v[1 + n :]))

    try:
        value, grad = reverse_value_and_gradient(scalar, [t, *y, *model.theta])
    except AutodiffUnsupportedError as error:
        raise AutodiffUnsupportedError(
            "the event function cannot be traced by reverse mode (write it "
            f"with arithmetic operators and admath, or pass event_gradient): {error}"
        ) from error
    vector = _vector(grad, 1 + n + model.parameters, "gradient of the event")
    return _real_value(value, "g"), vector[0], vector[1 : 1 + n], vector[1 + n :]


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-009")
def _cost_data(
    cost: EventCost, t: float, x: Sequence[float], theta: Sequence[float]
) -> tuple[float, float, list[float], list[float]]:
    """Return ``phi``, ``phi_t``, ``phi_x`` and ``phi_theta`` from the tape.

    Raises:
        AutodiffUnsupportedError: If the cost converts a variable to
            ``float``.
        ValueError: If the value or a derivative is not finite.

    References:
        [EQ-NUM-ODE-009], [EQ-AD-REVERSE-001].

    """
    n = len(x)

    def scalar(v: Sequence[Any]) -> Any:
        """Return ``phi`` on the concatenated inputs ``(t, x, theta)``.

        References:
            [EQ-NUM-ODE-009]. The cost function is evaluated.

        """
        return cost(v[0], tuple(v[1 : 1 + n]), tuple(v[1 + n :]))

    try:
        value, grad = reverse_value_and_gradient(scalar, [t, *x, *theta])
    except AutodiffUnsupportedError as error:
        raise AutodiffUnsupportedError(
            "the cost function cannot be traced by reverse mode (write it "
            f"with arithmetic operators and admath): {error}"
        ) from error
    vector = _vector(grad, 1 + n + len(theta), "gradient of the cost")
    return _real_value(value, "phi"), vector[0], vector[1 : 1 + n], vector[1 + n :]


@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-009")
def _linear_cost(lam: list[float], seed: list[float]) -> StateCost:
    """Return the terminal cost ``psi(x, theta) = lam . x + seed . theta``.

    Its gradient is exactly ``(lam, seed)``, so the checkpointed reverse sweep
    of :func:`~uncertis.numerics.rk4_adjoint_gradient` started from it carries
    the cotangent ``lam`` of the state and adds the parameter part ``seed``.

    References:
        [EQ-NUM-ODE-009], [EQ-NUM-ODE-007].

    """

    def psi(x: Sequence[Any], theta: Sequence[Any]) -> Any:
        """Return ``lam . x + seed . theta`` for floats or tape variables.

        References:
            [EQ-NUM-ODE-009]. A linear form is evaluated.

        """
        total: Any = 0.0
        for a, b in zip(lam, x, strict=True):
            total = total + a * b
        for a, b in zip(seed, theta, strict=True):
            total = total + a * b
        return total

    return psi


EventCostData = Callable[
    [float, list[float], list[float]], tuple[float, float, list[float], list[float]]
]
"""``(t*, x_h(t*), theta) -> (J, J_t, J_x, J_theta)``: the value of the
quantity differentiated at the event and its partial derivatives with respect
to the event time, the event state and the parameters, all independent."""


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-005")
@_equation("EQ-NUM-ODE-006")
@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-008")
@_equation("EQ-NUM-ODE-009")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="locator_checked",
    relation="background",
    note=(
        "Gives reverse propagation through differentiable operations. The event "
        "time, transversality and event interpolation require separate sources."
    ),
)
@_source(
    "REF-HAIRER-NORSETT-WANNER-1993",
    where="Sections II.1 and II.6",
    relation="background",
)
@_scientific_method(
    "uncertis.rk4_event_adjoint_gradient", operation="numerics.ode.event_cost_gradient"
)
def rk4_event_adjoint_gradient(
    rhs: ParametricRhs,
    event: ParametricEvent,
    cost: EventCost,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    max_steps: int = 1_000_000,
    t0: float = 0.0,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    vjp_y: StateVjp | None = None,
    vjp_theta: StateVjp | None = None,
    event_gradient: EventGradient | None = None,
    transversality_tolerance: float = DEFAULT_TRANSVERSALITY_TOLERANCE,
    grazing_tolerance: float = DEFAULT_GRAZING_TOLERANCE,
    checkpoint_interval: int = 1,
) -> EventAdjointGradient:
    """Return ``phi(t*, x(t*), theta)`` and its gradient by a reverse sweep.

    Integrates ``x' = f(t, x, theta)`` by fixed-step RK4 from ``t0`` until
    ``g(t, x, theta)`` first goes from positive to non-positive on the grid,
    locates the crossing on the cubic Hermite interpolant of the event step
    (the locator of :func:`~uncertis.numerics.rk4_event_sensitivity`), and
    returns the cost at the located event with the gradient of that
    discrete object ([EQ-NUM-ODE-009]): the jump term through the implicit
    function theorem, the Hermite weights, the four stages of the event step
    and the checkpointed reverse sweep of
    :func:`~uncertis.numerics.rk4_adjoint_gradient` through the steps before
    it. The gradient is bitwise independent of ``checkpoint_interval``.

    Args:
        rhs: ``f(t, x, theta)`` returning a sequence of length ``n``; written
            with arithmetic operators and ``admath`` functions unless both
            ``vjp_y`` and ``vjp_theta`` are supplied.
        event: ``g(t, x, theta)`` returning a real number, positive at
            ``t0``; written with arithmetic operators and ``admath``
            functions unless ``event_gradient`` is supplied.
        cost: ``phi(t, x, theta)`` returning a real number, evaluated at the
            event time and the interpolated state; written with arithmetic
            operators and ``admath`` functions.
        theta: Parameter vector (``p`` entries, constant in time).
        y0: Initial state ``x(t0)`` (``n`` entries).
        step: Fixed step ``h > 0``.
        max_steps: The horizon: the largest number of RK4 steps tried, as
            in :func:`~uncertis.numerics.rk4_event_sensitivity`; no crossing
            within it is refused. It is not a step count: the number of
            steps taken is the field ``steps`` of the result (unlike the
            ``steps`` of :func:`~uncertis.numerics.rk4_adjoint_gradient`,
            which is exact).
        t0: Initial time; grid times are ``t_k = t0 + k h``.
        initial_sensitivity: ``dx(t0)/dtheta`` as an ``n x p`` matrix
            (default zeros).
        vjp_y: Optional ``(t, x, theta, w) -> w' f_x`` (length ``n``).
        vjp_theta: Optional ``(t, x, theta, w) -> w' f_theta`` (length
            ``p``); supply both or neither.
        event_gradient: Optional ``(t, x, theta) -> (g_t, g_x, g_theta)``.
        transversality_tolerance: Refusal threshold of the event rate against
            its local scale, as in the forward routine ([EQ-NUM-ODE-006]).
        grazing_tolerance: Band around zero for a touch of ``g`` on a step
            without a crossing, as in the forward routine.
        checkpoint_interval: ``c >= 1`` for the steps before the event step
            (see :func:`~uncertis.numerics.rk4_adjoint_gradient`).

    Returns:
        The cost, the gradient, ``dJ/dx_0``, the event time, state and rate,
        the multiplier of the jump term and the counts of work and storage.

    Raises:
        ValueError: If an input is empty, not finite or of the wrong shape;
            ``step`` is not finite and positive; ``max_steps`` or
            ``checkpoint_interval`` is not an integer ``>= 1``; ``g(t0)`` is
            not positive; or a state, event, cost or
            derivative becomes non-finite.
        TypeError: If an entry is not a real number.
        NonTransversalEventError: If the crossing is not clearly transversal
            or ``g`` touches zero without crossing.
        UnresolvedEventError: If ``g`` dips below zero and returns inside one
            step.
        EventNotFoundError: If no event occurs within ``max_steps`` steps (a
            :class:`RuntimeError`).
        AutodiffUnsupportedError: If the right-hand side, the event or the
            cost calls a ``math`` function on a tape variable.

    Equation:
        [EQ-NUM-ODE-009].

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-005],
        [EQ-NUM-ODE-006], [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
        [EQ-NUM-ODE-009], [EQ-AD-REVERSE-001],
        [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    def cost_data(
        time: float, point: list[float], parameters: list[float]
    ) -> tuple[float, float, list[float], list[float]]:
        """Return ``phi`` and its partial derivatives at the located event.

        References:
            [EQ-NUM-ODE-009]. The cost function is evaluated on the tape.

        """
        return _cost_data(cost, time, point, parameters)

    return _run_event_adjoint(
        rhs,
        event,
        cost_data,
        theta,
        y0,
        step=step,
        max_steps=max_steps,
        t0=t0,
        initial_sensitivity=initial_sensitivity,
        vjp_y=vjp_y,
        vjp_theta=vjp_theta,
        event_gradient=event_gradient,
        transversality_tolerance=transversality_tolerance,
        grazing_tolerance=grazing_tolerance,
        checkpoint_interval=checkpoint_interval,
    )


@_equation("EQ-NUM-ODE-009")
def _run_event_adjoint(
    rhs: ParametricRhs,
    event: ParametricEvent,
    cost_data: EventCostData,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    max_steps: int,
    t0: float,
    initial_sensitivity: Sequence[Sequence[float]] | None,
    vjp_y: StateVjp | None,
    vjp_theta: StateVjp | None,
    event_gradient: EventGradient | None,
    transversality_tolerance: float,
    grazing_tolerance: float,
    checkpoint_interval: int,
) -> EventAdjointGradient:
    """Search, locate and sweep for a quantity given by ``cost_data``.

    This is the body of :func:`rk4_event_adjoint_gradient` with the cost
    replaced by a callable that returns the value of the differentiated
    quantity at the located event together with its partial derivatives with
    respect to the event time, the event state and the parameters. The public
    function passes the tape gradient of its cost; the reset route of
    :mod:`uncertis.numerics.ode.event_reset` passes the value and partials of
    the objective of the run that continues after the reset map.

    Args:
        rhs: ``f(t, x, theta)``.
        event: ``g(t, x, theta)``.
        cost_data: ``(t*, x_h(t*), theta) -> (J, J_t, J_x, J_theta)``.
        theta: Parameter vector.
        y0: Initial state.
        step: Fixed step.
        max_steps: Largest number of steps tried.
        t0: Initial time.
        initial_sensitivity: ``dx(t0)/dtheta`` or ``None``.
        vjp_y: Optional vector-Jacobian product in the state.
        vjp_theta: Optional vector-Jacobian product in the parameters.
        event_gradient: Optional gradient of the event function.
        transversality_tolerance: Refusal threshold of the event rate.
        grazing_tolerance: Band around zero for a touch of ``g``.
        checkpoint_interval: Interval of the checkpointed sweep.

    Returns:
        The record of :func:`rk4_event_adjoint_gradient`, with ``objective``
        the first value of ``cost_data``.

    Raises:
        ValueError, TypeError, NonTransversalEventError, UnresolvedEventError,
        EventNotFoundError, AutodiffUnsupportedError: As for
            :func:`rk4_event_adjoint_gradient`; anything ``cost_data`` raises
            propagates.

    References:
        [EQ-NUM-ODE-009].

    """
    h = _positive(step, "step")
    tol = _positive(transversality_tolerance, "transversality_tolerance")
    graze = _positive(grazing_tolerance, "grazing_tolerance")
    horizon = _positive_int(max_steps, "max_steps", 1)
    interval = _positive_int(checkpoint_interval, "checkpoint_interval", 1)
    start = float(t0)
    if not math.isfinite(start):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    state = _vector(y0, None, "y0")
    parameters = _vector(theta, None, "theta")
    n, p = len(state), len(parameters)
    s0 = (
        None
        if initial_sensitivity is None
        else _matrix(initial_sensitivity, n, p, "initial_sensitivity")
    )
    model = _Model(rhs, parameters, n, None, None, event, event_gradient)
    vjp = _Vjp(rhs, parameters, n, vjp_y, vjp_theta)

    # Event search on the grid: the same screening as the forward routine.
    t = start
    y = state
    f = model.slope(t, y)
    g, g_t, g_x, _ = _event_data(model, t, y)
    if not (math.isfinite(g) and g > 0.0):
        raise ValueError(f"event function must be positive at the start, got {g!r}")
    g_start = g
    rate = g_t + _dot(g_x, f)
    taken = 0
    for taken in range(1, horizon + 1):
        y_new = _forward_step(model, t, y, h)
        if not all(math.isfinite(v) for v in y_new):
            raise ValueError(f"state is not finite after step {taken}")
        t_new = start + taken * h
        f_new = model.slope(t_new, y_new)
        g_new, gt_new, gx_new, _ = _event_data(model, t_new, y_new)
        rate_new = gt_new + _dot(gx_new, f_new)
        if g_new <= 0.0:
            break
        _screen_step((h, t, t_new), (g, g_new), (rate, rate_new), g_start, graze)
        t, y, f, g, rate = t_new, y_new, f_new, g_new, rate_new
    else:
        raise EventNotFoundError(f"no event within {horizon} steps of size {h!r}")

    # Located event and the quantities of the jump term, all at (t*, x_h(t*)).
    fraction = _locate_fraction(model, t, h, (y, f), (y_new, f_new), (g, g_new))
    time = t + fraction * h
    point = _hermite(fraction, h, y, f, y_new, f_new)
    flow = _hermite_slope(fraction, h, y, f, y_new, f_new)
    _, g_t, g_x, g_theta = _event_data(model, time, point)
    event_rate = _require_transversal(time, (g_t, g_x), flow, (rate, rate_new), tol)
    value, phi_t, phi_x, phi_theta = cost_data(time, point, parameters)
    multiplier = (phi_t + _dot(phi_x, flow)) / event_rate
    cotangent = [a - multiplier * b for a, b in zip(phi_x, g_x, strict=True)]
    explicit = [a - multiplier * b for a, b in zip(phi_theta, g_theta, strict=True)]

    # Pull the cotangent of the interpolated state back to the event step.
    # The weights are those of the interpolant itself (unit data through the
    # shared cubic): (h00, h10 h, h01, h11 h).
    w_start = _hermite(fraction, h, [1.0], [0.0], [0.0], [0.0])[0]
    w_start_slope = _hermite(fraction, h, [0.0], [1.0], [0.0], [0.0])[0]
    w_end = _hermite(fraction, h, [0.0], [0.0], [1.0], [0.0])[0]
    w_end_slope = _hermite(fraction, h, [0.0], [0.0], [0.0], [1.0])[0]
    gy_end, gt_end = vjp.apply(t_new, y_new, [w_end_slope * c for c in cotangent])
    gy_begin, gt_begin = vjp.apply(t, y, [w_start_slope * c for c in cotangent])
    into_new = [w_end * c + a for c, a in zip(cotangent, gy_end, strict=True)]
    xbar, thbar = _backward_step(vjp, model, t, y, into_new, h)
    lam = [
        w_start * c + a + b for c, a, b in zip(cotangent, gy_begin, xbar, strict=True)
    ]
    seed = [
        a + b + c + d
        for a, b, c, d in zip(explicit, gt_end, gt_begin, thbar, strict=True)
    ]

    # The steps before the event step: the checkpointed sweep of the smooth part.
    before = taken - 1
    if before >= 1:
        sweep = rk4_adjoint_gradient(
            rhs,
            parameters,
            state,
            step=h,
            steps=before,
            t0=start,
            terminal_cost=_linear_cost(lam, seed),
            initial_sensitivity=initial_sensitivity,
            vjp_y=vjp_y,
            vjp_theta=vjp_theta,
            checkpoint_interval=interval,
        )
        gradient = list(sweep.gradient)
        initial = list(sweep.initial_adjoint)
        extra = (
            sweep.recomputed_steps,
            sweep.checkpoints_stored,
            sweep.peak_states_stored,
            sweep.rhs_evaluations,
            sweep.vjp_evaluations,
        )
    else:
        gradient = list(seed)
        initial = list(lam)
        if s0 is not None:
            gradient = [
                a + sum(s0[i][j] * lam[i] for i in range(n))
                for j, a in enumerate(gradient)
            ]
        extra = (0, 0, 0, 0, 0)
    if not all(math.isfinite(v) for v in (*gradient, *initial)):
        raise ValueError("the gradient or the initial adjoint is not finite")
    return EventAdjointGradient(
        objective=value,
        gradient=tuple(gradient),
        initial_adjoint=tuple(initial),
        event_time=time,
        event_state=tuple(point),
        event_rate=event_rate,
        event_multiplier=multiplier,
        steps=taken,
        step=h,
        checkpoint_interval=interval,
        smooth_steps=before,
        recomputed_steps=extra[0],
        checkpoints_stored=extra[1],
        peak_states_stored=extra[2],
        rhs_evaluations=model.rhs_calls + extra[3],
        vjp_evaluations=vjp.calls + extra[4],
        event_evaluations=model.event_calls,
    )
