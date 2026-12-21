"""A state reset at the located event of a fixed-step RK4 flow, forward and reverse.

The flow ``x' = f(t, x, theta)`` is integrated by the fixed-step RK4 of
:func:`uncertis.numerics.integrate_fixed_step` until the event function
``g(t, x, theta)`` first goes from positive to non-positive on the grid. The
crossing ``t*`` is located on the cubic Hermite interpolant of the event step
(the locator of :func:`~uncertis.numerics.rk4_event_sensitivity`), the state
``x^- = x_h(t*)`` is replaced by ``y^+ = R(t*, x^-, theta)`` (the reset map),
and the flow continues from ``(t*, y^+)`` to a final time ``T`` by RK4 with
``N`` equal steps of size ``(T - t*) / N``. A bouncing ball is the canonical
case: ``g`` is the height and ``R`` reverses and scales the velocity. The
objective is evaluated at ``T``. Two functions differentiate this object:

- :func:`rk4_event_reset_sensitivity`: forward mode, the state sensitivity at
  ``T``, the jump of the sensitivity at the reset and ``dt*/dtheta``;
- :func:`rk4_event_reset_adjoint_gradient`: reverse mode, the gradient of
  ``J(theta) = psi(x(T), theta)`` by one reverse sweep through the run after
  the reset and then the reverse sweep through the event of
  :func:`~uncertis.numerics.rk4_event_adjoint_gradient`.

Which discrete object is differentiated. The grid before the event, the event
step ``n``, the cubic Hermite interpolant of that step and the Illinois root
``t*`` are those of ``rk4_event_sensitivity(..., event_derivative="locator")``
and of ``rk4_event_adjoint_gradient`` (``t*`` treated as the exact root of
``g(t, x_h(t), theta) = 0``; see the module docstring of
:mod:`uncertis.numerics.ode.event_adjoint`). After the reset the step count
``N`` is held fixed (the smallest integer with ``(T - t*) / N`` not above the
step ``h``, or the ``after_steps`` that the caller gives) and the step is
``(T - t*) / N``, so it depends on ``t*``, and through ``t*`` on ``theta``;
that dependence is differentiated. The derivative is that of a smooth function
of ``theta`` between changes of the event step and of ``N``. It is not the
derivative of the exact hybrid flow: it differs from it by the discretisation
error of the flow and of the interpolant (``O(h^3)`` from the time slope of
the cubic, as for the event itself).

How the run after the reset is differentiated, derived here
([EQ-NUM-ODE-010]). The run from ``(t*, y^+)`` to ``T`` is written in the time
``u = (t - t*) / (T - t*)`` in ``[0, 1]``, ``dx/du = (T - t*) f(t* + u (T -
t*), x, theta)``, and integrated by RK4 with ``N`` steps of size ``1/N``. This
is the same method as RK4 with the step ``(T - t*) / N`` (the same
floating-point operations only up to rounding), and it turns ``t*`` into one
more parameter of an ordinary fixed-step flow, so the forward tangent of
:func:`~uncertis.numerics.rk4_state_sensitivity` and the checkpointed reverse
sweep of :func:`~uncertis.numerics.rk4_adjoint_gradient` apply to it without a
second implementation. The initial state ``y^+`` is passed through the initial
sensitivity (forward) or the initial adjoint (reverse). The state sensitivity
jump at the reset, ``dy^+/dtheta = R_x (D + v dt*/dtheta) + R_t dt*/dtheta +
R_theta``, is the discrete form of the saltation matrix of hybrid systems (the
form of the saltation matrix, classical, was not read for this module).

Status and limits (ADR-0378, experimental inside a stable package)
    * Only RK4 with a fixed step, one reset, a parameter vector constant in
      time, the same right-hand side before and after the reset (a change of
      mode is not covered). Several resets (a second event before ``T``) are
      refused, not computed.
    * The right-hand side, the event, the reset map and the cost are
      differentiated automatically (dual numbers forward, the reverse tape
      backward) and must be written with arithmetic operators and
      :class:`~uncertis.numerics.admath` functions. User Jacobians, vector-
      Jacobian products and event gradients are not accepted. After the reset
      the right-hand side and the reset are evaluated with a dual or tape
      *time* argument, so a right-hand side that depends on ``t`` must use
      ``admath`` (``math.sin(t)`` is refused there); an autonomous right-hand
      side is unaffected.
    * Refused ([EQ-NUM-ODE-010]): a crossing that is not clearly transversal
      (the rule of [EQ-NUM-ODE-006]); no crossing before ``T``; a crossing
      within ``horizon_margin`` steps of ``T``; a reset that leaves the state
      in the event region or on the switching surface with the flow not
      leaving it (a degenerate, sticking reset; a Zeno sequence is refused at its
      second impact as a second event); a second crossing on the grid, or a dip
      of the interpolated ``g`` inside one step (a heuristic that can miss a
      dip narrower than the step and can refuse a trajectory that never
      crosses), on the way from the reset to ``T``; a touch of zero; and a
      search that ``max_steps`` cut short before it reached ``T``.
    * The post-reset run is screened for a second event by one extra forward
      pass of ``N`` steps; the counts report it.
    * The objective of the reverse route is a terminal cost ``psi(x(T),
      theta)``; the event time and a running cost after the reset are not
      terms of it.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-004], [EQ-NUM-ODE-005],
    [EQ-NUM-ODE-006], [EQ-NUM-ODE-007], [EQ-NUM-ODE-009], [EQ-NUM-ODE-010],
    [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6] (Runge-Kutta
    methods and dense output), [REF-GRIEWANK-WALTHER-2008, Chapter 3]
    (derivatives of a fixed program); both are cited as classical background
    and were not read for this module, whose jump terms are derived in
    ADR-0378.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_float as _positive
from uncertis.core._dense import plain_dot as _dot
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError, Dual
from uncertis.numerics.autodiff.reverse import vector_jacobian_product
from uncertis.numerics.ode.adjoint import (
    StateCost,
    _forward_step,
    _positive_int,
    rk4_adjoint_gradient,
)
from uncertis.numerics.ode.event_adjoint import _run_event_adjoint
from uncertis.numerics.ode.event_sensitivity import (
    DEFAULT_GRAZING_TOLERANCE,
    DEFAULT_TRANSVERSALITY_TOLERANCE,
    EventNotFoundError,
    Matrix,
    ParametricEvent,
    ParametricRhs,
    UnresolvedEventError,
    _Model,
    _screen_step,
    _split_dual,
    _vector,
    rk4_event_sensitivity,
    rk4_state_sensitivity,
)

ResetMap = Callable[[Any, Sequence[Any], Sequence[Any]], Sequence[Any]]
"""``R(t, x, theta)`` returning the state after the reset (length of ``x``)."""

DEFAULT_HORIZON_MARGIN = 1e-6
"""Default width, in steps, of the band around ``T`` in which an event counts as
"at the final time"."""

RESET_REFUSALS = (
    "no-event-before-final-time",
    "event-at-final-time",
    "second-event",
    "immediate-recrossing",
    "step-budget-exhausted",
)
"""The values of :attr:`EventResetError.reason`."""


class EventResetError(ValueError):
    """The run with a reset is refused for a reason the flow itself decides.

    Raised by :func:`rk4_event_reset_sensitivity` and
    :func:`rk4_event_reset_adjoint_gradient` when no single reset occurs
    before the final time, or the reset does not lead to a smooth run to the
    final time. The attribute ``reason`` is one of :data:`RESET_REFUSALS`:

    ``"no-event-before-final-time"``
        ``g`` does not reach zero before ``T`` (nothing resets).
    ``"step-budget-exhausted"``
        ``max_steps`` ended the search before the steps that reach ``T`` had
        been tried, so it is not known whether an event occurs before ``T``
        (raise ``max_steps``).
    ``"event-at-final-time"``
        the crossing is within ``horizon_margin`` steps of ``T``.
    ``"second-event"``
        ``g`` crosses zero again, or the interpolated ``g`` of one step dips
        clearly below zero and returns, between the reset and ``T`` (several
        resets are not covered; a real Zeno sequence is refused at its second
        impact). The in-step test is a heuristic of [EQ-NUM-ODE-006]: it can
        miss a dip narrower than the step, and it can refuse a trajectory
        whose true ``g`` never crosses zero (reduce the step).
    ``"immediate-recrossing"``
        the reset puts the state in the event region (``g`` below the band
        around zero) or on the surface with the flow not leaving it (the rate
        of ``g`` not clearly positive): a degenerate, sticking reset such as a
        ball with zero restitution, or an identity reset. A reset that lands
        at ``g`` in ``(-band, 0)`` with a clearly positive rate is accepted:
        the band is the tolerance of the position.

    A crossing that is not transversal and a touch of zero raise
    :class:`~uncertis.numerics.NonTransversalEventError` as for the plain
    event routes.

    References:
        [EQ-NUM-ODE-010].

    """

    @_equation("EQ-NUM-ODE-010")
    def __init__(self, reason: str, message: str) -> None:
        """Store the reason and the message.

        References:
            [EQ-NUM-ODE-010]. No mathematical equation is evaluated.

        """
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class EventResetSensitivity:
    """State at ``T`` after one reset and its exact discrete sensitivity.

    Args:
        event_time: The located ``t*`` (before the reset).
        event_state: ``x^- = x_h(t*)`` before the reset.
        reset_state: ``y^+ = R(t*, x^-, theta)``.
        final_state: ``x(T)`` after ``steps_after`` RK4 steps from the reset.
        time_sensitivity: ``dt*/dtheta`` (length ``p``).
        event_state_sensitivity: ``d x^-/dtheta`` (``n x p``), the total
            derivative of the event state including the event-time term.
        reset_state_sensitivity: ``d y^+/dtheta = R_x d x^-/dtheta + R_t
            dt*/dtheta + R_theta`` (``n x p``): the sensitivity just after
            the reset.
        final_sensitivity: ``d x(T)/dtheta`` (``n x p``), the total
            derivative of the discrete object described in the module
            docstring, the dependence of the post-reset step on ``t*``
            included.
        event_rate: ``r = g_t + g_x v`` at ``t*`` (negative).
        steps_before: Steps taken by the search (the last holds the event).
        steps_after: ``N``, the number of RK4 steps from the reset to ``T``.
        step: The step ``h`` of the run before the reset.
        step_after: ``(T - t*) / N``.
        rhs_evaluations: Calls of the right-hand side (the search, the run
            after the reset, and the screening pass; a dual call counts one).
        event_evaluations: Calls of the event function.
        screening_steps: Forward steps of the screening pass (``N``).
        method: Always ``"rk4"``.
        derivative_of: States which object is differentiated.

    References:
        [EQ-NUM-ODE-010].

    """

    event_time: float
    event_state: tuple[float, ...]
    reset_state: tuple[float, ...]
    final_state: tuple[float, ...]
    time_sensitivity: tuple[float, ...]
    event_state_sensitivity: tuple[tuple[float, ...], ...]
    reset_state_sensitivity: tuple[tuple[float, ...], ...]
    final_sensitivity: tuple[tuple[float, ...], ...]
    event_rate: float
    steps_before: int
    steps_after: int
    step: float
    step_after: float
    rhs_evaluations: int
    event_evaluations: int
    screening_steps: int
    method: str = "rk4"
    derivative_of: str = (
        "the located event of the discrete RK4 flow (Hermite locator), the reset "
        "map, and the discrete RK4 run of fixed step count to the final time "
        "with the step (T - t*)/N"
    )


@dataclass(frozen=True, slots=True)
class EventResetAdjointGradient:
    """Terminal cost after one reset, its gradient and the work of the sweeps.

    Args:
        objective: ``J = psi(x(T), theta)``.
        gradient: ``dJ/dtheta`` (length ``p``), the exact derivative of the
            discrete object of the module docstring.
        initial_adjoint: ``dJ/dx_0`` (length ``n``) at fixed ``theta``.
        event_time: The located ``t*``.
        event_state: ``x^- = x_h(t*)``.
        reset_state: ``y^+ = R(t*, x^-, theta)``.
        final_state: ``x(T)``.
        event_rate: ``r = g_t + g_x v`` at ``t*`` (negative).
        event_multiplier: ``mu = (J_t + J_x v) / r`` of the jump term, with
            ``J_t`` and ``J_x`` the partial derivatives of ``J`` with respect
            to the event time and the event state (everything after the
            event, the reset included, is a function of those).
        reset_adjoint: ``dJ/dy^+`` (length ``n``), the cotangent of the
            state just after the reset.
        steps_before: Steps taken by the search (the last holds the event).
        steps_after: ``N``, the number of RK4 steps from the reset to ``T``.
        step: The step ``h`` before the reset.
        step_after: ``(T - t*) / N``.
        checkpoint_interval: The interval that was requested (both sweeps).
        recomputed_steps: Forward steps repeated by the two checkpointed
            sweeps.
        checkpoints_stored: States kept by the forward sweeps (both).
        peak_states_stored: Largest number of states held at one time by
            either sweep.
        rhs_evaluations: Plain evaluations of the right-hand side.
        vjp_evaluations: Evaluations of the vector-Jacobian product pair.
        event_evaluations: Evaluations of the event function.
        screening_steps: Forward steps of the screening pass (``N``).
        method: Always ``"rk4"``.
        derivative_of: States which object is differentiated.

    References:
        [EQ-NUM-ODE-010].

    """

    objective: float
    gradient: tuple[float, ...]
    initial_adjoint: tuple[float, ...]
    event_time: float
    event_state: tuple[float, ...]
    reset_state: tuple[float, ...]
    final_state: tuple[float, ...]
    event_rate: float
    event_multiplier: float
    reset_adjoint: tuple[float, ...]
    steps_before: int
    steps_after: int
    step: float
    step_after: float
    checkpoint_interval: int
    recomputed_steps: int
    checkpoints_stored: int
    peak_states_stored: int
    rhs_evaluations: int
    vjp_evaluations: int
    event_evaluations: int
    screening_steps: int
    method: str = "rk4"
    derivative_of: str = (
        "the located event of the discrete RK4 flow (Hermite locator), the reset "
        "map, and the discrete RK4 run of fixed step count to the final time "
        "with the step (T - t*)/N"
    )


@_equation("EQ-NUM-ODE-010")
def _check_settings(
    step: float,
    final_time: float,
    t0: float,
    margin: float,
    after_steps: int | None,
) -> tuple[float, float, float, float, int | None]:
    """Validate the settings that the two routes share.

    Args:
        step: Step ``h`` before the reset.
        final_time: Final time ``T``.
        t0: Initial time.
        margin: ``horizon_margin``.
        after_steps: Fixed number of steps after the reset, or ``None``.

    Returns:
        ``(h, T, t0, margin, after_steps)`` as floats and an optional int.

    Raises:
        ValueError: If a number is not finite, ``step`` or ``margin`` is not
            positive, ``T`` is not above ``t0`` or ``after_steps`` is not an
            integer ``>= 1``.

    References:
        [EQ-NUM-ODE-010]. No mathematical equation is evaluated.

    """
    h = _positive(step, "step")
    start = float(t0)
    if not math.isfinite(start):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    end = float(final_time)
    if not (math.isfinite(end) and end > start):
        raise ValueError(
            f"final_time must be finite and above t0={start!r}, got {final_time!r}"
        )
    band = _positive(margin, "horizon_margin")
    count = (
        None if after_steps is None else _positive_int(after_steps, "after_steps", 1)
    )
    return h, end, start, band, count


@_equation("EQ-NUM-ODE-010")
def _search_limit(
    final_time: float, t0: float, h: float, max_steps: int
) -> tuple[int, bool]:
    """Return the steps to try (capped by ``max_steps``) and whether it cuts.

    The first value is ``min(max_steps, ceil((T - t0)/h))``; the second is true
    when ``max_steps`` is the smaller one, so that a search that finds nothing
    is not conclusive.

    References:
        [EQ-NUM-ODE-010]. The number ``ceil((T - t_0) / h)`` is evaluated.

    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    natural = max(1, math.ceil((final_time - t0) / h))
    return min(max_steps, natural), max_steps < natural


@_equation("EQ-NUM-ODE-010")
def _not_found(
    error: EventNotFoundError, final_time: float, h: float, limit: int, cut: bool
) -> EventResetError:
    """Return the refusal for a search that found no event.

    References:
        [EQ-NUM-ODE-010]. No mathematical equation is evaluated.

    """
    if cut:
        return EventResetError(
            "step-budget-exhausted",
            f"max_steps={limit} ended the search at t<T={final_time!r} "
            f"({limit} steps of size {h!r}) before an event was found: "
            "raise max_steps",
        )
    return EventResetError(
        "no-event-before-final-time",
        f"no event before the final time T={final_time!r} ({limit} steps of "
        f"size {h!r}): nothing is reset",
    )


@_equation("EQ-NUM-ODE-010")
def _require_before_horizon(
    time: float, final_time: float, h: float, margin: float
) -> None:
    """Refuse an event at or after the final time.

    Raises:
        EventResetError: With reason ``"no-event-before-final-time"`` if
            ``t*`` is later than ``T`` by more than ``margin h``, and with
            ``"event-at-final-time"`` if it is within ``margin h`` of ``T``.

    References:
        [EQ-NUM-ODE-010]. The comparison of ``T - t*`` with ``margin h`` is
        evaluated.

    """
    gap = final_time - time
    if gap < -margin * h:
        raise EventResetError(
            "no-event-before-final-time",
            f"the event is located at t*={time!r}, after the final time "
            f"T={final_time!r}: nothing is reset before T",
        )
    if gap <= margin * h:
        raise EventResetError(
            "event-at-final-time",
            f"the event at t*={time!r} is within {margin!r} steps of the final "
            f"time T={final_time!r}: the run after the reset is empty",
        )


@_equation("EQ-NUM-ODE-010")
def _post_steps(final_time: float, time: float, h: float, after: int | None) -> int:
    """Return the number ``N`` of RK4 steps from the reset to ``T``.

    References:
        [EQ-NUM-ODE-010]. ``N = ceil((T - t*) / h)`` (at least one) is evaluated.

    """
    if after is not None:
        return after
    return max(1, math.ceil((final_time - time) / h))


@_equation("EQ-NUM-ODE-010")
def _scaled_rhs(rhs: ParametricRhs, final_time: float, p: int) -> ParametricRhs:
    """Return the right-hand side of the run after the reset in the time ``u``.

    The parameter vector is ``(theta, t*)``: the function returns
    ``(T - t*) f(t* + u (T - t*), x, theta)``, the right-hand side of
    ``dx/du`` on ``u`` in ``[0, 1]``.

    Args:
        rhs: ``f(t, x, theta)``.
        final_time: ``T``.
        p: Number of parameters ``theta`` (the vector has ``p + 1`` entries).

    Returns:
        The scaled right-hand side.

    References:
        [EQ-NUM-ODE-010]. The scaled right-hand side is evaluated.

    """

    def scaled(u: float, x: Sequence[Any], th: Sequence[Any]) -> Sequence[Any]:
        """Return ``(T - t*) f(t* + u (T - t*), x, theta)``.

        References:
            [EQ-NUM-ODE-010]. The scaled right-hand side is evaluated.

        """
        start = th[p]
        span = final_time - start
        slope = rhs(start + u * span, x, th[:p])
        return [span * item for item in slope]

    return scaled


@_equation("EQ-NUM-ODE-010")
def _plain_reset(
    reset: ResetMap, time: float, state: Sequence[float], theta: Sequence[float]
) -> list[float]:
    """Return ``R(t*, x^-, theta)`` for real arguments.

    Raises:
        ValueError: If the length is not that of the state or an entry is not
            finite.
        TypeError: If an entry is not a real number.

    References:
        [EQ-NUM-ODE-010]. The reset map is evaluated.

    """
    out = list(reset(time, list(state), list(theta)))
    return _vector(out, len(state), "reset(t, x, theta)")


@_equation("EQ-NUM-ODE-010")
def _reset_derivatives(
    reset: ResetMap, time: float, state: Sequence[float], theta: Sequence[float]
) -> tuple[list[float], list[float], Matrix, Matrix]:
    """Return ``y^+``, ``R_t``, ``R_x`` and ``R_theta`` from one dual evaluation.

    Raises:
        ValueError: If the reset has the wrong length or is not finite.
        TypeError: If it returns something that is not a real number or a
            first-order dual.
        AutodiffUnsupportedError: If it calls a ``math`` function on a dual.

    References:
        [EQ-NUM-ODE-010]. The reset map and its Jacobians are evaluated.

    """
    n, p = len(state), len(theta)
    width = 1 + n + p
    seed_t = Dual(time, [1.0 if j == 0 else 0.0 for j in range(width)])
    xs = [
        Dual(state[i], [1.0 if j == 1 + i else 0.0 for j in range(width)])
        for i in range(n)
    ]
    ths = [
        Dual(theta[j], [1.0 if k == 1 + n + j else 0.0 for k in range(width)])
        for j in range(p)
    ]
    output = reset(cast(float, seed_t), xs, ths)
    if len(output) != n:
        raise ValueError(f"reset(t, x, theta) has length {len(output)}, expected {n}")
    values: list[float] = []
    r_t: list[float] = []
    r_x: Matrix = []
    r_theta: Matrix = []
    for item in output:
        value, tangent = _split_dual(item, width, "reset(t, x, theta)")
        values.append(value)
        r_t.append(tangent[0])
        r_x.append(tangent[1 : 1 + n])
        r_theta.append(tangent[1 + n :])
    return values, r_t, r_x, r_theta


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-010")
def _reset_pullback(
    reset: ResetMap,
    time: float,
    state: Sequence[float],
    theta: Sequence[float],
    cotangent: Sequence[float],
) -> tuple[float, list[float], list[float]]:
    """Return ``(R_t' w, R_x' w, R_theta' w)`` by one sweep of the reverse tape.

    Raises:
        AutodiffUnsupportedError: If the reset converts a tape variable to
            ``float``.
        ValueError: If the result is not finite.

    References:
        [EQ-NUM-ODE-010], [EQ-AD-REVERSE-001].

    """
    n = len(state)

    def mapped(v: Sequence[Any]) -> Sequence[Any]:
        """Return ``R`` on the concatenated inputs ``(t, x, theta)``.

        References:
            [EQ-NUM-ODE-010]. The reset map is evaluated.

        """
        return reset(v[0], tuple(v[1 : 1 + n]), tuple(v[1 + n :]))

    try:
        both = vector_jacobian_product(mapped, [time, *state, *theta], list(cotangent))
    except AutodiffUnsupportedError as error:
        raise AutodiffUnsupportedError(
            "the reset map cannot be traced by reverse mode (write it with "
            f"arithmetic operators and admath): {error}"
        ) from error
    vector = _vector(both, 1 + n + len(theta), "vector-Jacobian product of the reset")
    return vector[0], vector[1 : 1 + n], vector[1 + n :]


@_equation("EQ-NUM-ODE-006")
@_equation("EQ-NUM-ODE-010")
def _screen_post_run(
    model: _Model,
    start: float,
    y_plus: list[float],
    span: tuple[float, int],
    settings: tuple[float, float, float],
) -> None:
    """Refuse a reset that re-crosses at once and a second event before ``T``.

    First the reset point is tested: ``g`` below ``-band`` is the event region
    (immediate re-crossing), and ``g`` within ``band`` of zero needs the rate
    ``g_t + g_x f`` to be positive and above ``tol`` times the local scale of
    its terms (the flow leaves the surface). Then ``N`` forward steps are taken
    with the arithmetic of the plain RK4 and ``g`` is screened on each: a value
    ``<= 0`` is a second event, a dip below zero and back inside one step is
    refused as a pair of crossings, and a touch is refused as non-transversal.

    Args:
        model: Right-hand side and event of the original (unscaled) flow.
        start: ``t*``.
        y_plus: The state after the reset.
        span: ``(step_after, N)``.
        settings: ``(g(t_0), grazing tolerance, transversality tolerance)``;
            ``band = grazing * g(t_0)``.

    Raises:
        EventResetError: With reason ``"immediate-recrossing"`` or
            ``"second-event"``.
        NonTransversalEventError: For a touch of zero.

    References:
        [EQ-NUM-ODE-006], [EQ-NUM-ODE-010]. The event function and its rate
        are evaluated on the grid of the run after the reset.

    """
    h2, count = span
    g_start, graze, tol = settings
    band = graze * g_start
    t = start
    y = list(y_plus)
    f = model.slope(t, y)
    g, g_t, g_x, _ = model.event_data(t, y)
    rate = g_t + _dot(g_x, f)
    scale = abs(g_t) + sum(abs(a * b) for a, b in zip(g_x, f, strict=True))
    if g <= -band:
        raise EventResetError(
            "immediate-recrossing",
            f"the reset leaves the event function at g={g!r}, below the band "
            f"-{band!r} around zero: the state is already in the event region",
        )
    if g <= band and not rate > tol * scale:
        raise EventResetError(
            "immediate-recrossing",
            f"the reset puts the state on the switching surface (g={g!r}, band "
            f"{band!r}) and the flow does not leave it (dg/dt={rate!r} is not "
            f"above {tol!r} times its local scale {scale!r}): the next "
            "crossing is immediate",
        )
    for index in range(1, count + 1):
        y_new = _forward_step(model, t, y, h2)
        t_new = start + index * h2
        f_new = model.slope(t_new, y_new)
        g_new, gt_new, gx_new, _ = model.event_data(t_new, y_new)
        rate_new = gt_new + _dot(gx_new, f_new)
        if g_new <= 0.0:
            raise EventResetError(
                "second-event",
                f"g reaches {g_new!r} <= 0 at t={t_new!r} on the way from the "
                f"reset at t*={start!r} to the final time: a second event "
                "(several resets are not covered)",
            )
        try:
            _screen_step((h2, t, t_new), (g, g_new), (rate, rate_new), g_start, graze)
        except UnresolvedEventError as error:
            raise EventResetError("second-event", str(error)) from error
        t, y, g, rate = t_new, y_new, g_new, rate_new


@_equation("EQ-NUM-ODE-004")
@_equation("EQ-NUM-ODE-005")
@_equation("EQ-NUM-ODE-006")
@_equation("EQ-NUM-ODE-010")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives forward tangent propagation. Jump conditions at a reset and "
        "corrections for event timing require separate sources."
    ),
)
@_scientific_method(
    "uncertis.rk4_event_reset_sensitivity",
    operation="numerics.ode.event_reset_sensitivity",
)
def rk4_event_reset_sensitivity(
    rhs: ParametricRhs,
    event: ParametricEvent,
    reset: ResetMap,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    final_time: float,
    t0: float = 0.0,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    after_steps: int | None = None,
    transversality_tolerance: float = DEFAULT_TRANSVERSALITY_TOLERANCE,
    grazing_tolerance: float = DEFAULT_GRAZING_TOLERANCE,
    horizon_margin: float = DEFAULT_HORIZON_MARGIN,
    max_steps: int = 1_000_000,
) -> EventResetSensitivity:
    """Integrate through one reset at an event and differentiate in forward mode.

    Locates the first crossing of ``g`` of the fixed-step RK4 flow with
    :func:`~uncertis.numerics.rk4_event_sensitivity` (locator derivative),
    applies the reset ``y^+ = R(t*, x^-, theta)``, and continues by RK4 to
    ``final_time`` with ``N`` equal steps ([EQ-NUM-ODE-010]). The returned
    ``final_sensitivity`` is ``d x(T)/dtheta`` of that discrete object, the
    dependence of the post-reset step ``(T - t*)/N`` on ``t*`` included; the
    jump of the sensitivity at the reset is ``reset_state_sensitivity`` against
    ``event_state_sensitivity``. For a scalar cost ``psi(x(T), theta)`` the
    gradient is ``psi_x' final_sensitivity + psi_theta``.

    Args:
        rhs: ``f(t, x, theta)``; arithmetic operators and ``admath`` only.
        event: ``g(t, x, theta)``, positive at ``t0``.
        reset: ``R(t, x, theta)`` returning ``n`` entries; arithmetic operators
            and ``admath`` only.
        theta: Parameter vector (``p`` entries, constant in time).
        y0: Initial state (``n`` entries).
        step: Fixed step ``h > 0`` before the reset.
        final_time: ``T``, above ``t0``.
        t0: Initial time.
        initial_sensitivity: ``dx(t0)/dtheta`` (``n x p``, default zeros).
        after_steps: ``N``, the number of steps after the reset. Default:
            ``max(1, ceil((T - t*)/h))``, held fixed for the derivative.
        transversality_tolerance: As in
            :func:`~uncertis.numerics.rk4_event_sensitivity`; it also sets how
            clearly the flow must leave the surface after a reset that lands
            on it.
        grazing_tolerance: Band around zero for a touch and for the position
            of the reset state, in units of ``g(t0)``.
        horizon_margin: An event within this many steps of ``T`` (or after it
            by that much) is refused as being at the final time.
        max_steps: Largest number of steps of the search (also capped at the
            number of steps that reach ``T``).

    Returns:
        The event, the reset state, the sensitivities and the work done.

    Raises:
        ValueError: If an input is invalid, ``g(t0)`` is not positive, a
            state, sensitivity or event value is not finite, or the reset
            returns the wrong length.
        TypeError: If an entry is not a real number or a function returns
            something that is not a number or dual.
        EventResetError: If there is no event before ``T`` or it is at ``T``,
            the reset re-crosses at once, or a second event occurs before
            ``T``.
        NonTransversalEventError: If the crossing is not clearly transversal
            or ``g`` touches zero.
        AutodiffUnsupportedError: If a function calls a ``math`` function on a
            dual.

    Equation:
        [EQ-NUM-ODE-010].

    References:
        [EQ-NUM-ODE-004], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
        [EQ-NUM-ODE-010], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    h, end, start, margin, after = _check_settings(
        step, final_time, t0, horizon_margin, after_steps
    )
    tol = _positive(transversality_tolerance, "transversality_tolerance")
    graze = _positive(grazing_tolerance, "grazing_tolerance")
    limit, cut = _search_limit(end, start, h, max_steps)
    try:
        found = rk4_event_sensitivity(
            rhs,
            event,
            theta,
            y0,
            step=h,
            t0=start,
            initial_sensitivity=initial_sensitivity,
            event_derivative="locator",
            transversality_tolerance=tol,
            grazing_tolerance=graze,
            max_steps=limit,
        )
    except EventNotFoundError as error:
        raise _not_found(error, end, h, limit, cut) from error
    time = found.time
    _require_before_horizon(time, end, h, margin)
    parameters = _vector(theta, None, "theta")
    n, p = len(found.state), len(parameters)
    y_plus, r_t, r_x, r_theta = _reset_derivatives(reset, time, found.state, parameters)
    x_minus = [list(row) for row in found.total_state_sensitivity]
    dt = found.time_sensitivity
    jump = [
        [
            math.fsum([r_x[i][k] * x_minus[k][j] for k in range(n)])
            + r_t[i] * dt[j]
            + r_theta[i][j]
            for j in range(p)
        ]
        for i in range(n)
    ]
    count = _post_steps(end, time, h, after)
    h2 = (end - time) / count
    screen = _Model(rhs, parameters, n, None, None, event, None)
    g_start = screen.event_value(start, _vector(y0, None, "y0"))
    _screen_post_run(screen, time, y_plus, (h2, count), (g_start, graze, tol))
    augmented = [*parameters, time]
    seeds = [[*row, 0.0] for row in jump]
    run = rk4_state_sensitivity(
        _scaled_rhs(rhs, end, p),
        augmented,
        y_plus,
        step=1.0 / count,
        steps=count,
        initial_sensitivity=seeds,
    )
    sens = run.final_sensitivity
    final = [[sens[i][j] + sens[i][p] * dt[j] for j in range(p)] for i in range(n)]
    return EventResetSensitivity(
        event_time=time,
        event_state=found.state,
        reset_state=tuple(y_plus),
        final_state=run.final_state,
        time_sensitivity=dt,
        event_state_sensitivity=found.total_state_sensitivity,
        reset_state_sensitivity=tuple(tuple(row) for row in jump),
        final_sensitivity=tuple(tuple(row) for row in final),
        event_rate=found.event_rate,
        steps_before=found.steps,
        steps_after=count,
        step=h,
        step_after=h2,
        rhs_evaluations=found.rhs_evaluations + run.rhs_evaluations + screen.rhs_calls,
        event_evaluations=found.event_evaluations + screen.event_calls,
        screening_steps=count,
    )


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-009")
@_equation("EQ-NUM-ODE-010")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the reverse sweep on the differentiable path. The event-reset "
        "and crossing-time terms are outside this source location."
    ),
)
@_scientific_method(
    "uncertis.rk4_event_reset_adjoint_gradient",
    operation="numerics.ode.event_reset_cost_gradient",
)
def rk4_event_reset_adjoint_gradient(
    rhs: ParametricRhs,
    event: ParametricEvent,
    reset: ResetMap,
    cost: StateCost,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    final_time: float,
    t0: float = 0.0,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    after_steps: int | None = None,
    transversality_tolerance: float = DEFAULT_TRANSVERSALITY_TOLERANCE,
    grazing_tolerance: float = DEFAULT_GRAZING_TOLERANCE,
    horizon_margin: float = DEFAULT_HORIZON_MARGIN,
    max_steps: int = 1_000_000,
    checkpoint_interval: int = 1,
) -> EventResetAdjointGradient:
    """Return ``psi(x(T), theta)`` after one reset and its gradient by reverse mode.

    The object differentiated is the one of
    :func:`rk4_event_reset_sensitivity`. The run after the reset is swept in
    reverse first (the checkpointed sweep of
    :func:`~uncertis.numerics.rk4_adjoint_gradient` on the run in the time
    ``u`` with the parameter vector ``(theta, t*)``), which gives ``J``, its
    partial derivatives with respect to ``theta`` and ``t*`` and the cotangent
    ``lambda^+ = dJ/dy^+``. The reset is pulled back by one vector-Jacobian
    product (``R_x' lambda^+``, ``R_t' lambda^+``, ``R_theta' lambda^+``), and
    the result is the partial derivatives of ``J`` with respect to the event
    time, the event state and the parameters, which
    :func:`~uncertis.numerics.rk4_event_adjoint_gradient` turns into the
    gradient with the jump term of the located event and the sweep through the
    steps before it ([EQ-NUM-ODE-010], [EQ-NUM-ODE-009]). The number of
    evaluations does not depend on the number of parameters.

    Args:
        rhs: ``f(t, x, theta)``; arithmetic operators and ``admath`` only.
        event: ``g(t, x, theta)``, positive at ``t0``.
        reset: ``R(t, x, theta)`` returning ``n`` entries.
        cost: ``psi(x, theta)`` at the final time, differentiated on the tape.
        theta: Parameter vector.
        y0: Initial state.
        step: Fixed step ``h > 0`` before the reset.
        final_time: ``T``, above ``t0``.
        t0: Initial time.
        initial_sensitivity: ``dx(t0)/dtheta`` (``n x p``, default zeros).
        after_steps: ``N``; see :func:`rk4_event_reset_sensitivity`.
        transversality_tolerance: See :func:`rk4_event_reset_sensitivity`.
        grazing_tolerance: See :func:`rk4_event_reset_sensitivity`.
        horizon_margin: See :func:`rk4_event_reset_sensitivity`.
        max_steps: Largest number of steps of the search.
        checkpoint_interval: ``c >= 1`` for both sweeps (the steps before the
            event step and the steps after the reset).

    Returns:
        The cost, the gradient, ``dJ/dx_0``, the event and reset data, the
        cotangent of the reset and the counts of work and storage.

    Raises:
        ValueError: If an input is invalid, ``g(t0)`` is not positive, a
            state, event, cost or derivative is not finite, or the reset
            returns the wrong length.
        TypeError: If an entry is not a real number.
        EventResetError: As for :func:`rk4_event_reset_sensitivity`.
        NonTransversalEventError: If the crossing is not clearly transversal
            or ``g`` touches zero.
        AutodiffUnsupportedError: If the right-hand side, the event, the reset
            or the cost calls a ``math`` function on a tape variable.

    Equation:
        [EQ-NUM-ODE-010], [EQ-NUM-ODE-009].

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-009], [EQ-NUM-ODE-010],
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    h, end, start, margin, after = _check_settings(
        step, final_time, t0, horizon_margin, after_steps
    )
    tol = _positive(transversality_tolerance, "transversality_tolerance")
    graze = _positive(grazing_tolerance, "grazing_tolerance")
    interval = _positive_int(checkpoint_interval, "checkpoint_interval", 1)
    limit, cut = _search_limit(end, start, h, max_steps)
    initial = _vector(y0, None, "y0")
    n = len(initial)
    seen: dict[str, Any] = {}

    def cost_data(
        time: float, point: list[float], parameters: list[float]
    ) -> tuple[float, float, list[float], list[float]]:
        """Run the reset and the sweep after it; return ``J`` and its partials.

        References:
            [EQ-NUM-ODE-010], [EQ-NUM-ODE-007]. The reset and the objective
            after it are evaluated, and their derivatives swept.

        """
        _require_before_horizon(time, end, h, margin)
        p = len(parameters)
        y_plus = _plain_reset(reset, time, point, parameters)
        count = _post_steps(end, time, h, after)
        h2 = (end - time) / count
        screen = _Model(rhs, parameters, n, None, None, event, None)
        g_start = screen.event_value(start, initial)
        _screen_post_run(screen, time, y_plus, (h2, count), (g_start, graze, tol))

        def terminal(x: Sequence[Any], th: Sequence[Any]) -> Any:
            """Return ``psi(x, theta)`` with ``t*`` dropped from the parameters.

            References:
                [EQ-NUM-ODE-010]. The cost is evaluated.

            """
            return cost(x, th[:p])

        sweep = rk4_adjoint_gradient(
            _scaled_rhs(rhs, end, p),
            [*parameters, time],
            y_plus,
            step=1.0 / count,
            steps=count,
            terminal_cost=terminal,
            checkpoint_interval=interval,
        )
        cotangent = list(sweep.initial_adjoint)
        d_time, d_state, d_theta = _reset_pullback(
            reset, time, point, parameters, cotangent
        )
        partial_theta = [
            a + b for a, b in zip(sweep.gradient[:p], d_theta, strict=True)
        ]
        seen.update(
            y_plus=y_plus,
            final=sweep.final_state,
            cotangent=cotangent,
            count=count,
            h2=h2,
            sweep=sweep,
            screen=screen,
        )
        return sweep.objective, d_time + sweep.gradient[p], d_state, partial_theta

    try:
        record = _run_event_adjoint(
            rhs,
            event,
            cost_data,
            theta,
            y0,
            step=h,
            max_steps=limit,
            t0=start,
            initial_sensitivity=initial_sensitivity,
            vjp_y=None,
            vjp_theta=None,
            event_gradient=None,
            transversality_tolerance=tol,
            grazing_tolerance=graze,
            checkpoint_interval=interval,
        )
    except EventNotFoundError as error:
        raise _not_found(error, end, h, limit, cut) from error
    sweep = seen["sweep"]
    screen = seen["screen"]
    return EventResetAdjointGradient(
        objective=record.objective,
        gradient=record.gradient,
        initial_adjoint=record.initial_adjoint,
        event_time=record.event_time,
        event_state=record.event_state,
        reset_state=tuple(seen["y_plus"]),
        final_state=tuple(seen["final"]),
        event_rate=record.event_rate,
        event_multiplier=record.event_multiplier,
        reset_adjoint=tuple(seen["cotangent"]),
        steps_before=record.steps,
        steps_after=seen["count"],
        step=h,
        step_after=seen["h2"],
        checkpoint_interval=interval,
        recomputed_steps=record.recomputed_steps + sweep.recomputed_steps,
        checkpoints_stored=record.checkpoints_stored + sweep.checkpoints_stored,
        peak_states_stored=max(record.peak_states_stored, sweep.peak_states_stored),
        rhs_evaluations=record.rhs_evaluations
        + sweep.rhs_evaluations
        + screen.rhs_calls,
        vjp_evaluations=record.vjp_evaluations + sweep.vjp_evaluations,
        event_evaluations=record.event_evaluations + screen.event_calls,
        screening_steps=seen["count"],
    )
