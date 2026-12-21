"""Exact discrete sensitivities of fixed-step RK4 and of an ODE event time.

For ``x' = f(t, x, theta)`` integrated by the classical fourth-order
Runge-Kutta method with a fixed step (the arithmetic of
:func:`uncertis.numerics.integrate_fixed_step`), this module propagates the
state sensitivity ``S = dx/dtheta`` together with the state. The update of
``S`` is the exact derivative of the actual step map, stage by stage
([EQ-NUM-ODE-004]); it is not a Runge-Kutta step applied to a continuous
adjoint or to a finite-difference Jacobian. For a right-hand side written with
arithmetic operators (where a dual evaluates the same floating-point
operations as a float) the state it returns is the very state
:func:`~uncertis.numerics.integrate_fixed_step` returns, entry by entry.

Two entry points:

- :func:`rk4_state_sensitivity`: the state and ``S`` on the whole grid (the
  fixed-time sensitivity of the discrete map).
- :func:`rk4_event_sensitivity`: the time ``t*`` at which an event function
  ``g(t, x, theta)`` first reaches zero from above, the state there, the
  derivative ``dt*/dtheta`` and the total derivative of the event state
  ([EQ-NUM-ODE-005]).

What the event derivative is. The crossing is located inside the last step
on the cubic Hermite interpolant of the state (the same locator as
:func:`~uncertis.numerics.integrate_to_event`), and the sensitivity ``S`` is
interpolated on the same step by the cubic Hermite interpolant of ``S`` with
the slopes ``S' = f_x S + f_theta``. With ``event_derivative="locator"``
(the default) ``dt*/dtheta`` is the implicit-function derivative of the
equation the locator solves, ``g(t, x_h(t; theta), theta) = 0`` with the
Hermite interpolant ``x_h`` of the grid values: its numerator uses the
theta-derivative of ``x_h`` (the interpolated ``S``) and its denominator the
time slope of ``x_h``. It is the derivative of the computed ``t*`` (up to the
root tolerance of the locator), and differs from the derivative of the exact
flow by ``O(h^3)``, because the time slope of a cubic Hermite interpolant is
only third-order accurate. With ``event_derivative="flow"`` the denominator
uses ``f(t*, x_h(t*), theta)`` instead: the implicit-function derivative of
the continuous event equation under the discrete flow approximation, which
is ``O(h^4)`` accurate against the exact flow but is not the derivative of the
computed ``t*``; the two differ by ``O(h^3)``. Neither is a bound: the orders
are those measured by the convergence studies in the tests. Which step holds
the crossing (event detection) and how accurate the flow is are separate
matters: the located time is a root of the interpolant to the locator
tolerance, so its error is the integration and interpolation error, not a
detection error.

An event is refused, never reported as a zero derivative, when the crossing
is not clearly transversal ([EQ-NUM-ODE-006]): when the rate ``dg/dt`` at
``t*`` is not negative or is tiny against the local scale of its terms and of
the rates at the step ends. A step on which ``g`` comes within a tolerance of
zero without a sign change at a grid point raises
:class:`NonTransversalEventError` (a touch, for example ``g = (x - c)^2``),
and a step on which ``g`` dips clearly below zero and returns raises
:class:`UnresolvedEventError` (two crossings closer than the step, or a graze
the step cannot resolve; reduce the step).

Status and limits (ADR-0345, experimental inside a stable package)
    * Only RK4 with a fixed step. Other methods, adaptive steps and several
      events are not provided; the first sign change of ``g`` from positive
      to non-positive on the grid is the event. A state reset at that event
      is :func:`~uncertis.numerics.rk4_event_reset_sensitivity` (ADR-0378),
      which calls this function and continues to a final time.
    * A touch of zero is detected only on a step where the rate of ``g``
      changes sign and the interpolated minimum comes within a band of zero:
      ``grazing_tolerance`` times the larger end value of ``g`` on the step,
      or times ``g(t0)``, whichever is larger. A touch whose discrete minimum
      the RK4 amplitude error lifts above both is missed. If ``g`` has a later
      crossing, that later root is then returned as the event (a wrong event,
      with the derivative of that root); if there is none, the integration
      runs to ``max_steps`` and raises ``EventNotFoundError`` (with the default
      ``max_steps`` this takes long: set it to the horizon you expect).
    * The right-hand side and the event must be written with arithmetic
      operators and :class:`~uncertis.numerics.admath` functions for the
      automatic derivatives, or the caller supplies ``jacobian_y`` and
      ``jacobian_theta`` (and ``event_gradient``) explicitly.
    * ``theta`` is constant over the integration; ``x(t0)`` does not depend on
      ``theta`` unless ``initial_sensitivity`` says so.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [EQ-NUM-ODE-004], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
    [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6] (Runge-Kutta
    methods and dense output), [REF-GRIEWANK-WALTHER-2008, Chapter 3]
    (derivatives of the discrete map); both are cited as classical background
    and were not read for this module, whose formulas are derived in ADR-0345.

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
from uncertis.numerics.autodiff.forward import Dual
from uncertis.numerics.ode._shared import is_real as _is_real
from uncertis.numerics.ode.fixed_step import (
    UnresolvedEventError as UnresolvedEventError,
)
from uncertis.numerics.ode.fixed_step import (
    _hermite,
    _illinois,
)

Matrix = list[list[float]]
"""Dense matrix as a list of rows (state sensitivities are ``n x p``)."""

ParametricRhs = Callable[[float, Sequence[Any], Sequence[Any]], Sequence[Any]]
"""``f(t, x, theta)`` returning a sequence of the length of ``x``."""

ParametricEvent = Callable[[float, Sequence[Any], Sequence[Any]], Any]
"""``g(t, x, theta)`` returning a real number (or a dual during differentiation)."""

RhsJacobian = Callable[
    [float, Sequence[float], Sequence[float]], Sequence[Sequence[float]]
]
"""``(t, x, theta) -> df/dx`` (``n x n``) or ``df/dtheta`` (``n x p``)."""

EventGradient = Callable[
    [float, Sequence[float], Sequence[float]],
    tuple[float, Sequence[float], Sequence[float]],
]
"""``(t, x, theta) -> (dg/dt, dg/dx, dg/dtheta)``."""

DEFAULT_TRANSVERSALITY_TOLERANCE = 1e-6
"""Default refusal threshold of the event rate relative to its local scale."""

DEFAULT_GRAZING_TOLERANCE = 1e-6
"""Default band of the interpolated minimum of ``g`` on a step, relative to the
larger value of ``g`` at the two ends of that step."""

EVENT_DERIVATIVES = ("locator", "flow")
"""Choices of ``event_derivative`` (see the module docstring)."""


class NonTransversalEventError(ValueError):
    """The event is not clearly a transversal crossing; no derivative is given.

    Raised by :func:`rk4_event_sensitivity` when the rate ``dg/dt`` along the
    flow at the located crossing is not negative or is tiny against the
    local scale of its terms and of the rates at the ends of the step (the
    division by that rate would make the sensitivity ill-conditioned), and
    when ``g`` comes within the tolerance band of zero on a step without
    crossing it (a touch). Nothing is returned instead of a misleading zero.

    References:
        [EQ-NUM-ODE-006].

    """


class EventNotFoundError(RuntimeError):
    """No event occurred within the allowed number of steps.

    A :class:`RuntimeError` (so existing callers that catch ``RuntimeError``
    are unaffected) that the event routes raise only when the search for a
    crossing ends at ``max_steps``. It lets a caller tell that outcome from a
    ``RuntimeError`` raised by the user's own functions.

    References:
        [EQ-NUM-ODE-006].

    """


@dataclass(frozen=True, slots=True)
class FixedTimeSensitivity:
    """State and exact discrete state sensitivity of RK4 on the whole grid.

    Args:
        times: Grid times ``t_n = t_0 + n h``.
        states: States ``x_n`` (identical to those of
            :func:`~uncertis.numerics.integrate_fixed_step`).
        sensitivities: ``S_n = dx_n/dtheta`` as ``n x p`` tuples of rows, the
            derivative of the discrete map, not an approximation of the
            continuous sensitivity.
        step: Step size ``h``.
        rhs_evaluations: Calls of the right-hand side.
        jacobian_evaluations: Evaluations of the user Jacobians, one call of
            each of the two per count (zero when the
            derivatives came from forward-mode automatic differentiation, which
            evaluates the right-hand side once per stage).
        method: Always ``"rk4"``.

    References:
        [EQ-NUM-ODE-004].

    """

    times: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    sensitivities: tuple[tuple[tuple[float, ...], ...], ...]
    step: float
    rhs_evaluations: int
    jacobian_evaluations: int
    method: str = "rk4"

    @property
    @_equation("EQ-NUM-ODE-004")
    def final_state(self) -> tuple[float, ...]:
        """Return ``x_N``, the state at the end of the horizon.

        References:
            [EQ-NUM-ODE-004].

        """
        return self.states[-1]

    @property
    @_equation("EQ-NUM-ODE-004")
    def final_sensitivity(self) -> tuple[tuple[float, ...], ...]:
        """Return ``S_N = dx_N/dtheta``, the fixed-time sensitivity at the end.

        References:
            [EQ-NUM-ODE-004].

        """
        return self.sensitivities[-1]


@dataclass(frozen=True, slots=True)
class EventSensitivity:
    """Event time, event state and their derivatives with respect to ``theta``.

    What is differentiated is stated by ``derivative_of`` (see the module
    docstring and ``event_derivative``).

    Args:
        time: Event time ``t*`` located on the cubic Hermite interpolant.
        state: Interpolated state ``x(t*)``.
        state_sensitivity: Fixed-time sensitivity ``S`` interpolated to
            ``t*`` (``n x p``), before the event-time correction.
        time_sensitivity: ``dt*/dtheta`` (length ``p``).
        total_state_sensitivity: ``d x(t*)/dtheta = S + v dt*/dtheta``
            (``n x p``), with ``v`` the time slope used in the denominator.
        event_rate: ``dg/dt = g_t + g_x . v`` at ``t*`` (the denominator of
            ``dt*/dtheta``; negative for a downward crossing), where ``v`` is
            the time slope of the Hermite interpolant (``"locator"``) or the
            flow ``f`` at ``t*`` (``"flow"``).
        steps: Number of steps taken (the last one holds the crossing).
        step: Step size ``h``.
        rhs_evaluations: Calls of the right-hand side.
        jacobian_evaluations: Evaluations of the user Jacobians (one count is
            a call of ``jacobian_y`` together with a call of ``jacobian_theta``).
        event_evaluations: Calls of the event function (and of the user event
            gradient, which are made together).
        method: Always ``"rk4"``.
        event_derivative: ``"locator"`` or ``"flow"``.
        derivative_of: States which derivative this is.

    References:
        [EQ-NUM-ODE-005].

    """

    time: float
    state: tuple[float, ...]
    state_sensitivity: tuple[tuple[float, ...], ...]
    time_sensitivity: tuple[float, ...]
    total_state_sensitivity: tuple[tuple[float, ...], ...]
    event_rate: float
    steps: int
    step: float
    rhs_evaluations: int
    jacobian_evaluations: int
    event_evaluations: int
    method: str = "rk4"
    event_derivative: str = "locator"
    derivative_of: str = (
        "the equation solved by the Hermite locator: theta-derivative and time "
        "slope of the cubic Hermite interpolant of the grid state"
    )


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _vector(values: Sequence[float], size: int | None, name: str) -> list[float]:
    """Return a finite real vector of the required length.

    Args:
        values: Candidate entries.
        size: Required length, or ``None`` for any positive length.
        name: Name used in the error message.

    Returns:
        The entries as floats.

    Raises:
        ValueError: If the length is wrong or zero, or an entry is not finite.
        TypeError: If an entry is not a real number.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    entries = list(values)
    if size is None and not entries:
        raise ValueError(f"{name} must not be empty")
    if size is not None and len(entries) != size:
        raise ValueError(f"{name} has length {len(entries)}, expected {size}")
    out: list[float] = []
    for index, entry in enumerate(entries):
        if not _is_real(entry):
            raise TypeError(f"{name}[{index}] must be a real number")
        number = float(entry)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] is not finite: {number!r}")
        out.append(number)
    return out


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _matrix(
    values: Sequence[Sequence[float]], rows: int, cols: int, name: str
) -> Matrix:
    """Return a finite ``rows x cols`` real matrix as a list of rows.

    Args:
        values: Candidate rows.
        rows: Required number of rows.
        cols: Required number of columns.
        name: Name used in the error message.

    Returns:
        The matrix as floats.

    Raises:
        ValueError: If the shape is wrong or an entry is not finite.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    entries = [list(row) for row in values]
    if len(entries) != rows:
        raise ValueError(f"{name} has {len(entries)} rows, expected {rows}")
    return [_vector(row, cols, f"{name} row {i}") for i, row in enumerate(entries)]


@_equation("EQ-NUM-ODE-004")
def _tangent(a: Matrix, s: Matrix, b: Matrix) -> Matrix:
    """Return the stage derivative ``A S + B`` (an ``n x p`` matrix).

    Args:
        a: ``f_x`` at the stage (``n x n``).
        s: Stage sensitivity of the state (``n x p``).
        b: ``f_theta`` at the stage (``n x p``).

    Returns:
        ``K = f_x S + f_theta``, the derivative of the stage slope.

    References:
        [EQ-NUM-ODE-004].

    """
    size = len(s[0]) if s else 0
    return [
        [
            sum(a_ik * s[k][j] for k, a_ik in enumerate(a_row)) + b_row[j]
            for j in range(size)
        ]
        for a_row, b_row in zip(a, b, strict=True)
    ]


@_equation("EQ-NUM-ODE-004")
def _combine(base: Matrix, scale: float, k: Matrix) -> Matrix:
    """Return ``base + scale * k`` entry by entry.

    References:
        [EQ-NUM-ODE-004].

    """
    return [
        [x + scale * d for x, d in zip(row, krow, strict=True)]
        for row, krow in zip(base, k, strict=True)
    ]


class _Model:
    """Right-hand side, event and derivative sources of one integration.

    Holds the callables, the parameter vector and the evaluation counters, and
    produces the stage data (slope and the two Jacobians) either from the user
    Jacobians or from one forward-mode evaluation with dual seeds.

    References:
        [EQ-NUM-ODE-004], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    @_equation("EQ-NUM-ODE-004")
    def __init__(
        self,
        rhs: ParametricRhs,
        theta: list[float],
        size: int,
        jacobian_y: RhsJacobian | None,
        jacobian_theta: RhsJacobian | None,
        event: ParametricEvent | None,
        event_gradient: EventGradient | None,
    ) -> None:
        """Store the callables and reset the counters.

        Raises:
            ValueError: If only one of the two Jacobians is supplied.

        References:
            [EQ-NUM-ODE-004]. No equation is evaluated.

        """
        if (jacobian_y is None) != (jacobian_theta is None):
            raise ValueError("supply both jacobian_y and jacobian_theta, or neither")
        self.rhs = rhs
        self.theta = theta
        self.size = size
        self.parameters = len(theta)
        self.jacobian_y = jacobian_y
        self.jacobian_theta = jacobian_theta
        self.event = event
        self.event_gradient = event_gradient
        self.rhs_calls = 0
        self.jacobian_calls = 0
        self.event_calls = 0

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993",
        where="Section II.1",
        relation="background",
    )
    def _slope_of(self, output: Sequence[Any]) -> list[float]:
        """Check the length and finiteness of a right-hand-side value.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        if len(output) != self.size:
            raise ValueError(
                f"f(t, x, theta) has length {len(output)}, expected {self.size}"
            )
        return _vector(output, self.size, "f(t, x, theta)")

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993",
        where="Section II.1",
        relation="background",
    )
    def slope(self, t: float, y: Sequence[float]) -> list[float]:
        """Return ``f(t, x, theta)`` for real ``x`` (one call, no derivatives).

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        self.rhs_calls += 1
        return self._slope_of(self.rhs(t, list(y), self.theta))

    @_equation("EQ-NUM-ODE-004")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def stage(self, t: float, y: Sequence[float]) -> tuple[list[float], Matrix, Matrix]:
        """Return ``f``, ``f_x`` (``n x n``) and ``f_theta`` (``n x p``) at ``(t, x)``.

        With user Jacobians the slope and both matrices are three user calls;
        otherwise one evaluation of ``f`` on the seeds ``x_i + e_i eps`` and
        ``theta_j + e_(n+j) eps`` returns all three.

        Raises:
            ValueError: If a shape is wrong or a value is not finite.
            TypeError: If the right-hand side returns something that is not a
                real number or a first-order dual of the right length.

        References:
            [EQ-NUM-ODE-004], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        n, p = self.size, self.parameters
        if self.jacobian_y is not None and self.jacobian_theta is not None:
            f = self.slope(t, y)
            self.jacobian_calls += 1
            a = _matrix(self.jacobian_y(t, list(y), self.theta), n, n, "jacobian_y")
            b = _matrix(
                self.jacobian_theta(t, list(y), self.theta), n, p, "jacobian_theta"
            )
            return f, a, b
        width = n + p
        xs = [
            Dual(y[i], [1.0 if j == i else 0.0 for j in range(width)]) for i in range(n)
        ]
        ths = [
            Dual(self.theta[j], [1.0 if k == n + j else 0.0 for k in range(width)])
            for j in range(p)
        ]
        self.rhs_calls += 1
        output = self.rhs(t, xs, ths)
        if len(output) != n:
            raise ValueError(f"f(t, x, theta) has length {len(output)}, expected {n}")
        f = []
        a = []
        b = []
        for item in output:
            value, tangent = _split_dual(item, width, "f(t, x, theta)")
            f.append(value)
            a.append(tangent[:n])
            b.append(tangent[n:])
        return f, a, b

    @_equation("EQ-NUM-ODE-005")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def event_data(
        self, t: float, y: Sequence[float]
    ) -> tuple[float, float, list[float], list[float]]:
        """Return ``g``, ``g_t``, ``g_x`` and ``g_theta`` at ``(t, x)``.

        Raises:
            ValueError: If the event is not finite or a shape is wrong.

        References:
            [EQ-NUM-ODE-005], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        n, p = self.size, self.parameters
        assert self.event is not None
        self.event_calls += 1
        if self.event_gradient is not None:
            value = float(self.event(t, list(y), self.theta))
            if not math.isfinite(value):
                raise ValueError(f"event function is not finite at t={t!r}")
            g_t, g_x, g_theta = self.event_gradient(t, list(y), self.theta)
            return (
                value,
                _vector([g_t], 1, "event_gradient dg/dt")[0],
                _vector(g_x, n, "event_gradient dg/dx"),
                _vector(g_theta, p, "event_gradient dg/dtheta"),
            )
        width = 1 + n + p
        seed_t = Dual(t, [1.0 if j == 0 else 0.0 for j in range(width)])
        xs = [
            Dual(y[i], [1.0 if j == 1 + i else 0.0 for j in range(width)])
            for i in range(n)
        ]
        ths = [
            Dual(self.theta[j], [1.0 if k == 1 + n + j else 0.0 for k in range(width)])
            for j in range(p)
        ]
        value, tangent = _split_dual(
            self.event(cast(float, seed_t), xs, ths), width, "event"
        )
        return value, tangent[0], tangent[1 : 1 + n], tangent[1 + n :]

    @_equation("EQ-NUM-ODE-005")
    def event_value(self, t: float, y: Sequence[float]) -> float:
        """Return ``g(t, x, theta)`` for real ``x`` without derivatives.

        References:
            [EQ-NUM-ODE-005]. The event function is evaluated.

        """
        assert self.event is not None
        self.event_calls += 1
        value = float(self.event(t, list(y), self.theta))
        if not math.isfinite(value):
            raise ValueError(f"event function is not finite at t={t!r}")
        return value


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _split_dual(item: object, width: int, name: str) -> tuple[float, list[float]]:
    """Read the value and the tangent of a first-order dual (or a constant).

    Args:
        item: Output of a forward-mode evaluation.
        width: Number of seeded directions.
        name: Name used in the error message.

    Returns:
        The value and the tangent entries (zeros for a plain real number).

    Raises:
        TypeError: If ``item`` is neither a real number nor a first-order dual.
        ValueError: If the tangent length is wrong or an entry is not finite.

    References:
        [REF-GRIEWANK-WALTHER-2008, Section 3.1]. No equation is evaluated.

    """
    if isinstance(item, Dual):
        if item.order != 1 or len(item.tangent) != width:
            raise ValueError(f"{name} returned a dual of an unexpected shape")
        value = float(cast(float, item.value))
        tangent = [float(cast(float, entry)) for entry in item.tangent]
    elif _is_real(item):
        value = float(cast(float, item))
        tangent = [0.0] * width
    else:
        raise TypeError(f"{name} must return real numbers, got {type(item).__name__}")
    if not (math.isfinite(value) and all(math.isfinite(entry) for entry in tangent)):
        raise ValueError(f"{name} or its derivative is not finite")
    return value, tangent


@_equation("EQ-NUM-ODE-004")
def _rk4_step(
    model: _Model,
    t: float,
    y: list[float],
    s: Matrix,
    first: tuple[list[float], Matrix, Matrix],
    h: float,
) -> tuple[list[float], Matrix]:
    """Advance the state and its exact sensitivity by one RK4 step.

    The state arithmetic is the same expression, in the same order, as the
    step of :func:`uncertis.numerics.integrate_fixed_step`, so the state is
    bitwise identical. The sensitivity follows the derivative of every stage.

    Args:
        model: Right-hand side and derivative source.
        t: Grid time of the step start.
        y: State ``x_n``.
        s: Sensitivity ``S_n`` (``n x p``).
        first: ``(f, f_x, f_theta)`` at ``(t, x_n)``.
        h: Step size.

    Returns:
        ``(x_(n+1), S_(n+1))``.

    References:
        [EQ-NUM-ODE-004].

    """
    f1, a1, b1 = first
    k1 = _tangent(a1, s, b1)
    half = 0.5 * h
    y2 = [a + half * k for a, k in zip(y, f1, strict=True)]
    s2 = _combine(s, half, k1)
    f2, a2, b2 = model.stage(t + half, y2)
    k2 = _tangent(a2, s2, b2)
    y3 = [a + half * k for a, k in zip(y, f2, strict=True)]
    s3 = _combine(s, half, k2)
    f3, a3, b3 = model.stage(t + half, y3)
    k3 = _tangent(a3, s3, b3)
    y4 = [a + h * k for a, k in zip(y, f3, strict=True)]
    s4 = _combine(s, h, k3)
    f4, a4, b4 = model.stage(t + h, y4)
    k4 = _tangent(a4, s4, b4)
    sixth = h / 6.0
    new = [
        a + sixth * (p + 2.0 * q + 2.0 * r + w)
        for a, p, q, r, w in zip(y, f1, f2, f3, f4, strict=True)
    ]
    new_s = [
        [
            x + sixth * (p + 2.0 * q + 2.0 * r + w)
            for x, p, q, r, w in zip(row, r1, r2, r3, r4, strict=True)
        ]
        for row, r1, r2, r3, r4 in zip(s, k1, k2, k3, k4, strict=True)
    ]
    return new, new_s


@_equation("EQ-NUM-ODE-004")
def _prepare(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    initial_sensitivity: Sequence[Sequence[float]] | None,
    jacobian_y: RhsJacobian | None,
    jacobian_theta: RhsJacobian | None,
    event: ParametricEvent | None,
    event_gradient: EventGradient | None,
    t0: float,
) -> tuple[_Model, list[float], Matrix, float]:
    """Validate the common inputs and build the model, ``x_0``, ``S_0``, ``t_0``.

    Raises:
        ValueError: If a vector is empty or not finite, or a shape is wrong.
        TypeError: If an entry is not a real number.

    References:
        [EQ-NUM-ODE-004]. No equation is evaluated.

    """
    start = float(t0)
    if not math.isfinite(start):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    state = _vector(y0, None, "y0")
    parameters = _vector(theta, None, "theta")
    size, count = len(state), len(parameters)
    if initial_sensitivity is None:
        s0 = [[0.0] * count for _ in range(size)]
    else:
        s0 = _matrix(initial_sensitivity, size, count, "initial_sensitivity")
    model = _Model(
        rhs, parameters, size, jacobian_y, jacobian_theta, event, event_gradient
    )
    return model, state, s0, start


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-004")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the rule for propagating tangents through the discrete "
        "arithmetic of each RK4 step. The integration rule is separately "
        "sourced."
    ),
)
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
@_scientific_method(
    "uncertis.rk4_state_sensitivity", operation="numerics.ode.state_sensitivity"
)
def rk4_state_sensitivity(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    steps: int,
    t0: float = 0.0,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    jacobian_y: RhsJacobian | None = None,
    jacobian_theta: RhsJacobian | None = None,
) -> FixedTimeSensitivity:
    """Integrate ``x' = f(t, x, theta)`` by RK4 with the exact discrete tangent.

    The state follows ``x_(n+1) = x_n + h Phi`` of [EQ-NUM-ODE-001] and the
    sensitivity ``S_n = dx_n/dtheta`` the derivative of that very map,
    ``S_(n+1) = S_n + h/6 (K_1 + 2 K_2 + 2 K_3 + K_4)`` with the stage
    derivatives of [EQ-NUM-ODE-004]. This is the derivative of the discrete
    map, which for fixed ``h`` differs from the continuous sensitivity by the
    global error ``O(h^4)``; it equals a finite difference of the same
    discrete map, not of the exact flow.

    Args:
        rhs: ``f(t, x, theta)`` returning a sequence of length ``n``; written
            with arithmetic operators and ``admath`` functions unless both
            Jacobians are supplied.
        theta: Parameter vector (``p`` entries, constant in time).
        y0: Initial state ``x(t0)`` (``n`` entries).
        step: Fixed step ``h > 0``.
        steps: Number of steps ``N >= 0``.
        t0: Initial time.
        initial_sensitivity: ``dx(t0)/dtheta`` as an ``n x p`` matrix
            (default zeros).
        jacobian_y: Optional ``(t, x, theta) -> f_x`` (``n x n``).
        jacobian_theta: Optional ``(t, x, theta) -> f_theta`` (``n x p``);
            supply both Jacobians or neither.

    Returns:
        Grid times, states, sensitivities and the work done.

    Raises:
        ValueError: If an input is empty, not finite or of the wrong shape, or
            a state or sensitivity becomes non-finite.
        TypeError: If an entry is not a real number or the right-hand side does
            not return numbers or duals.
        AutodiffUnsupportedError: If the right-hand side calls ``math``
            functions on a dual (use ``admath``, or pass the Jacobians).

    Equation:
        [EQ-NUM-ODE-004].

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-004],
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    h = _positive(step, "step")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    model, y, s, start = _prepare(
        rhs, theta, y0, initial_sensitivity, jacobian_y, jacobian_theta, None, None, t0
    )
    times = [start]
    states = [tuple(y)]
    sens = [tuple(tuple(row) for row in s)]
    t = start
    for index in range(1, steps + 1):
        first = model.stage(t, y)
        y, s = _rk4_step(model, t, y, s, first, h)
        if not (
            all(math.isfinite(v) for v in y)
            and all(math.isfinite(v) for row in s for v in row)
        ):
            raise ValueError(f"state or sensitivity is not finite after step {index}")
        t = start + index * h
        times.append(t)
        states.append(tuple(y))
        sens.append(tuple(tuple(row) for row in s))
    return FixedTimeSensitivity(
        tuple(times),
        tuple(states),
        tuple(sens),
        h,
        model.rhs_calls,
        model.jacobian_calls,
    )


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-005")
def _interpolate_matrix(
    fraction: float,
    h: float,
    start: tuple[Matrix, Matrix],
    end: tuple[Matrix, Matrix],
) -> Matrix:
    """Evaluate the cubic Hermite interpolant of a matrix over one step.

    Args:
        fraction: Fraction of the step in ``[0, 1]``.
        h: Step size.
        start: ``(S_n, S'_n)``.
        end: ``(S_(n+1), S'_(n+1))``.

    Returns:
        The interpolated matrix, entry by entry as in [EQ-NUM-ODE-002].

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-005].

    """
    (s0, d0), (s1, d1) = start, end
    return [
        _hermite(fraction, h, r0, q0, r1, q1)
        for r0, q0, r1, q1 in zip(s0, d0, s1, d1, strict=True)
    ]


@_equation("EQ-NUM-ODE-006")
def _interior_minimum(
    h: float, g0: float, g1: float, rate0: float, rate1: float
) -> float | None:
    """Return the smallest interior value of the cubic through ``g`` and ``dg/dt``.

    The cubic Hermite interpolant of ``g`` over one step from the values
    ``g0, g1`` and the rates ``rate0, rate1`` (rates times ``h`` are the
    slopes in the step fraction) is minimised where its derivative, a
    quadratic, changes sign from negative to positive.

    Args:
        h: Step size.
        g0: ``g`` at the step start.
        g1: ``g`` at the step end.
        rate0: ``dg/dt`` along the flow at the step start.
        rate1: ``dg/dt`` along the flow at the step end.

    Returns:
        The value at the interior local minimum, or ``None`` when there is no
        interior local minimum.

    References:
        [EQ-NUM-ODE-006]. The cubic interpolant and its stationary point are
        evaluated.

    """
    c = h * rate0
    a = 2.0 * (g0 - g1) + c + h * rate1
    b = 3.0 * (g1 - g0) - 2.0 * c - h * rate1
    # d/dtheta = 3 a theta^2 + 2 b theta + c, a local minimum where it rises
    # through zero.
    candidates: list[float] = []
    disc = b * b - 3.0 * a * c
    if disc >= 0.0:
        # Stable roots of 3 a x^2 + 2 b x + c (no cancellation when a is tiny).
        q = -(b + math.copysign(math.sqrt(disc), b))
        if q != 0.0:
            candidates.append(c / q)
            if a != 0.0:
                candidates.append(q / (3.0 * a))
    candidates = [theta for theta in candidates if 6.0 * a * theta + 2.0 * b > 0.0]
    values = [
        ((a * theta + b) * theta + c) * theta + g0
        for theta in candidates
        if 0.0 < theta < 1.0
    ]
    return min(values) if values else None


@_equation("EQ-NUM-ODE-006")
def _screen_step(
    span: tuple[float, float, float],
    values: tuple[float, float],
    rates: tuple[float, float],
    g_start: float,
    graze: float,
) -> None:
    """Refuse a step on which ``g`` dips towards zero or below without crossing.

    Applies the rule of [EQ-NUM-ODE-006] to a step with ``g > 0`` at both ends:
    when the rate of ``g`` changes sign from negative to non-negative, the
    minimum of the cubic Hermite interpolant of ``g`` is compared with the
    band around zero.

    Args:
        span: ``(h, t_n, t_(n+1))``, the step size and the two grid times.
        values: ``(g_n, g_(n+1))``.
        rates: ``dg/dt`` along the flow at the two ends.
        g_start: ``g(t_0)``.
        graze: The grazing tolerance (a fraction of ``max(g_n, g_(n+1))`` and of
            ``g_start``).

    Raises:
        UnresolvedEventError: If the interpolated minimum is clearly negative.
        NonTransversalEventError: If it is inside the band around zero.

    References:
        [EQ-NUM-ODE-006]. The interpolated minimum is evaluated.

    """
    h, t, t_new = span
    g, g_new = values
    rate, rate_new = rates
    if rate < 0.0 <= rate_new:
        low = _interior_minimum(h, g, g_new, rate, rate_new)
        band = graze * max(g, g_new)
        global_band = graze * g_start
        if low is not None and low < -band:
            raise UnresolvedEventError(
                f"the interpolated g dips to {low!r} and returns inside one step "
                f"[{t!r}, {t_new!r}]: two crossings closer than the step, "
                "or a graze the step cannot resolve; reduce the step"
            )
        if low is not None and low <= max(band, global_band):
            raise NonTransversalEventError(
                "the event function comes within the tolerance band of "
                f"zero without crossing it: the interpolated minimum {low!r} "
                f"on [{t!r}, {t_new!r}] is within {graze!r} times the larger "
                f"end value {max(g, g_new)!r} of the step, or times g(t0)="
                f"{g_start!r}, of zero; no derivative is given"
            )


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-004")
@_equation("EQ-NUM-ODE-005")
@_equation("EQ-NUM-ODE-006")
@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the forward differentiation primitive. Root location and the "
        "event sensitivity formula are separate."
    ),
)
@_source(
    "REF-HAIRER-NORSETT-WANNER-1993",
    where="Sections II.1 and II.6",
    relation="background",
)
@_scientific_method(
    "uncertis.rk4_event_sensitivity", operation="numerics.ode.event_sensitivity"
)
def rk4_event_sensitivity(
    rhs: ParametricRhs,
    event: ParametricEvent,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    t0: float = 0.0,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    jacobian_y: RhsJacobian | None = None,
    jacobian_theta: RhsJacobian | None = None,
    event_gradient: EventGradient | None = None,
    event_derivative: str = "locator",
    transversality_tolerance: float = DEFAULT_TRANSVERSALITY_TOLERANCE,
    grazing_tolerance: float = DEFAULT_GRAZING_TOLERANCE,
    max_steps: int = 1_000_000,
) -> EventSensitivity:
    """Locate an event of an RK4 flow and differentiate its time and state.

    Integrates ``x' = f(t, x, theta)`` with the fixed-step RK4 of
    :func:`rk4_state_sensitivity` until ``g(t, x, theta)`` first goes from
    positive to non-positive, locates the crossing on the cubic Hermite
    interpolant of the state inside the last step, interpolates the
    sensitivity ``S`` to the located time with the cubic Hermite interpolant
    of ``S``, and returns ``dt*/dtheta = -(g_x S + g_theta)/(g_t + g_x v)``
    and ``d x(t*)/dtheta = S + v dt*/dtheta`` ([EQ-NUM-ODE-005]), where ``v``
    is the time slope of the Hermite interpolant of the state at ``t*``
    (``event_derivative="locator"``, the derivative of the computed ``t*``)
    or the flow ``f(t*, x(t*), theta)`` (``"flow"``, the derivative of the
    continuous event equation under the discrete flow; see the module
    docstring for the orders of both). All derivatives are evaluated at the
    located ``t*`` and the interpolated state. A crossing that is not clearly
    transversal, a touch of zero and an unresolved pair of crossings are
    refused ([EQ-NUM-ODE-006]).

    Args:
        rhs: ``f(t, x, theta)``; see :func:`rk4_state_sensitivity`.
        event: ``g(t, x, theta)`` returning a real number; written with
            arithmetic operators and ``admath`` functions unless
            ``event_gradient`` is supplied. It must be positive at ``t0``.
        theta: Parameter vector.
        y0: Initial state.
        step: Fixed step ``h > 0``.
        t0: Initial time.
        initial_sensitivity: ``dx(t0)/dtheta`` (default zeros).
        jacobian_y: Optional ``f_x``; supply both Jacobians or neither.
        jacobian_theta: Optional ``f_theta``.
        event_gradient: Optional ``(t, x, theta) -> (g_t, g_x, g_theta)``.
        event_derivative: ``"locator"`` (default) or ``"flow"``.
        transversality_tolerance: The crossing is refused when
            ``-dg/dt <= tol * R`` with ``R`` the largest of the local scale
            ``|g_t| + sum_i |g_x,i v_i|`` of the terms of the rate at ``t*``
            and the absolute rates at the two ends of the step holding the
            crossing. A refusal threshold, not an accuracy statement: the
            sensitivity is amplified by about ``1/tol`` at it (a transversal
            crossing with a very small rate can be accepted with a very large
            derivative).
        grazing_tolerance: Half-width of the band around zero for the
            interpolated minimum of ``g`` on a step on which ``g`` does not
            change sign, in units of the larger of ``g(t0)`` and the larger
            of the two end values of ``g`` on the step: inside the band the
            step is refused as a touch; below it as an unresolved pair of
            crossings.
        max_steps: Largest number of steps before giving up. A touch that the
            step does not resolve (module docstring) is not detected: a later
            root of ``g`` is returned, or the integration ends here with
            ``EventNotFoundError``.

    Returns:
        Event time and state, the sensitivities, and the work done.

    Raises:
        ValueError: If an input is invalid, ``g(t0)`` is not positive, or a
            state, sensitivity or event value is not finite.
        TypeError: If an entry is not a real number or a function returns
            something that is not a number or dual.
        NonTransversalEventError: If the crossing is not clearly transversal
            or the event function touches zero.
        UnresolvedEventError: If ``g`` dips below zero and returns inside one
            step.
        EventNotFoundError: If no event occurs within ``max_steps`` steps (a
            :class:`RuntimeError`).

    Equation:
        [EQ-NUM-ODE-004], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006].

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-004], [EQ-NUM-ODE-005],
        [EQ-NUM-ODE-006], [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and
        II.6], [REF-DOWELL-JARRATT-1971], [REF-GRIEWANK-WALTHER-2008,
        Chapter 3].

    """
    h = _positive(step, "step")
    tol = _positive(transversality_tolerance, "transversality_tolerance")
    graze = _positive(grazing_tolerance, "grazing_tolerance")
    if event_derivative not in EVENT_DERIVATIVES:
        raise ValueError(
            f"event_derivative must be one of {EVENT_DERIVATIVES}, "
            f"got {event_derivative!r}"
        )
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    model, y, s, start = _prepare(
        rhs,
        theta,
        y0,
        initial_sensitivity,
        jacobian_y,
        jacobian_theta,
        event,
        event_gradient,
        t0,
    )
    t = start
    first = model.stage(t, y)
    g, g_t, g_x, _ = model.event_data(t, y)
    if not (math.isfinite(g) and g > 0.0):
        raise ValueError(f"event function must be positive at the start, got {g!r}")
    g_start = g
    rate = g_t + _dot(g_x, first[0])
    for steps in range(1, max_steps + 1):
        y_new, s_new = _rk4_step(model, t, y, s, first, h)
        if not (
            all(math.isfinite(v) for v in y_new)
            and all(math.isfinite(v) for row in s_new for v in row)
        ):
            raise ValueError(f"state or sensitivity is not finite after step {steps}")
        t_new = start + steps * h
        second = model.stage(t_new, y_new)
        g_new, gt_new, gx_new, _ = model.event_data(t_new, y_new)
        if not math.isfinite(g_new):
            raise ValueError(f"event function is not finite at t={t_new!r}")
        rate_new = gt_new + _dot(gx_new, second[0])
        if g_new <= 0.0:
            return _locate(
                model,
                (t, y, s, first),
                (t_new, y_new, s_new, second),
                (g, g_new),
                (rate, rate_new),
                steps,
                (h, tol, event_derivative),
            )
        _screen_step((h, t, t_new), (g, g_new), (rate, rate_new), g_start, graze)
        t, y, s, first, g, rate = t_new, y_new, s_new, second, g_new, rate_new
    raise EventNotFoundError(f"no event within {max_steps} steps of size {h!r}")


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-005")
def _hermite_slope(
    fraction: float,
    h: float,
    start: Sequence[float],
    start_slope: Sequence[float],
    end: Sequence[float],
    end_slope: Sequence[float],
) -> list[float]:
    """Return the time derivative of the cubic Hermite interpolant of one step.

    Args:
        fraction: Fraction of the step in ``[0, 1]``.
        h: Step size.
        start: ``x_n``.
        start_slope: ``f(t_n, x_n)``.
        end: ``x_(n+1)``.
        end_slope: ``f(t_(n+1), x_(n+1))``.

    Returns:
        ``d/dt`` of the interpolant of [EQ-NUM-ODE-002] at ``t_n + fraction h``.

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-005].

    """
    s2 = fraction * fraction
    d00 = 6.0 * s2 - 6.0 * fraction
    d10 = 3.0 * s2 - 4.0 * fraction + 1.0
    d01 = -d00
    d11 = 3.0 * s2 - 2.0 * fraction
    return [
        (d00 * a + d01 * b) / h + d10 * da + d11 * db
        for a, da, b, db in zip(start, start_slope, end, end_slope, strict=True)
    ]


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-005")
@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
def _locate_fraction(
    model: _Model,
    t: float,
    h: float,
    start: tuple[Sequence[float], Sequence[float]],
    end: tuple[Sequence[float], Sequence[float]],
    values: tuple[float, float],
) -> float:
    """Return the step fraction at which ``g`` vanishes on the Hermite cubic.

    This is the locator of :func:`rk4_event_sensitivity`: the Illinois root of
    ``g`` on the cubic Hermite interpolant of the grid state and slope.

    Args:
        model: Right-hand side and event with their counters.
        t: Start of the step.
        h: Step size.
        start: ``(x_n, f(t_n, x_n))``.
        end: ``(x_(n+1), f(t_(n+1), x_(n+1)))``.
        values: ``(g_n, g_(n+1))`` with ``g_n > 0 >= g_(n+1)``.

    Returns:
        The fraction ``theta`` in ``[0, 1]`` of the located time
        ``t + theta h``.

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-005], [REF-DOWELL-JARRATT-1971].

    """
    (y, f_old), (y_new, f_new) = start, end

    def on_cubic(fraction: float) -> float:
        """Return ``g`` on the Hermite interpolant of the state at ``fraction``.

        References:
            [EQ-NUM-ODE-002].

        """
        state = _hermite(fraction, h, y, f_old, y_new, f_new)
        return model.event_value(t + fraction * h, state)

    return _illinois(on_cubic, values[0], values[1])


@_equation("EQ-NUM-ODE-006")
def _require_transversal(
    time: float,
    gradient: tuple[float, Sequence[float]],
    flow: Sequence[float],
    rates: tuple[float, float],
    tol: float,
) -> float:
    """Return ``dg/dt`` at the crossing or refuse a non-transversal one.

    Args:
        time: Located event time (for the message).
        gradient: ``(g_t, g_x)`` at the crossing.
        flow: The time slope ``v`` of the state used in ``g_t + g_x v``.
        rates: ``dg/dt`` along the flow at the two ends of the step.
        tol: Transversality tolerance.

    Returns:
        ``g_t + g_x v``, negative and clear of its local scale.

    Raises:
        NonTransversalEventError: If the rule of [EQ-NUM-ODE-006] fails.

    References:
        [EQ-NUM-ODE-006]. The rate and its local scale are evaluated.

    """
    g_t, g_x = gradient
    rate = g_t + _dot(g_x, flow)
    scale = abs(g_t) + sum(abs(a * b) for a, b in zip(g_x, flow, strict=True))
    reference = max(scale, abs(rates[0]), abs(rates[1]))
    if not (rate < 0.0 and -rate > tol * reference):
        raise NonTransversalEventError(
            f"the crossing at t*={time!r} is not clearly transversal: "
            f"dg/dt={rate!r} is not below -{tol!r} times the local scale "
            f"{reference!r}; no derivative is given"
        )
    return rate


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-005")
@_equation("EQ-NUM-ODE-006")
@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
def _locate(
    model: _Model,
    begin: tuple[float, list[float], Matrix, tuple[list[float], Matrix, Matrix]],
    end: tuple[float, list[float], Matrix, tuple[list[float], Matrix, Matrix]],
    values: tuple[float, float],
    rates: tuple[float, float],
    steps: int,
    settings: tuple[float, float, str],
) -> EventSensitivity:
    """Locate the crossing in the last step and differentiate it.

    Args:
        model: Right-hand side and event with their counters.
        begin: ``(t_n, x_n, S_n, stage data)`` at the step start.
        end: The same at the step end.
        values: ``(g_n, g_(n+1))`` with ``g_n > 0 >= g_(n+1)``.
        rates: ``dg/dt`` along the flow at the two ends of the step.
        steps: Number of steps taken.
        settings: ``(h, tolerance, event_derivative)``.

    Returns:
        The event time, state and sensitivities.

    Raises:
        NonTransversalEventError: If the rate at the located crossing is not
            clearly negative against its local scale.

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
        [REF-DOWELL-JARRATT-1971].

    """
    t, y, s, first = begin
    _, y_new, s_new, second = end
    h, tol, mode = settings
    f_old, a_old, b_old = first
    f_new, a_new, b_new = second
    d_old = _tangent(a_old, s, b_old)
    d_new = _tangent(a_new, s_new, b_new)

    fraction = _locate_fraction(model, t, h, (y, f_old), (y_new, f_new), values)
    time = t + fraction * h
    state = _hermite(fraction, h, y, f_old, y_new, f_new)
    sens = _interpolate_matrix(fraction, h, (s, d_old), (s_new, d_new))
    if mode == "locator":
        flow = _hermite_slope(fraction, h, y, f_old, y_new, f_new)
    else:
        flow = model.slope(time, state)
    _, g_t, g_x, g_theta = model.event_data(time, state)
    rate = _require_transversal(time, (g_t, g_x), flow, rates, tol)
    count = model.parameters
    dt = [
        -(sum(g_x[i] * sens[i][j] for i in range(model.size)) + g_theta[j]) / rate
        for j in range(count)
    ]
    total = [
        [sens[i][j] + flow[i] * dt[j] for j in range(count)] for i in range(model.size)
    ]
    label = (
        "the equation solved by the Hermite locator: theta-derivative and time "
        "slope of the cubic Hermite interpolant of the grid state"
        if mode == "locator"
        else "the continuous event equation under the discrete RK4 flow "
        "approximation (f at the located point), not the Hermite locator"
    )
    return EventSensitivity(
        time,
        tuple(state),
        tuple(tuple(row) for row in sens),
        tuple(dt),
        tuple(tuple(row) for row in total),
        rate,
        steps,
        h,
        model.rhs_calls,
        model.jacobian_calls,
        model.event_calls,
        "rk4",
        mode,
        label,
    )
