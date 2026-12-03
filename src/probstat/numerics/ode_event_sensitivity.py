"""Exact discrete sensitivities of fixed-step RK4 and of an ODE event time.

For ``x' = f(t, x, theta)`` integrated by the classical fourth-order
Runge-Kutta method with a fixed step (the arithmetic of
:func:`probstat.numerics.integrate_fixed_step`), this module propagates the
state sensitivity ``S = dx/dtheta`` together with the state. The update of
``S`` is the exact derivative of the actual step map, stage by stage
([EQ-NUM-ODE-004]); it is not a Runge-Kutta step applied to a continuous
adjoint or to a finite-difference Jacobian. The state it returns is the very
state :func:`~probstat.numerics.integrate_fixed_step` returns, entry by entry.

Two entry points:

- :func:`rk4_state_sensitivity`: the state and ``S`` on the whole grid (the
  fixed-time sensitivity of the discrete map).
- :func:`rk4_event_sensitivity`: the time ``t*`` at which an event function
  ``g(t, x, theta)`` first reaches zero from above, the state there, the
  derivative ``dt*/dtheta`` and the total derivative of the event state
  ([EQ-NUM-ODE-005]).

What the event derivative is, and what it is not. The crossing is located
inside the last step on the cubic Hermite interpolant of the state (the same
locator as :func:`~probstat.numerics.integrate_to_event`), and the sensitivity
``S`` is interpolated on the same step by the cubic Hermite interpolant of
``S`` with the slopes ``S' = f_x S + f_theta``. The derivative ``dt*/dtheta``
is then the implicit-function derivative of the *continuous* event equation
``g(t, x(t; theta), theta) = 0``, evaluated with the discrete flow
approximation (grid states and their exact discrete tangents, interpolated
to ``t*``). It is not the derivative of the output of the Hermite locator
with respect to ``theta``, and not the derivative of a root of the grid
function alone: its error is the interpolation error ``O(h^4)`` plus the
global error of the discrete flow, both reported by the convergence study in
the tests, not by a bound here. Event detection resolution (which step holds
the crossing) and integration error are different things; only the second
shrinks the error of ``t*``.

An event is refused, never reported as a zero derivative, when it is not a
transversal crossing ([EQ-NUM-ODE-006]): when the rate ``dg/dt`` along the
flow at ``t*`` is not clearly negative, or when ``g`` touches zero without
crossing it (a grazing event, for example ``g = (x - c)^2``), which the
interpolated minimum of ``g`` on a step reveals.

Status and limits (ADR-0345, experimental inside a stable package)
    * Only RK4 with a fixed step. Other methods, adaptive steps, resets and
      several events are not provided; the first sign change of ``g`` from
      positive to non-positive on the grid is the event (a pair of roots
      inside one step is reported as a grazing event when the interpolated
      minimum of ``g`` shows it).
    * The right-hand side and the event must be written with arithmetic
      operators and :class:`~probstat.numerics.admath` functions for the
      automatic derivatives, or the caller supplies ``jacobian_y`` and
      ``jacobian_theta`` (and ``event_gradient``) explicitly.
    * ``theta`` is constant over the integration; ``x(t0)`` does not depend on
      ``theta`` unless ``initial_sensitivity`` says so.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [EQ-NUM-ODE-004], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
    [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6] (Runge-Kutta
    methods and dense output), [REF-GRIEWANK-WALTHER-2008, Chapter 3]
    (derivatives of the discrete map).

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .autodiff import Dual
from .ode import _hermite, _illinois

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
"""Default refusal threshold of the event rate relative to its scale."""

DEFAULT_GRAZING_TOLERANCE = 1e-6
"""Default refusal threshold of the interpolated minimum of ``g``, relative to
``g`` at the start."""


class NonTransversalEventError(ValueError):
    """The event is not a transversal crossing, so its time has no derivative.

    Raised by :func:`rk4_event_sensitivity` when the rate of the event
    function along the flow at the crossing is not clearly negative, or when
    the event function touches zero (or dips to it and returns) without a
    clean sign change. The implicit-function derivative ``dt*/dtheta`` divides
    by that rate, so nothing is returned instead of a misleading zero.

    References:
        [EQ-NUM-ODE-006].

    """


@dataclass(frozen=True, slots=True)
class FixedTimeSensitivity:
    """State and exact discrete state sensitivity of RK4 on the whole grid.

    Args:
        times: Grid times ``t_n = t_0 + n h``.
        states: States ``x_n`` (identical to those of
            :func:`~probstat.numerics.integrate_fixed_step`).
        sensitivities: ``S_n = dx_n/dtheta`` as ``n x p`` tuples of rows, the
            derivative of the discrete map, not an approximation of the
            continuous sensitivity.
        step: Step size ``h``.
        rhs_evaluations: Calls of the right-hand side.
        jacobian_evaluations: Calls of the user Jacobians (zero when the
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
    def final_state(self) -> tuple[float, ...]:
        """Return ``x_N``, the state at the end of the horizon.

        References:
            [EQ-NUM-ODE-004].

        """
        return self.states[-1]

    @property
    def final_sensitivity(self) -> tuple[tuple[float, ...], ...]:
        """Return ``S_N = dx_N/dtheta``, the fixed-time sensitivity at the end.

        References:
            [EQ-NUM-ODE-004].

        """
        return self.sensitivities[-1]


@dataclass(frozen=True, slots=True)
class EventSensitivity:
    """Event time, event state and their derivatives with respect to ``theta``.

    The derivatives are those of the continuous event equation under the
    discrete flow approximation (see the module docstring), not of the
    Hermite locator's output.

    Args:
        time: Event time ``t*`` located on the cubic Hermite interpolant.
        state: Interpolated state ``x(t*)``.
        state_sensitivity: Fixed-time sensitivity ``S`` interpolated to
            ``t*`` (``n x p``), before the event-time correction.
        time_sensitivity: ``dt*/dtheta`` (length ``p``).
        total_state_sensitivity: ``d x(t*)/dtheta = S + f dt*/dtheta``
            (``n x p``).
        event_rate: ``dg/dt = g_t + g_x . f`` along the flow at ``t*`` (the
            denominator of ``dt*/dtheta``; negative for a downward crossing).
        steps: Number of steps taken (the last one holds the crossing).
        step: Step size ``h``.
        rhs_evaluations: Calls of the right-hand side.
        jacobian_evaluations: Calls of the user Jacobians.
        event_evaluations: Calls of the event function (and of the user event
            gradient, which are made together).
        method: Always ``"rk4"``.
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
    derivative_of: str = (
        "continuous event equation under the discrete RK4 flow approximation "
        "(cubic Hermite interpolation of state and sensitivity), not of the "
        "Hermite locator"
    )


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a plain real number (not a bool, not a dual).

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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


def _positive(value: float, name: str) -> float:
    """Return a finite positive float or raise ``ValueError``.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``sum_i left_i right_i`` (plain left-to-right sum).

    References:
        [EQ-NUM-ODE-005]. The inner product of the event gradient with the
        flow is evaluated.

    """
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    return total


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

    def slope(self, t: float, y: Sequence[float]) -> list[float]:
        """Return ``f(t, x, theta)`` for real ``x`` (one call, no derivatives).

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        self.rhs_calls += 1
        return self._slope_of(self.rhs(t, list(y), self.theta))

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
            [EQ-NUM-ODE-004], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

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

    def event_value(self, t: float, y: Sequence[float]) -> float:
        """Return ``g(t, x, theta)`` for real ``x`` without derivatives.

        References:
            [EQ-NUM-ODE-005]. The event function is evaluated.

        """
        assert self.event is not None
        self.event_calls += 1
        return float(self.event(t, list(y), self.theta))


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
    step of :func:`probstat.numerics.integrate_fixed_step`, so the state is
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
    if a == 0.0:
        if b > 0.0:
            candidates.append(-c / (2.0 * b))
    else:
        disc = b * b - 3.0 * a * c
        if disc > 0.0:
            root = math.sqrt(disc)
            for theta in ((-b - root) / (3.0 * a), (-b + root) / (3.0 * a)):
                if 6.0 * a * theta + 2.0 * b > 0.0:
                    candidates.append(theta)
    values = [
        ((a * theta + b) * theta + c) * theta + g0
        for theta in candidates
        if 0.0 < theta < 1.0
    ]
    return min(values) if values else None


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
    of ``S``, and returns ``dt*/dtheta = -(g_x S + g_theta)/(g_t + g_x f)``
    and ``d x(t*)/dtheta = S + f dt*/dtheta`` ([EQ-NUM-ODE-005]). All
    derivatives are evaluated at the located ``t*`` and interpolated state.

    The result is the derivative of the continuous event equation under the
    discrete flow approximation; it is not the derivative of the Hermite
    locator. A non-transversal event is refused ([EQ-NUM-ODE-006]).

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
        transversality_tolerance: The crossing is refused when
            ``-dg/dt <= tol * R`` with ``R`` the larger of the cancellation
            scale ``|g_t| + sum_i |g_x,i f_i|`` and the closing rate
            ``g(t0)/(t* - t0)``. A refusal threshold, not an accuracy
            statement: the sensitivity is amplified by about ``1/tol`` at it.
        grazing_tolerance: A step on which the interpolated minimum of ``g``
            is at most ``tol * g(t0)`` (including negative) without a clean
            crossing is refused as a grazing event.
        max_steps: Largest number of steps before giving up.

    Returns:
        Event time and state, the sensitivities, and the work done.

    Raises:
        ValueError: If an input is invalid, ``g(t0)`` is not positive, or a
            state, sensitivity or event value is not finite.
        TypeError: If an entry is not a real number or a function returns
            something that is not a number or dual.
        NonTransversalEventError: If the crossing is not transversal or the
            event function grazes zero.
        RuntimeError: If no event occurs within ``max_steps`` steps.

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
                steps,
                (h, start, g_start, tol),
            )
        if rate < 0.0 <= rate_new:
            low = _interior_minimum(h, g, g_new, rate, rate_new)
            if low is not None and low <= graze * g_start:
                raise NonTransversalEventError(
                    "the event function touches zero without a clean crossing: the "
                    f"interpolated minimum {low!r} on [{t!r}, {t_new!r}] is at "
                    f"most {graze!r} times g(t0)={g_start!r}; its time has no "
                    "derivative"
                )
        t, y, s, first, g, rate = t_new, y_new, s_new, second, g_new, rate_new
    raise RuntimeError(f"no event within {max_steps} steps of size {h!r}")


def _locate(
    model: _Model,
    begin: tuple[float, list[float], Matrix, tuple[list[float], Matrix, Matrix]],
    end: tuple[float, list[float], Matrix, tuple[list[float], Matrix, Matrix]],
    values: tuple[float, float],
    steps: int,
    scales: tuple[float, float, float, float],
) -> EventSensitivity:
    """Locate the crossing in the last step and differentiate it.

    Args:
        model: Right-hand side and event with their counters.
        begin: ``(t_n, x_n, S_n, stage data)`` at the step start.
        end: The same at the step end.
        values: ``(g_n, g_(n+1))`` with ``g_n > 0 >= g_(n+1)``.
        steps: Number of steps taken.
        scales: ``(h, t_0, g(t_0), tolerance)``.

    Returns:
        The event time, state and sensitivities.

    Raises:
        NonTransversalEventError: If the rate along the flow at the located
            crossing is not clearly negative.

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-005], [EQ-NUM-ODE-006],
        [REF-DOWELL-JARRATT-1971].

    """
    t, y, s, first = begin
    _, y_new, s_new, second = end
    h, start, g_start, tol = scales
    f_old, a_old, b_old = first
    f_new, a_new, b_new = second
    d_old = _tangent(a_old, s, b_old)
    d_new = _tangent(a_new, s_new, b_new)

    def on_cubic(fraction: float) -> float:
        """Return ``g`` on the Hermite interpolant of the state at ``fraction``.

        References:
            [EQ-NUM-ODE-002].

        """
        state = _hermite(fraction, h, y, f_old, y_new, f_new)
        return model.event_value(t + fraction * h, state)

    fraction = _illinois(on_cubic, values[0], values[1])
    time = t + fraction * h
    state = _hermite(fraction, h, y, f_old, y_new, f_new)
    sens = _interpolate_matrix(fraction, h, (s, d_old), (s_new, d_new))
    flow = model.slope(time, state)
    _, g_t, g_x, g_theta = model.event_data(time, state)
    rate = g_t + _dot(g_x, flow)
    scale = abs(g_t) + sum(abs(a * b) for a, b in zip(g_x, flow, strict=True))
    closing = g_start / max(time - start, h)
    reference = max(scale, closing)
    if not (rate < 0.0 and -rate > tol * reference):
        raise NonTransversalEventError(
            f"the crossing at t*={time!r} is not transversal: dg/dt={rate!r} along "
            f"the flow is not below -{tol!r} times the scale {reference!r}; the "
            "event time has no derivative"
        )
    count = model.parameters
    dt = [
        -(sum(g_x[i] * sens[i][j] for i in range(model.size)) + g_theta[j]) / rate
        for j in range(count)
    ]
    total = [
        [sens[i][j] + flow[i] * dt[j] for j in range(count)] for i in range(model.size)
    ]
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
    )
