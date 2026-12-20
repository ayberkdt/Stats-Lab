"""Reverse (adjoint) sweep through the fixed-step RK4 flow, with checkpointing.

For ``x_(k+1) = Phi_k(x_k, theta)``, the map of one classical RK4 step of
``x' = f(t, x, theta)`` (the arithmetic of
:func:`uncertis.numerics.integrate_fixed_step`), and the objective
``Q = psi(x_N, theta) + sum_(k=0..N) l_k(x_k, theta)``, the function
:func:`rk4_adjoint_gradient` returns ``Q`` and its exact gradient
``dQ/dtheta`` from one forward sweep and one backward sweep, however many
parameters there are ([EQ-NUM-ODE-007]). The backward sweep differentiates
the actual four stages of every step: each stage contributes one
vector-Jacobian product of the right-hand side, so the result is the exact
derivative of the discrete objective, not of the continuous adjoint
equation. It agrees with the forward tangent of
:func:`~uncertis.numerics.rk4_state_sensitivity` to rounding and with a
central difference of the very same discrete objective, and it differs from
the gradient of the continuous problem by the global error of the method.

Sources of the vector-Jacobian products
    By default the right-hand side is recorded on the tape of
    :mod:`uncertis.numerics.autodiff.reverse` (it must then be written with
    arithmetic operators and :class:`~uncertis.numerics.admath` functions; a
    right-hand side that converts a variable to ``float`` is refused with
    :class:`~uncertis.numerics.AutodiffUnsupportedError`). Alternatively the
    caller passes ``vjp_y(t, x, theta, w)`` (``w' f_x``) and
    ``vjp_theta(t, x, theta, w)`` (``w' f_theta``). The cost functions
    ``l_k`` and ``psi`` are always differentiated on the tape.

Costs
    ``terminal_cost(x, theta)`` is ``psi``; ``running_cost(k, t, x, theta)``
    is ``l_k`` at every grid index ``k = 0..N`` (include ``k = N`` in the sum;
    ``psi`` is separate). ``observations`` maps grid indices to data vectors
    and adds the weighted least-squares term
    ``(1/2) sum_i w_i (h_i(t_k, x_k, theta) - y_i)^2`` at those indices, with
    ``h`` the ``observation_map`` (identity by default).

Checkpointing
    With ``checkpoint_interval = c`` only the states ``x_0, x_c, x_2c, ...``
    are kept in the forward sweep. In the backward sweep each segment of ``c``
    steps is recomputed from its checkpoint, deterministically, with the same
    arithmetic as the forward sweep (no random draws), so the gradient is
    bit-identical for every ``c``. The result reports the number of forward
    steps recomputed, the states stored and the evaluations of the
    right-hand side and of the vector-Jacobian products ([EQ-NUM-ODE-008]).
    ``c = 1`` keeps every state.

Status and limits (ADR-0353, experimental inside a stable package)
    * Only RK4 with a fixed step and a parameter vector constant in time.
    * No events, resets or adaptive steps in this function: the derivative of
      an event time is :func:`~uncertis.numerics.rk4_event_sensitivity`
      (forward mode), the reverse gradient of a cost at a terminal event is
      :func:`~uncertis.numerics.rk4_event_adjoint_gradient` (ADR-0369, which
      calls this sweep for the steps before the event), and an adaptive step
      schedule is not differentiated.
    * The checkpoints are uniform; no optimal schedule (binomial
      checkpointing) is implemented, and no claim about one is made.
    * The tape of the right-hand side is recorded afresh for every stage
      (four recordings per step), so the cost per step is a constant multiple
      of the right-hand side, independent of the number of parameters, but
      the multiple of a pure-Python tape is large (see the ADR).

Guide: docs/foundations/vv-uq-foundations.md

References:
    [EQ-NUM-ODE-001], [EQ-NUM-ODE-004], [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
    [EQ-AD-REVERSE-001], [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]
    (Runge-Kutta methods), [REF-GRIEWANK-WALTHER-2008, Chapter 3]
    (derivatives of a fixed program); both are cited as classical
    background and were not read for this module, whose recursion is derived in
    ADR-0353.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_float as _positive
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError
from uncertis.numerics.autodiff.reverse import (
    reverse_value_and_gradient,
    vector_jacobian_product,
)
from uncertis.numerics.ode.event_sensitivity import (
    ParametricRhs,
    _matrix,
    _Model,
    _vector,
)

StateCost = Callable[[Sequence[Any], Sequence[Any]], Any]
"""``psi(x, theta)`` returning a real number (a variable during the sweep)."""

RunningCost = Callable[[int, float, Sequence[Any], Sequence[Any]], Any]
"""``l(k, t, x, theta)`` returning a real number (a variable during the sweep)."""

ObservationMap = Callable[[float, Sequence[Any], Sequence[Any]], Sequence[Any]]
"""``h(t, x, theta)`` returning the predicted observation vector."""

StateVjp = Callable[
    [float, Sequence[float], Sequence[float], Sequence[float]], Sequence[float]
]
"""``(t, x, theta, w) -> w' f_x`` (length ``n``) or ``w' f_theta`` (``p``)."""


@dataclass(frozen=True, slots=True)
class AdjointGradient:
    """Objective, exact gradient and work of one adjoint sweep over RK4.

    Args:
        objective: ``Q = psi(x_N, theta) + sum_k l_k(x_k, theta)`` of the
            discrete flow.
        gradient: ``dQ/dtheta`` (length ``p``), the exact derivative of that
            discrete objective.
        initial_adjoint: ``lambda_0 = dQ/dx_0`` (length ``n``), the derivative
            with respect to the initial state at fixed ``theta`` in the
            flow.
        final_state: ``x_N`` (identical to that of
            :func:`~uncertis.numerics.integrate_fixed_step`).
        step: Step size ``h``.
        steps: Number of steps ``N``.
        checkpoint_interval: The interval ``c`` that was requested.
        forward_steps: Steps of the first forward sweep (``N``).
        recomputed_steps: Forward steps repeated inside the backward sweep
            (``N - ceil(N / c)``, zero for ``c = 1``).
        checkpoints_stored: States kept by the forward sweep
            (``ceil(N / c)``, at indices ``0, c, 2c, ...``).
        peak_states_stored: Largest number of states held at one time in the
            backward sweep: the checkpoints plus the states of the segment
            being processed that are not checkpoints.
        rhs_evaluations: Plain evaluations of the right-hand side
            (forward sweep, recomputation, and the stage points of the
            backward steps).
        vjp_evaluations: Evaluations of the vector-Jacobian product pair
            (``4 N``: one per stage; a tape recording and sweep of the
            right-hand side, or one call each of ``vjp_y`` and ``vjp_theta``).
        cost_evaluations: Plain evaluations of the cost functions.
        cost_gradient_evaluations: Recordings and sweeps of the cost
            functions on the tape.
        method: Always ``"rk4"``.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

    """

    objective: float
    gradient: tuple[float, ...]
    initial_adjoint: tuple[float, ...]
    final_state: tuple[float, ...]
    step: float
    steps: int
    checkpoint_interval: int
    forward_steps: int
    recomputed_steps: int
    checkpoints_stored: int
    peak_states_stored: int
    rhs_evaluations: int
    vjp_evaluations: int
    cost_evaluations: int
    cost_gradient_evaluations: int
    method: str = "rk4"


@_equation("EQ-NUM-ODE-007")
def _positive_int(value: object, name: str, minimum: int) -> int:
    """Return an integer of at least ``minimum`` or raise ``ValueError``.

    References:
        [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-007")
def _cost_gradient(
    function: Callable[[Sequence[Any]], Any], point: list[float]
) -> tuple[float, ...]:
    """Return the gradient of a cost on the reverse tape.

    Raises:
        AutodiffUnsupportedError: If the cost converts a tape variable to
            ``float`` (for example through ``math.exp``); the message names
            the remedy.

    References:
        [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

    """
    try:
        return reverse_value_and_gradient(function, point)[1]
    except AutodiffUnsupportedError as error:
        raise AutodiffUnsupportedError(
            "a cost function cannot be traced by reverse mode (write it with "
            f"arithmetic operators and admath): {error}"
        ) from error


@_equation("EQ-NUM-ODE-001")
def _stage_points(
    model: _Model, t: float, y: list[float], h: float, last: bool
) -> tuple[list[tuple[float, list[float]]], list[list[float]]]:
    """Return the four stage points of one RK4 step and the slopes found.

    The expressions are those of the RK4 step of
    :func:`uncertis.numerics.integrate_fixed_step`, in the same order, so the
    state built from the slopes is bitwise the state of that routine.

    Args:
        model: Right-hand side and its evaluation counter.
        t: Grid time of the step start.
        y: State ``x_k``.
        h: Step size.
        last: Whether to evaluate the fourth slope (needed for the new
            state, not for the stage points).

    Returns:
        The stage points ``(t_i, y_i)``, ``i = 1..4``, and the slopes
        ``f_i`` found (three, or four if ``last``).

    References:
        [EQ-NUM-ODE-001].

    """
    half = 0.5 * h
    f1 = model.slope(t, y)
    y2 = [a + half * k for a, k in zip(y, f1, strict=True)]
    f2 = model.slope(t + half, y2)
    y3 = [a + half * k for a, k in zip(y, f2, strict=True)]
    f3 = model.slope(t + half, y3)
    y4 = [a + h * k for a, k in zip(y, f3, strict=True)]
    points = [(t, y), (t + half, y2), (t + half, y3), (t + h, y4)]
    slopes = [f1, f2, f3]
    if last:
        slopes.append(model.slope(t + h, y4))
    return points, slopes


@_equation("EQ-NUM-ODE-001")
def _forward_step(model: _Model, t: float, y: list[float], h: float) -> list[float]:
    """Return ``x_(k+1)`` of one RK4 step (four right-hand-side evaluations).

    References:
        [EQ-NUM-ODE-001].

    """
    _, (f1, f2, f3, f4) = _stage_points(model, t, y, h, True)
    sixth = h / 6.0
    return [
        a + sixth * (p + 2.0 * q + 2.0 * r + s)
        for a, p, q, r, s in zip(y, f1, f2, f3, f4, strict=True)
    ]


class _Vjp:
    """Vector-Jacobian products ``w' f_x`` and ``w' f_theta`` of the right-hand side.

    Uses the tape of :mod:`uncertis.numerics.autodiff.reverse` unless the two
    user callables are given; counts one evaluation per pair.

    References:
        [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

    """

    @_equation("EQ-NUM-ODE-007")
    def __init__(
        self,
        rhs: ParametricRhs,
        theta: list[float],
        size: int,
        vjp_y: StateVjp | None,
        vjp_theta: StateVjp | None,
    ) -> None:
        """Store the sources and reset the counter.

        Raises:
            ValueError: If only one of ``vjp_y`` and ``vjp_theta`` is given.

        References:
            [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

        """
        if (vjp_y is None) != (vjp_theta is None):
            raise ValueError("supply both vjp_y and vjp_theta, or neither")
        self.rhs = rhs
        self.theta = theta
        self.size = size
        self.vjp_y = vjp_y
        self.vjp_theta = vjp_theta
        self.calls = 0

    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-NUM-ODE-007")
    def apply(
        self, t: float, y: Sequence[float], w: Sequence[float]
    ) -> tuple[list[float], list[float]]:
        """Return ``(w' f_x, w' f_theta)`` at ``(t, y)``.

        Args:
            t: Stage time.
            y: Stage state.
            w: Cotangent of the slope (length ``n``).

        Returns:
            The state part (length ``n``) and the parameter part (length
            ``p``).

        Raises:
            AutodiffUnsupportedError: If the right-hand side cannot be traced
                on the tape.
            ValueError: If a returned vector has the wrong length or is not
                finite.

        References:
            [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

        """
        n, p = self.size, len(self.theta)
        self.calls += 1
        if self.vjp_y is not None and self.vjp_theta is not None:
            gy = _vector(self.vjp_y(t, list(y), self.theta, list(w)), n, "vjp_y")
            gt = _vector(
                self.vjp_theta(t, list(y), self.theta, list(w)), p, "vjp_theta"
            )
            return gy, gt
        rhs = self.rhs

        def slope(v: Sequence[Any]) -> Sequence[Any]:
            """Return ``f(t, x, theta)`` on the concatenated inputs.

            References:
                [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

            """
            return rhs(t, tuple(v[:n]), tuple(v[n:]))

        try:
            both = vector_jacobian_product(slope, [*y, *self.theta], list(w))
        except AutodiffUnsupportedError as error:
            raise AutodiffUnsupportedError(
                "the right-hand side cannot be traced by reverse mode "
                "(write it with arithmetic operators and admath, or pass "
                f"vjp_y and vjp_theta): {error}"
            ) from error
        vector = _vector(both, n + p, "vector-Jacobian product")
        return vector[:n], vector[n:]


@_equation("EQ-NUM-ODE-007")
def _backward_step(
    vjp: _Vjp,
    model: _Model,
    t: float,
    y: list[float],
    w: list[float],
    h: float,
) -> tuple[list[float], list[float]]:
    """Return ``Phi_x' w`` and ``Phi_theta' w`` of one RK4 step at ``(t, x_k)``.

    The stage points are recomputed from ``x_k`` (three right-hand-side
    evaluations); the stages are then swept in reverse order, one
    vector-Jacobian product each.

    Args:
        vjp: Source of the vector-Jacobian products.
        model: Right-hand side and its counter.
        t: Grid time of the step start.
        y: State ``x_k``.
        w: Cotangent ``lambda_(k+1)`` of the new state.
        h: Step size.

    Returns:
        ``(Phi_x' w, Phi_theta' w)``.

    References:
        [EQ-NUM-ODE-007].

    """
    points, _ = _stage_points(model, t, y, h, False)
    half = 0.5 * h
    sixth = h / 6.0
    third = h / 3.0
    f4bar = [sixth * a for a in w]
    f3bar = [third * a for a in w]
    f2bar = [third * a for a in w]
    f1bar = [sixth * a for a in w]
    xbar = list(w)
    thbar = [0.0] * len(vjp.theta)
    # Stage 4: y4 = x + h f3
    gy, gt = vjp.apply(points[3][0], points[3][1], f4bar)
    thbar = [a + b for a, b in zip(thbar, gt, strict=True)]
    xbar = [a + b for a, b in zip(xbar, gy, strict=True)]
    f3bar = [a + h * b for a, b in zip(f3bar, gy, strict=True)]
    # Stage 3: y3 = x + h/2 f2
    gy, gt = vjp.apply(points[2][0], points[2][1], f3bar)
    thbar = [a + b for a, b in zip(thbar, gt, strict=True)]
    xbar = [a + b for a, b in zip(xbar, gy, strict=True)]
    f2bar = [a + half * b for a, b in zip(f2bar, gy, strict=True)]
    # Stage 2: y2 = x + h/2 f1
    gy, gt = vjp.apply(points[1][0], points[1][1], f2bar)
    thbar = [a + b for a, b in zip(thbar, gt, strict=True)]
    xbar = [a + b for a, b in zip(xbar, gy, strict=True)]
    f1bar = [a + half * b for a, b in zip(f1bar, gy, strict=True)]
    # Stage 1: f1 = f(t, x)
    gy, gt = vjp.apply(points[0][0], points[0][1], f1bar)
    thbar = [a + b for a, b in zip(thbar, gt, strict=True)]
    xbar = [a + b for a, b in zip(xbar, gy, strict=True)]
    return xbar, thbar


@_equation("EQ-NUM-ODE-007")
def _real_value(value: object, name: str) -> float:
    """Return a finite real number or raise.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite.

    References:
        [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

    """
    return _vector([value], 1, name)[0]  # type: ignore[list-item]


@_equation("EQ-NUM-ODE-007")
def _node_cost(
    index: int,
    t: float,
    x: Sequence[Any],
    theta: Sequence[Any],
    running_cost: RunningCost | None,
    data: Sequence[float] | None,
    observe: ObservationMap | None,
    weights: Sequence[float] | None,
) -> Any:
    """Return ``l_k(x_k, theta)``: the running cost plus the observation misfit.

    Args:
        index: Grid index ``k``.
        t: Grid time.
        x: State (floats or tape variables).
        theta: Parameters (floats or tape variables).
        running_cost: Optional ``l(k, t, x, theta)``.
        data: Observation vector at this index, or ``None``.
        observe: Observation map (identity if ``None``).
        weights: Weights ``w_i`` (ones if ``None``).

    Returns:
        The scalar cost at this grid point.

    Raises:
        ValueError: If the predicted observation does not have the length of
            the data.

    References:
        [EQ-NUM-ODE-007].

    """
    total: Any = 0.0
    if running_cost is not None:
        total = running_cost(index, t, x, theta)
    if data is not None:
        predicted = list(x) if observe is None else list(observe(t, x, theta))
        if len(predicted) != len(data):
            raise ValueError(
                f"observation at index {index} has length {len(data)}, the "
                f"observation map returned {len(predicted)}"
            )
        for position, (p, d) in enumerate(zip(predicted, data, strict=True)):
            w = 1.0 if weights is None else weights[position]
            residual = p - d
            total = total + 0.5 * w * residual * residual
    return total


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-004")
@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-008")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="locator_checked",
    relation="background",
    note=(
        "Gives reverse accumulation through the discrete RK4 operations. The "
        "Runge-Kutta recurrence and objective discretization are separate."
    ),
)
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
@_scientific_method(
    "uncertis.rk4_adjoint_gradient",
    operation="numerics.ode.discrete_objective_gradient",
)
def rk4_adjoint_gradient(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    *,
    step: float,
    steps: int,
    t0: float = 0.0,
    terminal_cost: StateCost | None = None,
    running_cost: RunningCost | None = None,
    observations: Mapping[int, Sequence[float]] | None = None,
    observation_map: ObservationMap | None = None,
    observation_weights: Sequence[float] | None = None,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    vjp_y: StateVjp | None = None,
    vjp_theta: StateVjp | None = None,
    checkpoint_interval: int = 1,
) -> AdjointGradient:
    """Return ``Q`` and ``dQ/dtheta`` of the discrete RK4 flow by an adjoint sweep.

    The forward sweep integrates ``N = steps`` RK4 steps, storing every
    ``checkpoint_interval``-th state and accumulating the objective
    ``Q = psi(x_N, theta) + sum_(k=0..N) l_k(x_k, theta)``. The backward sweep
    runs ``lambda_N = psi_x + l_(N,x)`` and
    ``lambda_k = Phi_(k,x)' lambda_(k+1) + l_(k,x)`` and accumulates
    ``psi_theta + sum_k (l_(k,theta) + Phi_(k,theta)' lambda_(k+1)) +
    S_0' lambda_0`` with ``S_0 = dx_0/dtheta`` ([EQ-NUM-ODE-007]). The
    products with ``Phi_x'`` and ``Phi_theta'`` are the reverse sweep through
    the four stages of the step, so the result is the derivative of the
    discrete objective of the actual RK4 map. The objective and the gradient
    are bitwise independent of ``checkpoint_interval``.

    Args:
        rhs: ``f(t, x, theta)`` returning a sequence of length ``n``; written
            with arithmetic operators and ``admath`` functions unless both
            ``vjp_y`` and ``vjp_theta`` are supplied.
        theta: Parameter vector (``p`` entries, constant in time).
        y0: Initial state ``x(t0)`` (``n`` entries).
        step: Fixed step ``h > 0``.
        steps: Number of steps ``N >= 1``.
        t0: Initial time; grid times are ``t_k = t0 + k h``.
        terminal_cost: ``psi(x, theta)``, differentiated on the tape.
        running_cost: ``l(k, t, x, theta)`` for ``k = 0..N``, differentiated
            on the tape.
        observations: Mapping from grid indices ``0..N`` to data vectors; adds
            ``(1/2) sum_i w_i (h_i - y_i)^2`` at each of them. The indices
            are mapping keys, so an index cannot be repeated; join two data
            sets at one index into one vector and use ``observation_map``.
        observation_map: ``h(t, x, theta)`` (default: the state itself).
        observation_weights: Positive weights ``w_i`` (default ones; length
            equal to the length of every data vector).
        initial_sensitivity: ``dx(t0)/dtheta`` as an ``n x p`` matrix (default
            zeros), for an initial state that depends on ``theta``.
        vjp_y: Optional ``(t, x, theta, w) -> w' f_x`` (length ``n``).
        vjp_theta: Optional ``(t, x, theta, w) -> w' f_theta`` (length
            ``p``); supply both or neither.
        checkpoint_interval: ``c >= 1``; every ``c``-th state is stored and the
            segments between them are recomputed in the backward sweep
            (``c = 1`` stores every state; ``c >= N`` stores only ``x_0``).

    Returns:
        The objective, the gradient, ``lambda_0``, the final state and the
        counts of work and storage.

    Raises:
        ValueError: If an input is empty, not finite or of the wrong shape;
            ``step`` is not finite and positive; ``steps`` or
            ``checkpoint_interval`` is not an integer ``>= 1``; no cost term
            is given; observation weights are given without observations; an
            observation index is outside ``0..N`` or its data or weights have a
            wrong length or sign; or a state, cost or
            derivative becomes non-finite.
        TypeError: If an entry is not a real number.
        AutodiffUnsupportedError: If the right-hand side or a cost function
            calls a ``math`` function on a tape variable.

    Equation:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-004], [EQ-NUM-ODE-007],
        [EQ-NUM-ODE-008], [EQ-AD-REVERSE-001],
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    h = _positive(step, "step")
    count = _positive_int(steps, "steps", 1)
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
    data: dict[int, list[float]] = {}
    for key, vector in (observations or {}).items():
        if isinstance(key, bool) or not isinstance(key, int) or not 0 <= key <= count:
            raise ValueError(f"observation index must be an integer in 0..{count}")
        data[key] = _vector(vector, None, f"observations[{key}]")
    weights: list[float] | None = None
    if observation_weights is not None:
        if not data:
            raise ValueError("observation_weights given without observations")
        weights = _vector(observation_weights, None, "observation_weights")
        if any(w <= 0.0 for w in weights):
            raise ValueError("observation_weights must be positive")
        if any(len(vector) != len(weights) for vector in data.values()):
            raise ValueError("observation_weights must match the length of the data")
    if terminal_cost is None and running_cost is None and not data:
        raise ValueError(
            "give at least one of terminal_cost, running_cost and observations"
        )
    model = _Model(rhs, parameters, n, None, None, None, None)
    vjp = _Vjp(rhs, parameters, n, vjp_y, vjp_theta)
    counters = {"cost": 0, "cost_gradient": 0}

    def node(index: int, t: float, x: Sequence[Any], th: Sequence[Any]) -> Any:
        """Return ``l_k`` at a grid point (running cost plus misfit).

        References:
            [EQ-NUM-ODE-007].

        """
        return _node_cost(
            index, t, x, th, running_cost, data.get(index), observation_map, weights
        )

    has_node = running_cost is not None or bool(data)

    def node_value(index: int, x: list[float]) -> float:
        """Return ``l_k`` for real arguments (zero when there is no term).

        References:
            [EQ-NUM-ODE-007].

        """
        if not has_node or (running_cost is None and index not in data):
            return 0.0
        counters["cost"] += 1
        return _real_value(node(index, start + index * h, x, parameters), "l_k")

    def node_gradient(
        index: int, t: float, x: list[float]
    ) -> tuple[list[float], list[float]]:
        """Return ``(l_(k,x), l_(k,theta))`` from the tape.

        References:
            [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

        """
        if not has_node or (running_cost is None and index not in data):
            return [0.0] * n, [0.0] * p
        counters["cost_gradient"] += 1
        grad = _cost_gradient(
            lambda v: node(index, t, tuple(v[:n]), tuple(v[n:])), [*x, *parameters]
        )
        vector = _vector(grad, n + p, "gradient of the running cost")
        return vector[:n], vector[n:]

    # Forward sweep: states are stored at multiples of the interval only.
    checkpoints: dict[int, list[float]] = {}
    pieces = [node_value(0, state)]
    y = state
    for index in range(count):
        if index % interval == 0:
            checkpoints[index] = list(y)
        y = _forward_step(model, start + index * h, y, h)
        if not all(math.isfinite(v) for v in y):
            raise ValueError(f"state is not finite after step {index + 1}")
        pieces.append(node_value(index + 1, y))
    final = list(y)
    if terminal_cost is not None:
        counters["cost"] += 1
        pieces.append(_real_value(terminal_cost(final, parameters), "psi"))
    objective = math.fsum(pieces)

    # Terminal adjoint.
    lam = [0.0] * n
    grad_theta = [0.0] * p
    if terminal_cost is not None:
        counters["cost_gradient"] += 1
        raw = _cost_gradient(
            lambda v: terminal_cost(tuple(v[:n]), tuple(v[n:])), [*final, *parameters]
        )
        g = _vector(raw, n + p, "gradient of the terminal cost")
        lam, grad_theta = g[:n], g[n:]
    lx, lt = node_gradient(count, start + count * h, final)
    lam = [a + b for a, b in zip(lam, lx, strict=True)]
    grad_theta = [a + b for a, b in zip(grad_theta, lt, strict=True)]

    # Backward sweep, one segment at a time.
    recomputed = 0
    segments = sorted(checkpoints, reverse=True)
    peak_buffer = 0
    for first in segments:
        end = min(first + interval, count)
        buffer = [checkpoints[first]]
        for index in range(first, end - 1):
            buffer.append(_forward_step(model, start + index * h, buffer[-1], h))
            recomputed += 1
        peak_buffer = max(peak_buffer, len(buffer) - 1)
        for index in range(end - 1, first - 1, -1):
            x_k = buffer[index - first]
            t_k = start + index * h
            xbar, thbar = _backward_step(vjp, model, t_k, x_k, lam, h)
            lx, lt = node_gradient(index, t_k, x_k)
            lam = [a + b for a, b in zip(xbar, lx, strict=True)]
            grad_theta = [
                a + b + c for a, b, c in zip(grad_theta, thbar, lt, strict=True)
            ]
    if s0 is not None:
        grad_theta = [
            a + sum(s0[i][j] * lam[i] for i in range(n))
            for j, a in enumerate(grad_theta)
        ]
    if not all(math.isfinite(v) for v in (*grad_theta, *lam)):
        raise ValueError("the gradient or the initial adjoint is not finite")
    return AdjointGradient(
        objective=objective,
        gradient=tuple(grad_theta),
        initial_adjoint=tuple(lam),
        final_state=tuple(final),
        step=h,
        steps=count,
        checkpoint_interval=interval,
        forward_steps=count,
        recomputed_steps=recomputed,
        checkpoints_stored=len(checkpoints),
        peak_states_stored=len(checkpoints) + peak_buffer,
        rhs_evaluations=model.rhs_calls,
        vjp_evaluations=vjp.calls,
        cost_evaluations=counters["cost"],
        cost_gradient_evaluations=counters["cost_gradient"],
    )
