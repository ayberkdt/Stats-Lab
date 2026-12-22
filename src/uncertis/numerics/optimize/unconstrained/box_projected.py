"""Projected-gradient method for box constraints, with an active/free partition.

This is a projected-gradient method with a quasi-Newton step on the free
coordinates. It is NOT L-BFGS-B: there is no generalized Cauchy point of a
piecewise quadratic model and no subspace minimization with a compact
representation of the Hessian approximation. Each iteration does

1. a projected Cauchy step: a feasible Armijo backtracking along the
   projected path ``t -> P(x - t g)``;
2. a free-subspace step at the Cauchy point: coordinates that sit on a bound
   with the descent direction pointing out of the box are the active set, the others
   are free, and a limited-memory BFGS direction restricted to the free
   coordinates (two-loop recursion on the restricted pairs) is followed along
   the projected path with a feasible Armijo backtracking.

Both steps are feasible (every trial point is projected, so the objective is
never evaluated outside the box) and neither can increase the objective.
Memory is ``O(n m)``.

Optimality is reported by the projected-gradient residual
``G_t(x) = (x - P(x - t g)) / t`` and by the sign conditions of the
Karush-Kuhn-Tucker (KKT) system of the box problem
(:func:`box_kkt_report`). A raw gradient norm is not an optimality measure
on a bound.

Experimental: the API may change before it is declared
stable.

Guide: docs/foundations/mathematical-infrastructure.md

References:
    [REF-NOCEDAL-WRIGHT-2006, Sections 16.7, 7.2, and 3.1],
    [REF-BERTSEKAS-1982], [REF-BECK-TEBOULLE-2009].

"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Vector, as_vector, dot, norm
from uncertis.numerics.optimize._common import ScalarFunction
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
)
from uncertis.numerics.optimize.results import OptimizationResult
from uncertis.numerics.optimize.unconstrained.lbfgs import (
    _CURVATURE_THRESHOLD,
    _scaling,
    _two_loop,
)

_ARMIJO = 1e-4
_MAX_BACKTRACKS = 50

_STATUS_BY_STOP = {
    "projected_gradient": "converged",
    "max_iterations": "max_iterations",
    "budget": "budget_exhausted",
    "backtracking": "stagnation",
}


@dataclass(frozen=True, slots=True)
class BoxKKTReport:
    """KKT evidence of a box-constrained minimization at one point.

    Convention: the Lagrangian is ``f(x) - lambda'(x - l) - mu'(u - x)`` with
    ``lambda, mu >= 0``, so stationarity reads ``g = lambda - mu``. At a
    lower bound the multiplier is ``lambda_i = g_i`` (must be ``>= 0``: the
    gradient points into the box), at an upper bound ``mu_i = -g_i`` (must be
    ``>= 0``).

    Args:
        lower_multipliers: ``lambda_i`` (zero off the lower bound; on a
            fixed coordinate ``l_i = u_i`` the positive part of ``g_i``).
        upper_multipliers: ``mu_i`` (zero off the upper bound; on a fixed
            coordinate the positive part of ``-g_i``).
        at_lower: Indices at their lower bound (within ``bound_tolerance``).
        at_upper: Indices at their upper bound.
        free: Indices at neither bound.
        stationarity_violation: ``max |g_i|`` over free indices (0 if none).
        sign_violation: Largest negative part of a multiplier on a
            non-fixed active coordinate (0 if all signs are correct).
        bound_violation: Largest distance of ``x`` outside the box.
        projected_gradient_norm: ``||G_1(x)||_2``.
        tolerance: Tolerance used for ``satisfied``.
        satisfied: ``True`` when stationarity, sign and bound violations are
            all at most ``tolerance``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 12.3], [EQ-OPT-BOX-002].

    """

    lower_multipliers: Vector
    upper_multipliers: Vector
    at_lower: tuple[int, ...]
    at_upper: tuple[int, ...]
    free: tuple[int, ...]
    stationarity_violation: float
    sign_violation: float
    bound_violation: float
    projected_gradient_norm: float
    tolerance: float
    satisfied: bool


@dataclass(frozen=True, slots=True)
class BoxResult(OptimizationResult):
    """Outcome of :func:`minimize_box_projected`.

    Extends :class:`OptimizationResult`; ``gradient_norm`` is the norm of the
    projected-gradient residual ``G_1(x)``, not of the raw gradient.

    Args:
        gradient: Raw gradient at ``x``.
        stop_reason: ``"projected_gradient"``, ``"max_iterations"``,
            ``"budget"`` or ``"backtracking"``. Only the first sets
            ``converged``.
        status: ``"converged"``, ``"max_iterations"``, ``"budget_exhausted"``
            or ``"stagnation"``.
        function_evaluations: Objective evaluations.
        gradient_evaluations: Gradient evaluations.
        cauchy_backtracks: Step halvings of the projected Cauchy search.
        subspace_steps: Accepted free-subspace steps.
        history_size: Stored curvature pairs at the end.
        kkt: :class:`BoxKKTReport` at ``x`` with the gradient tolerance, and
            bounds within that tolerance counted as active.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.7].

    """

    gradient: Vector
    stop_reason: str
    status: str
    function_evaluations: int
    gradient_evaluations: int
    cauchy_backtracks: int
    subspace_steps: int
    history_size: int
    kkt: BoxKKTReport


class _BudgetExhausted(Exception):
    """Raised inside the counted objective when the budget is used up.

    References:
        No mathematical equation is evaluated.

    """


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.7", relation="background")
def _bound_vector(
    bound: float | Sequence[float] | None, size: int, name: str, default: float
) -> Vector:
    """Expand a scalar, per-coordinate or missing bound to a vector.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.7]. No equation is evaluated.

    """
    if bound is None:
        return (default,) * size
    if isinstance(bound, bool):
        raise TypeError(f"{name} must be real, not bool")
    if isinstance(bound, (int, float)):
        value = float(bound)
        if math.isnan(value):
            raise ValueError(f"{name} must not be NaN")
        return (value,) * size
    values = tuple(bound)
    if len(values) != size:
        raise ValueError(f"{name} must have length {size}")
    out = []
    for item in values:
        if item is None:
            out.append(default)
            continue
        number = float(item)
        if math.isnan(number):
            raise ValueError(f"{name} must not be NaN")
        out.append(number)
    return tuple(out)


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.7", relation="background")
def _box(
    lower: float | Sequence[float] | None,
    upper: float | Sequence[float] | None,
    size: int,
) -> tuple[Vector, Vector]:
    """Validate and expand the two bound arguments.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.7]. No equation is evaluated.

    """
    lo = _bound_vector(lower, size, "lower", -math.inf)
    hi = _bound_vector(upper, size, "upper", math.inf)
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("lower must not exceed upper")
    return lo, hi


@_equation("EQ-OPT-PROX-002")
def _project(x: Sequence[float], lo: Vector, hi: Vector) -> Vector:
    """Return the Euclidean projection ``min(max(x, lo), hi)``.

    Equation:
        [EQ-OPT-PROX-002].

    References:
        [EQ-OPT-PROX-002].

    """
    return tuple(min(max(xi, a), b) for xi, a, b in zip(x, lo, hi, strict=True))


@_equation("EQ-OPT-BOX-002")
@_source("REF-BECK-TEBOULLE-2009", where=None, relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.7", relation="background")
def _residual(point: Vector, g: Vector, lo: Vector, hi: Vector, step: float) -> Vector:
    """Return ``G_t`` componentwise without cancellation.

    With ``z = x_i - t g_i``: ``(x_i - l_i) / t`` if ``z <= l_i``,
    ``(x_i - u_i) / t`` if ``z >= u_i``, else ``g_i``. Rounding only selects
    the branch; every branch value is accurate, whereas the literal
    ``(x - P(x - t g)) / t`` returns 0 when ``t |g_i|`` is below half an ulp
    of ``x_i``.

    Equation:
        [EQ-OPT-BOX-002].

    References:
        [REF-BECK-TEBOULLE-2009], [REF-NOCEDAL-WRIGHT-2006, Section 16.7].

    """
    out = []
    for xi, gi, a, b in zip(point, g, lo, hi, strict=True):
        z = xi - step * gi
        if z <= a:
            out.append((xi - a) / step)
        elif z >= b:
            out.append((xi - b) / step)
        else:
            out.append(gi)
    return tuple(out)


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.7", relation="background")
def _free_mask(point: Vector, g: Vector, lo: Vector, hi: Vector) -> list[bool]:
    """Return the free coordinates (descent direction not pointing out).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.7]. No equation is evaluated.

    """
    return [
        a < b and not (xi <= a and gi > 0.0) and not (xi >= b and gi < 0.0)
        for xi, gi, a, b in zip(point, g, lo, hi, strict=True)
    ]


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 7.2", relation="background")
def _restricted_records(
    pairs: Sequence[tuple[Vector, Vector]], free_index: Sequence[int]
) -> list[tuple[Vector, Vector, float]]:
    """Restrict stored pairs to the free coordinates, keeping positive curvature.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 7.2]. No equation is evaluated.

    """
    records: list[tuple[Vector, Vector, float]] = []
    for s_full, y_full in pairs:
        s_f = tuple(s_full[i] for i in free_index)
        y_f = tuple(y_full[i] for i in free_index)
        sy = dot(s_f, y_f)
        if sy > _CURVATURE_THRESHOLD * norm(s_f) * norm(y_f) and sy > 0.0:
            records.append((s_f, y_f, 1.0 / sy))
    return records


@_equation("EQ-OPT-BOX-002")
@_equation("EQ-OPT-PROX-007")
@_source("REF-BECK-TEBOULLE-2009", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 16.7, Eqs. (16.69)-(16.70)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives box projection and the projected negative-gradient path. The "
        "function presents its displacement divided by the chosen step."
    ),
)
@_scientific_method(
    "uncertis.projected_gradient_residual",
    operation="stats.optimization.box_optimality_residual",
)
def projected_gradient_residual(
    x: Sequence[float],
    gradient: Sequence[float],
    lower: float | Sequence[float] | None,
    upper: float | Sequence[float] | None,
    *,
    step: float = 1.0,
) -> Vector:
    """Return the projected-gradient residual ``G_t(x)`` for a box.

    ``G_t(x) = (x - P(x - t g)) / t``. In exact arithmetic it is zero
    exactly at the KKT points of ``min f(x)`` over the box, for every
    ``t > 0``; on a fixed coordinate (``l_i = u_i``) it is zero identically.
    It is computed componentwise without the subtraction (see ``_residual``),
    so a small gradient on a large coordinate is not rounded away.

    Args:
        x: Point (it need not be feasible, but then the residual is not an
            optimality measure).
        gradient: Gradient ``g`` at ``x``.
        lower: Lower bound (scalar, per entry or ``None`` for ``-inf``).
        upper: Upper bound (scalar, per entry or ``None`` for ``+inf``).
        step: Positive step ``t``.

    Returns:
        The vector ``G_t(x)``.

    Raises:
        ValueError: If lengths differ, ``step <= 0`` or ``lower > upper``.

    Equation:
        [EQ-OPT-BOX-002].

    References:
        [REF-BECK-TEBOULLE-2009] (the gradient mapping, as in
        [EQ-OPT-PROX-007]), [REF-NOCEDAL-WRIGHT-2006, Section 16.7].

    """
    point = as_vector(x, name="x")
    g = as_vector(gradient, name="gradient")
    if len(g) != len(point):
        raise ValueError("gradient length must equal the dimension")
    t = require_finite_real(step, name="step")
    if t <= 0.0:
        raise ValueError("step must be positive")
    lo, hi = _box(lower, upper, len(point))
    return _residual(point, g, lo, hi, t)


@_equation("EQ-OPT-BOX-002")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 12.3, Theorem 12.1, Eqs. (12.34a)-(12.34e)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the stationarity and complementarity conditions specialized to "
        "coordinates at box bounds."
    ),
)
@_scientific_method("uncertis.box_kkt_report", operation="numerics.optimize.kkt_check")
def box_kkt_report(
    x: Sequence[float],
    gradient: Sequence[float],
    lower: float | Sequence[float] | None,
    upper: float | Sequence[float] | None,
    *,
    tolerance: float = 1e-8,
    bound_tolerance: float = 0.0,
) -> BoxKKTReport:
    """Check the KKT conditions of ``min f`` over a box at ``x``.

    A coordinate is at its lower (upper) bound when ``x_i - l_i <=
    bound_tolerance`` (``u_i - x_i <= bound_tolerance``). Free coordinates
    need ``|g_i| <= tolerance``; at a lower bound ``g_i >= -tolerance``; at
    an upper bound ``g_i <= tolerance``; a fixed coordinate (``l_i = u_i``)
    has no condition. The point must also be inside the box up to
    ``tolerance``.

    Args:
        x: Point.
        gradient: Gradient at ``x``.
        lower: Lower bound (scalar, per entry or ``None``).
        upper: Upper bound (scalar, per entry or ``None``).
        tolerance: Non-negative tolerance for the three violations.
        bound_tolerance: Non-negative distance that counts as "at the bound".

    Returns:
        :class:`BoxKKTReport`.

    Raises:
        ValueError: If lengths differ, a tolerance is negative or
            ``lower > upper``.

    Equation:
        [EQ-OPT-BOX-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 12.3] (KKT conditions, derived
        here for the box in [EQ-OPT-BOX-002]).

    """
    point = as_vector(x, name="x")
    g = as_vector(gradient, name="gradient")
    if len(g) != len(point):
        raise ValueError("gradient length must equal the dimension")
    tol = require_finite_real(tolerance, name="tolerance")
    btol = require_finite_real(bound_tolerance, name="bound_tolerance")
    if tol < 0.0 or btol < 0.0:
        raise ValueError("tolerances must be non-negative")
    lo, hi = _box(lower, upper, len(point))
    lam: list[float] = []
    mu: list[float] = []
    at_lower: list[int] = []
    at_upper: list[int] = []
    free: list[int] = []
    stationarity = 0.0
    sign = 0.0
    outside = 0.0
    for i, (xi, gi, a, b) in enumerate(zip(point, g, lo, hi, strict=True)):
        outside = max(outside, a - xi, xi - b)
        low = xi - a <= btol
        up = b - xi <= btol
        lam_i = 0.0
        mu_i = 0.0
        if a == b:
            lam_i, mu_i = max(gi, 0.0), max(-gi, 0.0)
            at_lower.append(i)
            at_upper.append(i)
        elif low and not up:
            lam_i = gi
            sign = max(sign, -gi)
            at_lower.append(i)
        elif up and not low:
            mu_i = -gi
            sign = max(sign, gi)
            at_upper.append(i)
        elif low and up:
            # Both bounds within the tolerance of a very narrow box: either
            # sign is admissible only when it points into the box.
            lam_i, mu_i = max(gi, 0.0), max(-gi, 0.0)
            at_lower.append(i)
            at_upper.append(i)
        else:
            stationarity = max(stationarity, abs(gi))
            free.append(i)
        lam.append(lam_i)
        mu.append(mu_i)
    pg = norm(projected_gradient_residual(point, g, lower, upper))
    return BoxKKTReport(
        lower_multipliers=tuple(lam),
        upper_multipliers=tuple(mu),
        at_lower=tuple(at_lower),
        at_upper=tuple(at_upper),
        free=tuple(free),
        stationarity_violation=stationarity,
        sign_violation=sign,
        bound_violation=outside,
        projected_gradient_norm=pg,
        tolerance=tol,
        satisfied=max(stationarity, sign, outside) <= tol,
    )


@_equation("EQ-OPT-ARMIJO-001")
@_equation("EQ-OPT-BOX-002")
@_equation("EQ-OPT-LBFGS-001")
@_source("REF-BERTSEKAS-1982", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 16.7, Eq. (16.69), Algorithm 16.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives componentwise box projection and projected descent for a "
        "quadratic objective. The implementation applies the idea to a smooth "
        "objective."
    ),
)
@_scientific_method(
    "uncertis.minimize_box_projected",
    operation="stats.optimization.box_constrained_minimization",
)
def minimize_box_projected(
    function: ScalarFunction,
    gradient: Callable[[Vector], Sequence[float]],
    x0: Sequence[float],
    lower: float | Sequence[float] | None,
    upper: float | Sequence[float] | None,
    *,
    memory: int = 5,
    gradient_tolerance: float = 1e-8,
    max_iterations: int = 500,
    max_function_evaluations: int | None = None,
) -> BoxResult:
    """Minimize a smooth function over a box by a projected-gradient method.

    Not L-BFGS-B (see the module docstring). Every objective evaluation is
    at a feasible point. ``memory = 0`` gives a projected gradient method
    with a steepest-descent step on the free coordinates.

    Stopping rules (only the first sets ``converged``): the
    projected-gradient residual ``||G_1(x)||_2 <= gradient_tolerance``
    (``"projected_gradient"``); ``max_iterations``; the objective-evaluation
    budget (``"budget"``, the last accepted iterate is returned); or a
    Cauchy backtracking that finds no decrease in 50 halvings
    (``"backtracking"``, status ``"stagnation"``).

    Args:
        function: Smooth objective, evaluated only inside the box.
        gradient: Gradient of ``function``.
        x0: Starting point; it must be inside the box (it is not silently
            projected).
        lower: Lower bound (scalar, per entry or ``None`` for ``-inf``).
        upper: Upper bound (scalar, per entry or ``None`` for ``+inf``).
        memory: Stored curvature pairs for the free-subspace step, at least 0.
        gradient_tolerance: Tolerance on ``||G_1(x)||_2``.
        max_iterations: Maximum iterations.
        max_function_evaluations: Optional budget on objective evaluations.

    Returns:
        :class:`BoxResult` with the KKT report at the returned point.

    Raises:
        TypeError: If an integer argument is not an integer.
        ValueError: If ``x0`` is empty or outside the box, the bounds are
            inconsistent, a gradient has the wrong length, or the objective
            or gradient is not finite at ``x0``.

    Equation:
        [EQ-OPT-BOX-002], [EQ-OPT-ARMIJO-001], [EQ-OPT-LBFGS-001].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Sections 16.7 and 7.2],
        [REF-BERTSEKAS-1982].

    """
    start = as_vector(x0, name="x0")
    if not start:
        raise ValueError("x0 must be non-empty")
    for label, count in (("memory", memory), ("max_iterations", max_iterations)):
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"{label} must be an integer")
    if memory < 0 or max_iterations < 0:
        raise ValueError("memory and max_iterations must be non-negative")
    if max_function_evaluations is not None and (
        isinstance(max_function_evaluations, bool)
        or not isinstance(max_function_evaluations, int)
        or max_function_evaluations < 1
    ):
        raise ValueError("max_function_evaluations must be a positive integer")
    tolerance = require_finite_real(gradient_tolerance, name="gradient_tolerance")
    if tolerance < 0.0:
        raise ValueError("gradient_tolerance must be non-negative")
    size = len(start)
    lo, hi = _box(lower, upper, size)
    if any(xi < a or xi > b for xi, a, b in zip(start, lo, hi, strict=True)):
        raise ValueError("x0 must lie inside the bounds")
    counts = [0, 0]
    unit = UNIT_ONE

    def value_of(point: Vector) -> float:
        """Evaluate and count the objective, enforcing the budget.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. No equation is evaluated.

        """
        if (
            max_function_evaluations is not None
            and counts[0] >= max_function_evaluations
        ):
            raise _BudgetExhausted
        counts[0] += 1
        result = function(point)
        if isinstance(result, bool):
            raise TypeError("objective must return a real number")
        number = float(result)
        return unit.scaled(number) if math.isfinite(number) else math.inf

    def gradient_of(point: Vector) -> Vector:
        """Evaluate, validate and count the gradient.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

        """
        counts[1] += 1
        values = as_vector(gradient(point), name="gradient")
        if len(values) != size:
            raise ValueError("gradient length must equal the dimension")
        return unit.scaled_vector(values)

    x = start
    value = value_of(x)
    if not math.isfinite(value):
        raise ValueError("objective is not finite at the starting point")
    g = gradient_of(x)
    unit = ObjectiveUnit.at_start(value, g, x)
    value, g = unit.scaled(value), unit.scaled_vector(g)
    pairs: deque[tuple[Vector, Vector]] = deque(maxlen=max(memory, 1))
    iterations = 0
    backtracks = 0
    subspace = 0
    stop_reason = "max_iterations"
    message = "iteration limit reached"
    trial_step = 1.0 / max(norm(g), 1.0)

    def cauchy_search(t0: float) -> tuple[Vector, float, float] | None:
        """Armijo backtracking along the projected path from the step ``t0``.

        Returns the accepted point, its value and the accepted step, or
        ``None`` after 50 halvings.

        Equation:
            [EQ-OPT-ARMIJO-001].

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 16.7].

        """
        nonlocal backtracks
        t = t0
        for _ in range(_MAX_BACKTRACKS):
            point = _project(
                tuple(a - t * b for a, b in zip(x, g, strict=True)), lo, hi
            )
            moved = tuple(a - b for a, b in zip(point, x, strict=True))
            decrease = dot(g, moved)
            if decrease < 0.0:
                trial_value = value_of(point)
                if trial_value <= value + _ARMIJO * decrease:
                    return point, trial_value, t
            t *= 0.5
            backtracks += 1
        return None

    try:
        while True:
            if norm(_residual(x, g, lo, hi, 1.0)) <= tolerance:
                stop_reason = "projected_gradient"
                message = "projected-gradient tolerance met"
                break
            if iterations >= max_iterations:
                break
            # Stage 1: projected Cauchy step (feasible Armijo backtracking).
            cauchy = cauchy_search(trial_step)
            if cauchy is None:
                # The carried step may be at fault: retry once from the
                # default step with the history cleared.
                pairs.clear()
                cauchy = cauchy_search(1.0 / max(norm(g), 1.0))
            if cauchy is None:
                residual = norm(_residual(x, g, lo, hi, 1.0))
                if residual <= unit.stall_tolerance(tolerance):
                    stop_reason = "projected_gradient"
                    message = STALL_NOTE
                else:
                    stop_reason = "backtracking"
                    message = "no feasible decrease along the projected gradient path"
                break
            x_c, value_c, t = cauchy
            trial_step = 2.0 * t
            g_c = gradient_of(x_c)
            x_prev, g_prev = x, g
            # The accepted Cauchy point is committed before stage 2, so a
            # budget stop below returns it.
            x, value, g = x_c, value_c, g_c
            iterations += 1
            # Stage 2: quasi-Newton step on the free coordinates.
            free_index = [
                i for i, flag in enumerate(_free_mask(x_c, g_c, lo, hi)) if flag
            ]
            if free_index:
                records = _restricted_records(pairs, free_index)
                g_f = tuple(g_c[i] for i in free_index)
                direction_f = tuple(
                    -r for r in _two_loop(g_f, records, _scaling(records))
                )
                slope = dot(g_f, direction_f)
                if slope < 0.0:
                    direction = [0.0] * size
                    for position, i in enumerate(free_index):
                        direction[i] = direction_f[position]
                    alpha = 1.0 if records else t
                    for _ in range(_MAX_BACKTRACKS):
                        point = _project(
                            tuple(
                                a + alpha * b
                                for a, b in zip(x_c, direction, strict=True)
                            ),
                            lo,
                            hi,
                        )
                        moved = tuple(a - b for a, b in zip(point, x_c, strict=True))
                        decrease = dot(g_c, moved)
                        if decrease < 0.0:
                            trial_value = value_of(point)
                            if trial_value <= value_c + _ARMIJO * decrease:
                                x, value = point, trial_value
                                g = gradient_of(point)
                                subspace += 1
                                break
                        alpha *= 0.5
            if memory > 0:
                s_new = tuple(a - b for a, b in zip(x, x_prev, strict=True))
                y_new = tuple(a - b for a, b in zip(g, g_prev, strict=True))
                pairs.append((s_new, y_new))
    except _BudgetExhausted:
        stop_reason = "budget"
        message = "objective evaluation budget exhausted"
    value, g = unit.physical(value), unit.physical_vector(g)
    pg_norm = norm(_residual(x, g, lo, hi, 1.0))
    report = box_kkt_report(
        x, g, lo, hi, tolerance=tolerance, bound_tolerance=tolerance
    )
    return BoxResult(
        x=x,
        value=value,
        gradient_norm=pg_norm,
        iterations=iterations,
        evaluations=counts[0] + counts[1],
        converged=stop_reason == "projected_gradient",
        message=unit.note(message),
        gradient=g,
        stop_reason=stop_reason,
        status=_STATUS_BY_STOP[stop_reason],
        function_evaluations=counts[0],
        gradient_evaluations=counts[1],
        cauchy_backtracks=backtracks,
        subspace_steps=subspace,
        history_size=len(pairs) if memory > 0 else 0,
        kkt=report,
    )
