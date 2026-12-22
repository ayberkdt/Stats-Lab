"""Limited-memory BFGS with a strong-Wolfe line search.

:func:`minimize_lbfgs` keeps at most ``memory`` curvature pairs
``(s_i, y_i)``, applies the inverse-Hessian approximation to the gradient by
the two-loop recursion in ``O(n m)`` operations and never forms an ``n x n``
matrix. The line search is the strong-Wolfe search of
:mod:`uncertis.numerics.optimize.unconstrained.bfgs`, imported unchanged.

Curvature safeguard. A pair enters the history only when ``s'y`` is
positive relative to ``||s|| ||y||``. With ``curvature="skip"`` (default) a
failing pair is dropped and counted. With ``curvature="damp"`` the pair is
repaired by Powell-type damping against the scaled-identity model
``B0 = I / gamma`` (derived here, see ADR-0387) and counted; pairs that
pass the test are never altered.

Experimental: the API may change before it is declared
stable.

Guide: docs/foundations/mathematical-infrastructure.md

References:
    [REF-NOCEDAL-WRIGHT-2006, Sections 3.5, 6.1, and 7.2].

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
from uncertis.numerics.optimize._common import _EPS, ScalarFunction
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
)
from uncertis.numerics.optimize.results import OptimizationResult
from uncertis.numerics.optimize.unconstrained.bfgs import _strong_wolfe

# Relative curvature threshold: a pair needs s'y > threshold ||s|| ||y||.
_CURVATURE_THRESHOLD = 1e-10
# Powell damping keeps s'r at this fraction of s'B s.
_DAMPING_FRACTION = 0.2
# A predicted decrease below this many ulps of |f| cannot be resolved.
_ROUNDING_FACTOR = 16.0

_STATUS_BY_STOP = {
    "gradient": "converged",
    "max_iterations": "max_iterations",
    "budget": "budget_exhausted",
    "line_search": "stagnation",
    "resolution": "stagnation",
}


@dataclass(frozen=True, slots=True)
class LBFGSResult(OptimizationResult):
    """Outcome of :func:`minimize_lbfgs`.

    Extends :class:`OptimizationResult` (``x``, ``value``, ``gradient_norm``,
    ``iterations``, ``evaluations`` = function plus gradient evaluations,
    ``converged``, ``message``).

    Args:
        gradient: Gradient at ``x``, evaluated at the returned point.
        stop_reason: ``"gradient"``, ``"max_iterations"``, ``"budget"``,
            ``"line_search"`` or ``"resolution"``. Only ``"gradient"`` sets
            ``converged``.
        status: ``"converged"``, ``"max_iterations"``, ``"budget_exhausted"``
            or ``"stagnation"``.
        function_evaluations: Objective evaluations, line search included.
        gradient_evaluations: Gradient evaluations.
        history_size: Curvature pairs stored at the end (at most ``memory``).
        skipped_updates: Pairs dropped by the curvature safeguard.
        damped_updates: Pairs repaired by damping.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Sections 6.1 and 7.2].

    """

    gradient: Vector
    stop_reason: str
    status: str
    function_evaluations: int
    gradient_evaluations: int
    history_size: int
    skipped_updates: int
    damped_updates: int


class _BudgetExhausted(Exception):
    """Raised inside the counted objective when the budget is used up.

    References:
        No mathematical equation is evaluated.

    """


@_equation("EQ-OPT-LBFGS-001")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 7.2, Algorithm 7.4",
    review="equation_read",
    relation="background",
    note=(
        "Gives the two-loop multiplication by the limited-memory "
        "inverse-Hessian approximation."
    ),
)
@_scientific_method(
    "uncertis.two_loop_direction", operation="numerics.optimize.inverse_hessian_product"
)
def two_loop_direction(
    vector: Sequence[float],
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    scale: float | None = None,
) -> Vector:
    """Apply the limited-memory inverse-Hessian approximation to ``vector``.

    Computes ``H v`` for ``H`` the BFGS matrix built from the initial matrix
    ``gamma I`` and the pairs, oldest first, by the two-loop recursion;
    ``H`` is never formed. Every pair needs ``s'y > 0``.

    Args:
        vector: Vector ``v`` (usually the gradient).
        pairs: Pairs ``(s, y)``, oldest first.
        scale: Initial scaling ``gamma``; default ``s'y / y'y`` of the newest
            pair, or ``1`` without pairs.

    Returns:
        The vector ``H v``. The search direction is its negative.

    Raises:
        ValueError: If lengths differ, a pair has ``s'y <= 0`` or ``scale``
            is not positive.

    Equation:
        [EQ-OPT-LBFGS-001].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 7.2] (classical, not read).

    """
    q = as_vector(vector, name="vector")
    records: list[tuple[Vector, Vector, float]] = []
    for s, y in pairs:
        s_vec = as_vector(s, name="s")
        y_vec = as_vector(y, name="y")
        if len(s_vec) != len(q) or len(y_vec) != len(q):
            raise ValueError("pair vectors must match the vector length")
        sy = dot(s_vec, y_vec)
        if not sy > 0.0:
            raise ValueError("every pair needs s'y > 0")
        records.append((s_vec, y_vec, 1.0 / sy))
    if scale is None:
        gamma = _scaling(records)
    else:
        gamma = require_finite_real(scale, name="scale")
        if gamma <= 0.0:
            raise ValueError("scale must be positive")
    return _two_loop(q, records, gamma)


@_equation("EQ-OPT-BFGS-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Equation 6.20", relation="background")
def _scaling(records: Sequence[tuple[Vector, Vector, float]]) -> float:
    """Return ``gamma = s'y / y'y`` of the newest pair, ``1`` without pairs.

    Equation:
        [EQ-OPT-BFGS-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Equation 6.20].

    """
    if not records:
        return 1.0
    s, y, rho = records[-1]
    return 1.0 / (rho * dot(y, y))


@_equation("EQ-OPT-LBFGS-001")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 7.2", relation="background")
def _two_loop(
    vector: Vector,
    records: Sequence[tuple[Vector, Vector, float]],
    gamma: float,
) -> Vector:
    """Run the two-loop recursion on validated records ``(s, y, 1/s'y)``.

    Equation:
        [EQ-OPT-LBFGS-001].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 7.2] (classical, not read).

    """
    q = vector
    alphas: list[float] = []
    for s, y, rho in reversed(records):
        alpha = rho * dot(s, q)
        alphas.append(alpha)
        q = tuple(qi - alpha * yi for qi, yi in zip(q, y, strict=True))
    r = tuple(gamma * qi for qi in q)
    for (s, y, rho), alpha in zip(records, reversed(alphas), strict=True):
        beta = rho * dot(y, r)
        coefficient = alpha - beta
        r = tuple(ri + coefficient * si for ri, si in zip(r, s, strict=True))
    return r


@_equation("EQ-OPT-LBFGS-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 6.1", relation="background")
def _safeguarded_pair(
    s: Vector, y: Vector, gamma: float, policy: str
) -> tuple[Vector, float, str] | None:
    """Return the pair to store as ``(y, s'y, kind)``, or ``None`` to skip.

    ``kind`` is ``"plain"`` or ``"damped"``. A pair with
    ``s'y > 1e-10 ||s|| ||y||`` is kept as it is. Otherwise ``"skip"`` drops
    it, and ``"damp"`` replaces ``y`` by ``theta y + (1 - theta) s / gamma``
    with ``theta = 0.8 s'B s / (s'B s - s'y)``, ``B = I / gamma``, so that
    the new curvature equals ``0.2 s'B s > 0`` (derived here; damping only
    the pairs that fail the plain test keeps good pairs untouched). When
    ``s'Bs - s'y <= 0`` or ``theta`` falls outside ``[0, 1]`` (possible for a
    tiny positive ``s'y`` and a large ``gamma``) the pair is skipped.

    Equation:
        [EQ-OPT-LBFGS-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 6.1].

    """
    sy = dot(s, y)
    ss = dot(s, s)
    if ss == 0.0:
        return None
    if sy > _CURVATURE_THRESHOLD * norm(s) * norm(y) and sy > 0.0:
        return y, sy, "plain"
    if policy != "damp":
        return None
    sbs = ss / gamma
    denominator = sbs - sy
    if not denominator > 0.0:
        return None
    theta = (1.0 - _DAMPING_FRACTION) * sbs / denominator
    if not 0.0 <= theta <= 1.0:
        return None
    repaired = tuple(
        theta * yi + (1.0 - theta) * si / gamma for si, yi in zip(s, y, strict=True)
    )
    curvature = dot(s, repaired)
    if curvature > 0.0 and math.isfinite(curvature):
        return repaired, curvature, "damped"
    return None


@_equation("EQ-OPT-BFGS-002")
@_equation("EQ-OPT-LBFGS-001")
@_equation("EQ-OPT-LBFGS-002")
@_equation("EQ-OPT-UNIT-001")
@_equation("EQ-OPT-WOLFE-001")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 7.2, Algorithms 7.4-7.5; Section 3.5, Algorithms 3.5-3.6",
    review="equation_read",
    relation="background",
    note=(
        "Gives limited-memory BFGS and the strong Wolfe search used to select "
        "the step."
    ),
)
@_scientific_method(
    "uncertis.minimize_lbfgs", operation="numerics.optimize.unconstrained_minimization"
)
def minimize_lbfgs(
    function: ScalarFunction,
    gradient: Callable[[Vector], Sequence[float]],
    x0: Sequence[float],
    *,
    memory: int = 10,
    gradient_tolerance: float = 1e-8,
    max_iterations: int = 500,
    max_function_evaluations: int | None = None,
    curvature: str = "skip",
) -> LBFGSResult:
    """Minimize a smooth function by limited-memory BFGS (strong Wolfe).

    Storage is ``O(n m)``: at most ``memory`` pairs plus a constant number
    of work vectors. The first step is the steepest-descent step scaled to
    unit length at most; later steps use the two-loop direction with
    ``gamma = s'y / y'y`` of the newest pair and the initial trial step 1.

    Stopping rules (only the first sets ``converged``):

    * ``||grad f||_2 <= gradient_tolerance`` (absolute), reason
      ``"gradient"``;
    * ``max_iterations`` reached: ``"max_iterations"``;
    * more than ``max_function_evaluations`` objective evaluations would be
      needed: ``"budget"`` (the last accepted iterate is returned, with its
      own value and gradient);
    * the line search finds no decrease even after discarding the history
      and retrying along steepest descent: ``"line_search"``, or
      ``"resolution"`` when the estimated decrease ``0.5 g'Hg`` of the
      quasi-Newton model (``0.5 ||g||^2`` on the first iteration) is below
      ``16 eps |f|``, a heuristic that the search may be limited by rounding
      (not established). Neither is reported as success.

    Unit of the objective: when its size at the start is below one, the run
    uses ``2^k f`` and the tolerance is relative to that size
    [EQ-OPT-UNIT-001]; the result is in the unit of ``f``.

    Args:
        function: Smooth scalar objective; ``ValueError`` or a non-finite
            value at a trial point shortens the step.
        gradient: Gradient of ``function`` (required; finite differences are
            not offered here).
        x0: Finite starting point.
        memory: Number of stored pairs, at least 1.
        gradient_tolerance: Absolute tolerance on the Euclidean gradient
            norm.
        max_iterations: Maximum iterations.
        max_function_evaluations: Optional budget on objective evaluations.
        curvature: ``"skip"`` drops pairs with ``s'y <= 1e-10 ||s|| ||y||``;
            ``"damp"`` repairs them by Powell-type damping (pairs that pass
            the test are never altered).

    Returns:
        :class:`LBFGSResult` with value and gradient at the returned point.

    Raises:
        TypeError: If an integer argument is not an integer.
        ValueError: If ``x0`` is empty, ``memory < 1``, a tolerance is
            negative, ``curvature`` is unknown, a gradient has the wrong
            length, or the objective or gradient is not finite at ``x0``.

    Equation:
        [EQ-OPT-LBFGS-001], [EQ-OPT-LBFGS-002], [EQ-OPT-WOLFE-001],
        [EQ-OPT-BFGS-002], [EQ-OPT-UNIT-001].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Sections 3.5, 6.1, and 7.2].

    """
    start = as_vector(x0, name="x0")
    if not start:
        raise ValueError("x0 must be non-empty")
    for label, count in (("memory", memory), ("max_iterations", max_iterations)):
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"{label} must be an integer")
    if memory < 1:
        raise ValueError("memory must be at least 1")
    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")
    if max_function_evaluations is not None and (
        isinstance(max_function_evaluations, bool)
        or not isinstance(max_function_evaluations, int)
        or max_function_evaluations < 1
    ):
        raise ValueError("max_function_evaluations must be a positive integer")
    tolerance = require_finite_real(gradient_tolerance, name="gradient_tolerance")
    if tolerance < 0.0:
        raise ValueError("gradient_tolerance must be non-negative")
    if curvature not in ("skip", "damp"):
        raise ValueError("curvature must be 'skip' or 'damp'")
    size = len(start)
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
        return unit.scaled(float(result))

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
    records: deque[tuple[Vector, Vector, float]] = deque(maxlen=memory)
    skipped = 0
    damped = 0
    iterations = 0
    stop_reason = "max_iterations"
    message = "iteration limit reached"

    try:
        while True:
            g_norm = norm(g)
            if g_norm <= tolerance:
                stop_reason = "gradient"
                message = "gradient tolerance met"
                break
            if iterations >= max_iterations:
                break
            gamma = _scaling(records)
            use_history = bool(records)
            if use_history:
                direction = tuple(-r for r in _two_loop(g, list(records), gamma))
                slope = dot(g, direction)
                if not slope < 0.0:
                    records.clear()
                    use_history = False
            if not use_history:
                direction = tuple(-gi for gi in g)
                slope = -dot(g, g)
            # Estimated decrease of the quasi-Newton model, 0.5 g'Hg, taken
            # before the history may be cleared (a unit-Hessian model, 0.5
            # ||g||^2, on the first iteration).
            predicted = -0.5 * slope
            initial = (
                1.0 if use_history else min(1.0, 1.0 / max(norm(direction), 1e-300))
            )
            search = _strong_wolfe(
                value_of, gradient_of, x, value, g, direction, slope, initial
            )
            if search is None and use_history:
                records.clear()
                direction = tuple(-gi for gi in g)
                slope = -dot(g, g)
                initial = min(1.0, 1.0 / max(norm(direction), 1e-300))
                search = _strong_wolfe(
                    value_of, gradient_of, x, value, g, direction, slope, initial
                )
            if search is None:
                floor = _ROUNDING_FACTOR * _EPS * abs(value)
                if g_norm <= unit.stall_tolerance(tolerance):
                    stop_reason = "gradient"
                    message = STALL_NOTE
                elif predicted <= floor:
                    stop_reason = "resolution"
                    message = (
                        f"the estimated decrease {predicted:.3g} is below the "
                        f"estimated rounding {floor:.3g} of f, so the line "
                        f"search may be limited by rounding (gradient norm "
                        f"{g_norm:.3g}); not reported as converged"
                    )
                else:
                    stop_reason = "line_search"
                    message = (
                        "line search could not decrease the objective "
                        f"(gradient norm {g_norm:.3g} above the tolerance)"
                    )
                break
            _, candidate, candidate_value, new_g = search
            s = tuple(a - b for a, b in zip(candidate, x, strict=True))
            y = tuple(a - b for a, b in zip(new_g, g, strict=True))
            gamma_now = _scaling(records)
            accepted = _safeguarded_pair(s, y, gamma_now, curvature)
            if accepted is None:
                skipped += 1
            else:
                y_used, curvature_value, kind = accepted
                if kind == "damped":
                    damped += 1
                records.append((s, y_used, 1.0 / curvature_value))
            x, value, g = candidate, candidate_value, new_g
            iterations += 1
    except _BudgetExhausted:
        stop_reason = "budget"
        message = "objective evaluation budget exhausted"
    value, g = unit.physical(value), unit.physical_vector(g)
    return LBFGSResult(
        x=x,
        value=value,
        gradient_norm=norm(g),
        iterations=iterations,
        evaluations=counts[0] + counts[1],
        converged=stop_reason == "gradient",
        message=unit.note(message),
        gradient=g,
        stop_reason=stop_reason,
        status=_STATUS_BY_STOP[stop_reason],
        function_evaluations=counts[0],
        gradient_evaluations=counts[1],
        history_size=len(records),
        skipped_updates=skipped,
        damped_updates=damped,
    )
