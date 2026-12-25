"""Derivative-free Nelder-Mead simplex minimization."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, non_negative_real, positive_real
from uncertis.numerics.linalg import Vector, as_vector, norm
from uncertis.numerics.optimize._common import _EPS, ScalarFunction
from uncertis.numerics.optimize.results import OptimizationResult
from uncertis.numerics.optimize.unconstrained.bounds import Bounds, BoxTransform

# Beyond 1/eps times the start scale a coordinate no longer resolves unit
# steps, so the relative simplex tests carry no information there.
_DIVERGENCE_FACTOR = 1.0 / _EPS
_SMALLEST = 8.0 * _EPS  # relative size of a simplex without room for a step

# A claimed convergence is confirmed by restarts from a fresh simplex; this is
# the largest number of restarts before the claim is declared unconfirmed.
_MAX_RESTARTS = 3


@_equation("EQ-OPT-BOX-001")
@_equation("EQ-OPT-NM-001")
@_source("REF-JAMES-ROOS-1975", where=None, relation="background")
@_source("REF-NELDER-MEAD-1965", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 9.5, pp. 238-241",
    review="equation_read",
    relation="background",
    note="Gives simplex reflection, expansion, contraction, and shrink steps.",
)
@_scientific_method(
    "uncertis.minimize_nelder_mead",
    operation="numerics.optimize.derivative_free_minimization",
)
def minimize_nelder_mead(
    function: ScalarFunction,
    x0: Sequence[float],
    *,
    initial_step: float = 0.1,
    tolerance: float = 1e-10,
    max_evaluations: int = 20_000,
    bounds: Bounds | None = None,
) -> OptimizationResult:
    """Minimize a function without derivatives by the Nelder-Mead simplex.

    With ``bounds`` the simplex moves in the unconstrained coordinates of
    :class:`BoxTransform`, so every evaluated point lies inside the box; the
    returned ``x`` is mapped back to the original coordinates.

    Divergence. A simplex with a non-finite coordinate, or whose best vertex
    has a coordinate larger than ``max(1, max_i |x0_i|) / eps``, ends the run
    with ``converged=False`` and a message that the simplex diverged (the
    objective appears unbounded below); the simplex tolerance is never
    accepted there. Non-finite objective values remain ``+inf`` barriers.

    Confirmation. When the simplex tolerance is met, a fresh axis-aligned
    simplex with the starting edge rule is built around the best point and the
    iteration is run again. ``converged=True`` is reported only if the restart
    reproduces both the objective value (within ``tolerance``) and the point
    (within ``sqrt(tolerance)`` relative to ``max(|x_i|, max(1, |x0_i|))``). If
    the value is reproduced but the point is not, the objective is flat along
    a direction and the minimiser is not determined: the result is not
    converged and the message gives the displacement. At most three restarts
    are made, all counted in ``max_evaluations``; the number of restarts is
    stated in the message.

    Args:
        function: Scalar objective; non-finite values are treated as ``+inf``.
        x0: Finite starting point.
        initial_step: Relative edge length of the starting simplex.
        tolerance: Stop when the simplex value spread falls below this value.
        max_evaluations: Maximum objective evaluations.
        bounds: Optional ``(low, high)`` per coordinate (``None`` or infinite
            for a missing bound).

    Returns:
        Minimization result; ``gradient_norm`` is ``nan`` (not computed).

    Raises:
        ValueError: If ``x0`` is empty or outside the bounds.

    Equation:
        [EQ-OPT-NM-001], [EQ-OPT-BOX-001].

    References:
        [REF-NELDER-MEAD-1965], [REF-NOCEDAL-WRIGHT-2006, Section 9.5],
        [REF-JAMES-ROOS-1975].

    """
    integer_at_least(max_evaluations, "max_evaluations", 0)
    non_negative_real(tolerance, "tolerance")
    positive_real(initial_step, "initial_step")
    start = as_vector(x0, name="x0")
    if not start:
        raise ValueError("x0 must be non-empty")
    if bounds is not None:
        transform = BoxTransform.from_bounds(bounds, len(start))
        inner = minimize_nelder_mead(
            lambda z: function(transform.to_outer(z)),
            transform.to_inner(start),
            initial_step=initial_step,
            tolerance=tolerance,
            max_evaluations=max_evaluations,
        )
        return OptimizationResult(
            transform.to_outer(inner.x),
            inner.value,
            inner.gradient_norm,
            inner.iterations,
            inner.evaluations,
            inner.converged,
            inner.message,
        )
    counter = [0]

    def f(point: Vector) -> float:
        """Evaluate the objective, mapping failures to ``+inf``.

        References:
            [REF-NELDER-MEAD-1965]. No equation is evaluated.

        """
        counter[0] += 1
        try:
            value = float(function(point))
        except (ValueError, OverflowError, ZeroDivisionError):
            return math.inf
        return value if math.isfinite(value) else math.inf

    divergence_bound = _DIVERGENCE_FACTOR * max(1.0, max(abs(c) for c in start))
    scales = [max(1.0, abs(c)) for c in start]
    point_tolerance = math.sqrt(tolerance)
    iterations = 0
    restarts = 0
    claimed: tuple[Vector, float] | None = None
    centre = start
    while True:
        point, value, used, status, message = _iterate(
            f,
            counter,
            _initial_simplex(centre, initial_step),
            tolerance,
            max_evaluations,
            divergence_bound,
        )
        iterations += used
        if claimed is not None and status == "limit":
            if value < claimed[1]:
                claimed = (point, value)
            message = (
                "evaluation limit reached while a restart was confirming the "
                f"simplex tolerance ({restarts} restarts made)"
            )
            status = "unconfirmed"
        if status != "tolerance":
            if claimed is not None and (
                status == "unconfirmed" or claimed[1] <= value
            ):
                point, value = claimed
            return OptimizationResult(
                point, value, math.nan, iterations, counter[0], False, message
            )
        if claimed is not None:
            value_change = abs(value - claimed[1])
            displacement = max(
                abs(a - b) / max(abs(a), abs(b), scale)
                for a, b, scale in zip(point, claimed[0], scales, strict=True)
            )
            same_value = value_change <= tolerance * max(1.0, abs(claimed[1]))
            if same_value and displacement <= point_tolerance:
                best = (point, value) if value < claimed[1] else claimed
                return OptimizationResult(
                    best[0],
                    best[1],
                    math.nan,
                    iterations,
                    counter[0],
                    True,
                    f"simplex tolerance met, confirmed by {restarts} "
                    f"restart{'s' if restarts > 1 else ''}",
                )
            if restarts >= _MAX_RESTARTS:
                best = (point, value) if value < claimed[1] else claimed
                return OptimizationResult(
                    best[0],
                    best[1],
                    math.nan,
                    iterations,
                    counter[0],
                    False,
                    _unconfirmed_message(
                        same_value, value_change, displacement, restarts
                    ),
                )
        claimed = (point, value)
        centre = point
        restarts += 1


@_equation("EQ-OPT-NM-001")
@_source("REF-NELDER-MEAD-1965", where=None, relation="background")
def _initial_simplex(centre: Vector, step: float) -> list[Vector]:
    """Return the axis-aligned starting simplex around ``centre``.

    Vertex ``i`` moves coordinate ``i`` by ``step * max(1, |centre_i|)``.

    References:
        [EQ-OPT-NM-001], [REF-NELDER-MEAD-1965].

    """
    simplex = [tuple(centre)]
    for index in range(len(centre)):
        vertex = list(centre)
        vertex[index] += step * max(1.0, abs(centre[index]))
        simplex.append(tuple(vertex))
    return simplex


@_source("REF-NELDER-MEAD-1965", where=None, relation="background")
def _unconfirmed_message(
    same_value: bool, value_change: float, displacement: float, restarts: int
) -> str:
    """Describe a claimed convergence that the restarts did not confirm.

    References:
        [REF-NELDER-MEAD-1965]. No equation is evaluated.

    """
    if same_value:
        return (
            "simplex tolerance met but not confirmed: a restart reproduced the "
            f"objective yet moved the point by {displacement:.3g} (relative), so "
            "the objective is flat along a direction and the minimiser is not "
            f"determined (after {restarts} restarts)"
        )
    return (
        "simplex tolerance met but not confirmed: a restart changed the "
        f"objective by {value_change:.3g} and the point by {displacement:.3g} "
        f"(relative) (after {restarts} restarts)"
    )


@_equation("EQ-OPT-NM-001")
@_source("REF-NELDER-MEAD-1965", where=None, relation="background")
def _iterate(
    f: ScalarFunction,
    counter: list[int],
    simplex: list[Vector],
    tolerance: float,
    max_evaluations: int,
    divergence_bound: float,
) -> tuple[Vector, float, int, str, str]:
    """Run the simplex iteration until tolerance, divergence or the limit.

    ``counter[0]`` is the running total of objective evaluations, shared by
    all runs. Returns ``(point, value, iterations, status, message)`` where
    ``status`` is ``"tolerance"``, ``"diverged"``, ``"failed"`` or ``"limit"``.

    References:
        [EQ-OPT-NM-001], [REF-NELDER-MEAD-1965].

    """
    size = len(simplex) - 1
    values = [f(vertex) for vertex in simplex]
    iterations = 0
    while counter[0] < max_evaluations:
        order = sorted(range(size + 1), key=lambda i: values[i])
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if not all(math.isfinite(c) for v in simplex for c in v) or (
            max(abs(c) for c in simplex[0]) > divergence_bound
        ):
            return (
                simplex[0],
                values[0],
                iterations,
                "diverged",
                "simplex diverged: a vertex is non-finite or has left the range "
                f"{divergence_bound:.3g} in which the relative tests are "
                "meaningful (the objective appears unbounded below)",
            )
        near = abs(values[-1] - values[0]) <= tolerance * max(1.0, abs(values[0]))
        if near or math.isinf(values[-1]):
            size_now = max(
                norm(tuple(a - b for a, b in zip(v, simplex[0], strict=True)))
                for v in simplex
            )
            scale = max(1.0, norm(simplex[0]))
            if near and size_now <= math.sqrt(tolerance) * scale:
                return (
                    simplex[0],
                    values[0],
                    iterations,
                    "tolerance",
                    "simplex tolerance met",
                )
            # Next to points without a value the values of a small simplex never agree.
            floor = math.sqrt(tolerance) if math.isinf(values[0]) else _SMALLEST
            if not near and size_now <= floor * scale:
                return (
                    simplex[0],
                    values[0],
                    iterations,
                    "failed",
                    "the simplex shrank to one point, but not every vertex has a "
                    "finite value",
                )
        iterations += 1
        centroid = tuple(
            math.fsum(vertex[j] for vertex in simplex[:-1]) / size for j in range(size)
        )

        worst = simplex[-1]

        def along(
            coefficient: float,
            centroid: Vector = centroid,
            worst: Vector = worst,
        ) -> Vector:
            """Return ``centroid + coefficient (centroid - worst)``.

            References:
                [EQ-OPT-NM-001], [REF-NELDER-MEAD-1965].

            """
            return tuple(
                c + coefficient * (c - w) for c, w in zip(centroid, worst, strict=True)
            )

        reflected = along(1.0)
        reflected_value = f(reflected)
        if values[0] <= reflected_value < values[-2]:
            simplex[-1], values[-1] = reflected, reflected_value
            continue
        if reflected_value < values[0]:
            expanded = along(2.0)
            expanded_value = f(expanded)
            if expanded_value < reflected_value:
                simplex[-1], values[-1] = expanded, expanded_value
            else:
                simplex[-1], values[-1] = reflected, reflected_value
            continue
        contracted = along(0.5 if reflected_value < values[-1] else -0.5)
        contracted_value = f(contracted)
        if contracted_value < min(reflected_value, values[-1]):
            simplex[-1], values[-1] = contracted, contracted_value
            continue
        best = simplex[0]
        simplex = [best] + [
            tuple(b + 0.5 * (v - b) for b, v in zip(best, vertex, strict=True))
            for vertex in simplex[1:]
        ]
        values = [values[0]] + [f(vertex) for vertex in simplex[1:]]
    best_index = min(range(size + 1), key=lambda i: values[i])
    return (
        simplex[best_index],
        values[best_index],
        iterations,
        "limit",
        "evaluation limit reached",
    )
