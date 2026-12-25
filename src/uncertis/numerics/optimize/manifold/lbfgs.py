"""Riemannian limited-memory BFGS with vector transport of the memory pairs.

The method is the limited-memory BFGS of Euclidean space written on a manifold of
:mod:`uncertis.numerics.optimize.manifold.embedded`: the Euclidean dot product becomes
the metric ``<., .>_x``, the straight step becomes a step along a retraction, and the
memory pairs ``(s_i, y_i)`` live in tangent spaces, so they are carried to the new
tangent space by a vector transport ``T`` before the two-loop recursion uses them.

At an iterate ``x_k`` with tangent gradient ``g_k`` and memory
``(s_i, y_i)`` (tangent at ``x_k``) the direction is ``d_k = -H_k g_k`` with
``H_k`` applied by the two-loop recursion with the initial matrix
``gamma I``, ``gamma = <s, y> / <y, y>`` of the newest stored pair (after a
skipped pair this is a transported older pair). The two-loop recursion is the
existing :func:`uncertis.numerics.optimize.unconstrained.lbfgs.two_loop_direction`
([EQ-OPT-LBFGS-001]), which uses the ambient dot product; this is the metric
of every manifold of :mod:`uncertis.numerics.optimize.manifold.embedded` and the run is
refused if the metric differs from the dot product at the start. The step is
``x_{k+1} = R_{x_k}(t d_k)`` with ``t`` from an Armijo backtracking search
(first trial ``t = 1`` for a quasi-Newton direction). Then

    ``s_k = T_{x_k -> x_{k+1}}(t d_k)``,
    ``y_k = g_{k+1} - T_{x_k -> x_{k+1}}(g_k)``,

every older pair is transported to ``x_{k+1}``, and a pair enters or stays in
the memory only if the curvature condition ``<s, y> > c ||s|| ||y||`` holds
(``c = curvature_threshold``). A pair that fails at creation is skipped; a
stored pair that fails after a transport is dropped; both are counted. The
vector transport of the embedded manifolds of this package is the orthogonal
projection ``T(v) = Pi_{x_{k+1}} v``, which is linear and tangent-valued, is
the identity for a zero step, but is neither isometric nor the derivative of
the retraction.

Hypotheses of the cited method. The method follows the Riemannian BFGS
family of Huang, Gallivan and Absil (SIAM J. Optim. 25(3), 2015), which is
cited here from the title and the idea only: the paper was not read in this
work, so none of its hypotheses is verified against its text. What the code
does check: the transport is tangent-valued and linear
(:func:`check_vector_transport`); the curvature condition holds for every
pair used; the direction is a descent direction (otherwise the memory is
cleared and steepest descent is used, and the event is counted); the step
satisfies the Armijo condition (not the Wolfe conditions). No convergence
theorem is claimed: a stop on ``stop_reason == "gradient"`` is a first-order
stationarity statement for the run, nothing more.

Main entry points:
    ``riemannian_lbfgs``: the method.
    ``check_vector_transport``: tests the transport properties the method
        relies on.

Assumptions:
    The objective is smooth near the manifold; the gradient callback returns the ambient
    (Euclidean) gradient and the manifold uses the embedded metric (as in
    :mod:`uncertis.numerics.optimize.manifold.first_order`). The manifold has a
    transport.

Common pitfalls:
    - ``converged`` means first-order stationarity (tangent gradient norm
      within tolerance); a saddle point also meets it.
    - A search that uses Armijo only gives no guarantee ``<s, y> > 0``;
      ``pairs_skipped`` and ``pairs_dropped`` show how often the curvature
      condition removed a pair. A large count means the memory is mostly
      empty and the method behaves like steepest descent.
    - ``max_evaluations`` is tested between iterations: one search may
      overshoot it by at most ``max_backtracks`` evaluations.
    - A transport of the wrong sign or one that is not the identity at a
      zero step is not visible in ``memory_resets``: every stored pair has
      ``<s, y> > 0``, so the two-loop matrix is positive definite and its
      direction is a descent direction in exact arithmetic (a reset can only
      come from rounding or from a failed search). It shows as a failure of
      :func:`check_vector_transport` (identity error) and as stagnation of
      the run, not as a counter.

References:
    [EQ-OPT-RIEM-012], [EQ-OPT-RIEM-005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.core._checks import positive_real as _positive
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Vector, as_vector
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
)
from uncertis.numerics.optimize.manifold.embedded import (
    Manifold,
    TransportManifold,
    require_manifold,
)
from uncertis.numerics.optimize.manifold.first_order import (
    EuclideanGradient,
    Objective,
    RiemannianResult,
    _armijo,
    _combine,
    _gradient_of,
    _positive_count,
    _scale,
)
from uncertis.numerics.optimize.unconstrained.lbfgs import two_loop_direction

_STATUS_BY_REASON = {
    "gradient": "converged",
    "max_iterations": "max_iterations",
    "max_evaluations": "budget_exhausted",
    "line_search": "stagnation",
    "nonfinite_objective": "nonfinite",
    "step": "stagnation",
    "nonfinite": "nonfinite",
}


@dataclass(frozen=True, slots=True)
class RiemannianLBFGSResult(RiemannianResult):
    """Outcome of :func:`riemannian_lbfgs`.

    Extends :class:`~uncertis.numerics.optimize.manifold.first_order.RiemannianResult`
    (``algorithm == "lbfgs"``; ``resets`` is the number of memory clearings
    and ``restarts`` is zero). ``status`` is ``"converged"``,
    ``"max_iterations"``, ``"budget_exhausted"``, ``"stagnation"`` or
    ``"nonfinite"``; ``stop_reason`` adds ``"max_evaluations"``.

    Attributes:
        memory: Memory length ``m``.
        transport: Class name of the manifold whose vector transport moved
            the pairs.
        pairs_stored: Pairs that passed the curvature condition at creation.
        pairs_skipped: Pairs rejected at creation (``<s, y>`` not above the
            threshold, or so small that ``1 / <s, y>`` is not a double).
        pairs_dropped: Stored pairs removed because the curvature condition
            failed after a transport.
        pairs_transported: Transport applications to stored pairs (two vectors
            per pair count as one).
        memory_resets: Times the memory was cleared because the quasi-Newton
            direction was not finite, not a descent direction, or the search
            failed.
        final_pairs: Pairs in the memory at the end.
        curvature_threshold: The constant ``c`` of the curvature condition.

    References:
        [EQ-OPT-RIEM-012].

    """

    memory: int
    transport: str
    pairs_stored: int
    pairs_skipped: int
    pairs_dropped: int
    pairs_transported: int
    memory_resets: int
    final_pairs: int
    curvature_threshold: float


@dataclass(frozen=True, slots=True)
class VectorTransportCheck:
    """Numerical test of the properties of a vector transport.

    Attributes:
        identity_error: ``||T_{x -> x}(w) - w||`` (the transport to the same
            point must be the identity on a tangent vector).
        tangent_residual: ``check_tangent`` residual of ``T_{x -> y}(w)`` at
            ``y = R_x(v)``.
        linearity_error: ``||T(a w1 + b w2) - a T(w1) - b T(w2)||`` with
            ``a = 2``, ``b = -3`` relative to ``1 + ||w1|| + ||w2||``.
        isometry_ratio: ``||T(w)|| / ||w||`` at ``y`` (reported; the
            projection transport is not an isometry, so a value below one is
            expected and is not a failure).
        small_step_errors: ``(t, ||T_{x -> R_x(t v)}(w) - w||)`` for
            ``t = 2^-j``; the error shrinks with ``t`` for a transport that is
            the identity at zero (the vectors live in different tangent spaces
            but share the ambient space here).
        consistent: ``True`` only if the identity error, the tangent
            residual and the linearity error are within ``tolerance``.

    References:
        [EQ-OPT-RIEM-012].

    """

    identity_error: float
    tangent_residual: float
    linearity_error: float
    isometry_ratio: float
    small_step_errors: tuple[tuple[float, float], ...]
    consistent: bool


@_equation("EQ-OPT-RIEM-012")
@_scientific_method(
    "uncertis.check_vector_transport", operation="numerics.optimize.transport_check"
)
def check_vector_transport(
    manifold: TransportManifold,
    x: Sequence[float],
    v: Sequence[float],
    w1: Sequence[float],
    w2: Sequence[float],
    *,
    exponents: Sequence[int] = (1, 2, 3, 4, 5),
    tolerance: float = 1e-9,
) -> VectorTransportCheck:
    """Test that a transport is the identity at zero, tangent and linear.

    These are the properties of a vector transport associated with a
    retraction that the L-BFGS memory update uses (the transport at a zero
    step is the identity; the image is tangent at ``R_x(v)``; linearity). The
    check does not test isometry or agreement with the differentiated
    retraction, which the projection transport does not have.

    Args:
        manifold: Manifold with a transport.
        x: Point on the manifold.
        v: Tangent vector at ``x`` defining the target ``y = R_x(v)``.
        w1: Tangent vector at ``x``.
        w2: Tangent vector at ``x``.
        exponents: The ``j`` of the small-step scan ``t = 2^-j``.
        tolerance: Threshold of ``consistent``.

    Returns:
        The :class:`VectorTransportCheck` record.

    Raises:
        ValueError: If ``x`` is not a point, a vector is not tangent, or
            ``w1`` is the zero vector (the norm ratio is undefined).

    References:
        [EQ-OPT-RIEM-012].

    """
    known_number(tolerance, "tolerance")
    xv = tuple(x)
    manifold.check_point(xv)
    for name, vec in (("v", v), ("w1", w1), ("w2", w2)):
        try:
            manifold.check_tangent(xv, vec)
        except ValueError as error:
            raise ValueError(f"{name} is not tangent at x: {error}") from error
    w1v, w2v = tuple(w1), tuple(w2)
    if not manifold.norm(xv, w1v) > 0.0:
        raise ValueError("w1 must be nonzero")
    same = manifold.transport(xv, xv, w1v)
    identity = math.hypot(*(a - b for a, b in zip(same, w1v, strict=True)))
    y = manifold.retract(xv, tuple(v))
    moved = manifold.transport(xv, y, w1v)
    tangent = manifold.check_tangent(y, moved, tolerance=math.inf)
    combo = tuple(2.0 * a - 3.0 * b for a, b in zip(w1v, w2v, strict=True))
    lhs = manifold.transport(xv, y, combo)
    t1 = manifold.transport(xv, y, w1v)
    t2 = manifold.transport(xv, y, w2v)
    scale = 1.0 + math.hypot(*w1v) + math.hypot(*w2v)
    linearity = (
        math.hypot(
            *(p - (2.0 * q - 3.0 * r) for p, q, r in zip(lhs, t1, t2, strict=True))
        )
        / scale
    )
    ratio = manifold.norm(y, moved) / manifold.norm(xv, w1v)
    scan = []
    for j in tuple(exponents):
        t = 2.0**-j
        target = manifold.retract(xv, tuple(t * c for c in v))
        image = manifold.transport(xv, target, w1v)
        scan.append((t, math.hypot(*(a - b for a, b in zip(image, w1v, strict=True)))))
    consistent = (
        identity <= tolerance and tangent <= tolerance and linearity <= tolerance
    )
    return VectorTransportCheck(
        identity_error=identity,
        tangent_residual=tangent,
        linearity_error=linearity,
        isometry_ratio=ratio,
        small_step_errors=tuple(scan),
        consistent=bool(consistent),
    )


@_equation("EQ-OPT-RIEM-012")
def _admissible(
    manifold: Manifold, x: Vector, s: Vector, y: Vector, threshold: float
) -> float | None:
    """Return ``<s, y>`` if it exceeds ``threshold ||s|| ||y||``, else ``None``.

    A pair whose ``<s, y>`` is so small that ``1 / <s, y>`` is not a double
    (a subnormal ``<s, y>``) is refused as well, whatever the threshold: the
    two-loop recursion needs that reciprocal.

    References:
        [EQ-OPT-RIEM-012].

    """
    sy = manifold.inner(x, s, y)
    ns = manifold.norm(x, s)
    ny = manifold.norm(x, y)
    if not (math.isfinite(sy) and ns > 0.0 and ny > 0.0):
        return None
    if sy > threshold * ns * ny and math.isfinite(1.0 / sy):
        return sy
    return None


@_equation("EQ-OPT-RIEM-012")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 7.2, Algorithms 7.4-7.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Euclidean limited-memory update and recursion. Tangent-space "
        "transport is not covered by those algorithms."
    ),
)
@_scientific_method(
    "uncertis.riemannian_lbfgs", operation="numerics.manifold.riemannian_optimization"
)
def riemannian_lbfgs(
    manifold: Manifold,
    objective: Objective,
    gradient: EuclideanGradient,
    x0: Sequence[float],
    *,
    memory: int = 10,
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-14,
    max_iterations: int = 1000,
    max_evaluations: int | None = None,
    initial_step: float = 1.0,
    sufficient_decrease: float = 1e-4,
    shrink: float = 0.5,
    max_backtracks: int = 50,
    curvature_threshold: float = 1e-8,
) -> RiemannianLBFGSResult:
    """Minimize ``f`` on a manifold by limited-memory BFGS with transport.

    Args:
        manifold: Manifold with a vector transport (a
            :class:`~uncertis.numerics.optimize.manifold.embedded.TransportManifold`).
        objective: ``f(x)`` for a flat point.
        gradient: Ambient gradient of ``f`` as a flat vector.
        x0: Starting point on the manifold (checked).
        memory: Number of pairs kept, at least one.
        gradient_tolerance: Absolute tolerance on the tangent gradient norm.
        step_tolerance: Accepted metric step length at or below which the run
            stops as ``"stagnation"`` before the gradient test is met.
        max_iterations: Iteration limit.
        max_evaluations: Optional limit on objective evaluations, tested
            between iterations (the run ends as ``"budget_exhausted"``).
        initial_step: Metric length of the first trial step of a steepest
            descent direction.
        sufficient_decrease: Armijo constant ``c1`` in ``(0, 1)``.
        shrink: Backtracking factor in ``(0, 1)``.
        max_backtracks: Trial steps per search after the first.
        curvature_threshold: ``c >= 0`` of the pair test ``<s, y> > c ||s||
            ||y||``.

    Returns:
        A :class:`RiemannianLBFGSResult`; ``converged`` means first-order
        stationarity only.

    Raises:
        ValueError: If the start is invalid, the objective or gradient is not
            finite at ``x0`` or an option is invalid.
        TypeError: If the manifold has no transport.

    Equation:
        [EQ-OPT-RIEM-012].

    References:
        [EQ-OPT-RIEM-012], [REF-NOCEDAL-WRIGHT-2006, Section 7.2] (the
        Euclidean method, classical, not read); the Riemannian form follows
        the idea of Huang, Gallivan and Absil (2015), which was not read.

    """
    mf = require_manifold(manifold)
    if not isinstance(mf, TransportManifold):
        raise TypeError("the L-BFGS method needs a manifold with transport")
    if hasattr(mf, "transport_available") and not mf.transport_available():
        raise TypeError("a component of the product has no transport")
    transport_manifold: TransportManifold = mf
    m = _positive_count(memory, "memory")
    tolerance = require_finite_real(gradient_tolerance, name="gradient_tolerance")
    if tolerance < 0.0:
        raise ValueError("gradient_tolerance must be nonnegative")
    step_tol = require_finite_real(step_tolerance, name="step_tolerance")
    if step_tol < 0.0:
        raise ValueError("step_tolerance must be nonnegative")
    limit = _positive_count(max_iterations, "max_iterations")
    budget = (
        None
        if max_evaluations is None
        else _positive_count(max_evaluations, "max_evaluations")
    )
    first_step = _positive(initial_step, "initial_step")
    c1 = require_finite_real(sufficient_decrease, name="sufficient_decrease")
    back = require_finite_real(shrink, name="shrink")
    if not 0.0 < c1 < 1.0:
        raise ValueError("sufficient_decrease must lie in (0, 1)")
    if not 0.0 < back < 1.0:
        raise ValueError("shrink must lie in (0, 1)")
    backtracks = _positive_count(max_backtracks, "max_backtracks")
    c = require_finite_real(curvature_threshold, name="curvature_threshold")
    if not 0.0 <= c < 1.0:
        raise ValueError("curvature_threshold must lie in [0, 1)")

    x = as_vector(x0, name="x0")
    if len(x) != mf.ambient_size:
        raise ValueError(f"x0 must have length {mf.ambient_size}, got {len(x)}")
    mf.check_point(x)
    unit = UNIT_ONE

    def value_of(point: Vector) -> float:
        """Return the objective in the unit of the run.

        References:
            [EQ-OPT-UNIT-001].

        """
        return unit.scaled(float(objective(point)))

    def gradient_of(point: Vector) -> Vector:
        """Return the ambient gradient in the unit of the run.

        References:
            [EQ-OPT-UNIT-001].

        """
        return unit.scaled_vector(gradient(point))

    fx = value_of(x)
    if not math.isfinite(fx):
        raise ValueError("the objective is not finite at x0")
    objective_evaluations = gradient_evaluations = 1
    first = _gradient_of(mf, gradient_of, x)
    if first is None:
        raise ValueError("the gradient is not finite at x0")
    g, gn = first
    probe = sum(c * c for c in g)
    if abs(mf.inner(x, g, g) - probe) > 1e-9 * (1.0 + probe):
        raise ValueError(
            "the metric of the manifold is not the ambient dot product, which "
            "the two-loop recursion uses"
        )
    unit = ObjectiveUnit.at_start(fx, g, x)
    fx, g, gn = unit.scaled(fx), unit.scaled_vector(g), unit.scaled(gn)
    history = [gn]
    pairs: list[tuple[Vector, Vector, float]] = []
    iterations = retractions = failures = nonfinite_values = 0
    stored = skipped = dropped = transported = memory_resets = 0
    step = 0.0
    reason = "max_iterations"
    while True:
        if gn <= tolerance:
            reason = "gradient"
            break
        if iterations >= limit:
            break
        if budget is not None and objective_evaluations >= budget:
            reason = "max_evaluations"
            break
        quasi_newton = bool(pairs)
        if quasi_newton:
            d = _scale(-1.0, two_loop_direction(g, [(s, y) for s, y, _ in pairs]))
            if all(math.isfinite(c) for c in d):
                d = mf.project_tangent(x, d)
                dn = mf.norm(x, d)
                usable = math.isfinite(dn) and dn > 0.0
                usable = usable and not (mf.inner(x, g, d) >= -1e-10 * gn * dn)
            else:
                usable = False
            if not usable:
                memory_resets += 1
                pairs.clear()
                quasi_newton = False
        if not quasi_newton:
            d = _scale(-1.0, g)
            dn = gn
        slope = mf.inner(x, g, d)
        t0 = 1.0 if quasi_newton else first_step / dn
        search = _armijo(
            mf,
            value_of,
            x,
            fx,
            d,
            slope,
            t0,
            sufficient_decrease=c1,
            shrink=back,
            max_backtracks=backtracks,
            refine=False,
        )
        objective_evaluations += search.evaluations
        retractions += search.retractions
        failures += search.retraction_errors
        nonfinite_values += search.nonfinite_values
        trial = search.trial
        if trial is None and quasi_newton:
            memory_resets += 1
            pairs.clear()
            continue
        if trial is None:
            all_nonfinite = (
                search.nonfinite_values > 0
                and search.nonfinite_values == search.evaluations
                and search.retraction_errors == 0
            )
            reason = "nonfinite_objective" if all_nonfinite else "line_search"
            break
        previous_x, previous_g = x, g
        x, fx, step = trial.x, trial.value, trial.step
        iterations += 1
        moved = step * dn
        updated = _gradient_of(mf, gradient_of, x)
        gradient_evaluations += 1
        if updated is None:
            gn = math.nan
            history.append(gn)
            reason = "nonfinite"
            break
        g, gn = updated
        history.append(gn)
        if moved <= step_tol and gn > tolerance:
            reason = "step"
            break
        # Transport the memory to the new tangent space and re-test it.
        carried: list[tuple[Vector, Vector, float]] = []
        for s_old, y_old, _ in pairs:
            s_new = transport_manifold.transport(previous_x, x, s_old)
            y_new = transport_manifold.transport(previous_x, x, y_old)
            transported += 1
            sy_old = _admissible(mf, x, s_new, y_new, c)
            if sy_old is None:
                dropped += 1
            else:
                carried.append((s_new, y_new, 1.0 / sy_old))
        s_k = transport_manifold.transport(previous_x, x, _scale(step, d))
        y_k = _combine(
            1.0, g, -1.0, transport_manifold.transport(previous_x, x, previous_g)
        )
        sy = _admissible(mf, x, s_k, y_k, c)
        if sy is None:
            skipped += 1
        else:
            stored += 1
            carried.append((s_k, y_k, 1.0 / sy))
        pairs = carried[-m:]
    stalled = reason in ("line_search", "step") and gn <= unit.stall_tolerance(
        tolerance
    )
    if stalled:
        reason = "gradient"
    messages = {
        "gradient": "first-order stationary point: tangent gradient norm within "
        "tolerance (second-order condition not checked)",
        "max_iterations": "iteration limit reached",
        "max_evaluations": "objective evaluation budget reached",
        "line_search": "no Armijo step found along the search direction",
        "nonfinite_objective": "the objective was not finite at any trial step",
        "step": "accepted step below the step tolerance before the gradient "
        "tolerance was met",
        "nonfinite": "the gradient became non-finite",
    }
    return RiemannianLBFGSResult(
        x=x,
        value=unit.physical(fx),
        gradient_norm=unit.physical(gn),
        iterations=iterations,
        converged=reason == "gradient",
        status=_STATUS_BY_REASON[reason],
        stop_reason=reason,
        algorithm="lbfgs",
        objective_evaluations=objective_evaluations,
        gradient_evaluations=gradient_evaluations,
        retractions=retractions,
        retraction_failures=failures,
        nonfinite_values=nonfinite_values,
        resets=memory_resets,
        restarts=0,
        step_size=step,
        point_residual=mf.check_point(x, tolerance=math.inf),
        gradient_norm_history=unit.physical_vector(history),
        message=unit.note(STALL_NOTE if stalled else messages[reason]),
        memory=m,
        transport=type(mf).__name__,
        pairs_stored=stored,
        pairs_skipped=skipped,
        pairs_dropped=dropped,
        pairs_transported=transported,
        memory_resets=memory_resets,
        final_pairs=len(pairs),
        curvature_threshold=c,
    )
