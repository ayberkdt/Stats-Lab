"""First-order Riemannian optimization: steepest descent and conjugate gradient.

Both methods minimize ``f`` over a manifold of :mod:`uncertis.numerics.optimize.
manifolds`. The Riemannian gradient is the tangent projection of the ambient
gradient (valid for the embedded metric), the step is a backtracking Armijo
search along a retraction, and the nonlinear conjugate gradient transports the
old gradient and direction by the manifold's projection transport and resets to
steepest descent whenever the new direction is not a descent direction.

Main entry points:
    ``riemannian_steepest_descent``: gradient descent with Armijo along the
        retraction.
    ``riemannian_conjugate_gradient``: Polak-Ribiere-plus or Fletcher-Reeves
        conjugate gradient with projection transport.
    ``check_gradient``: compares ``<grad f, v>`` with the central difference
        of ``f`` along the retraction.
    ``riemannian_hessian_eigenvalues``: eigenvalues of the Riemannian Hessian
        in an orthonormal tangent basis, for small problems.

Assumptions:
    The objective is smooth on a neighbourhood of the manifold; the gradient
    callback returns the ambient (Euclidean) gradient and the manifold uses the
    embedded metric. A stop on the gradient norm is a first-order stationarity
    statement, not a minimum: use ``riemannian_hessian_eigenvalues`` for the
    second-order check. Nothing here certifies a global minimizer.

Common pitfalls:
    - ``converged`` means the tangent gradient norm met its absolute tolerance;
      a saddle point or maximum also meets it (a start exactly at a
      stationary point stops at iteration zero).
    - The conjugate gradient uses the Armijo search followed by one
      quadratic-interpolation trial, not a strong-Wolfe search, so the
      convergence theory that needs strong Wolfe steps does not apply; the
      descent reset keeps every direction a descent direction. Without the
      interpolation trial it needed 440 iterations against 241 for steepest
      descent on a 60-dimensional Rayleigh quotient (tolerance 1e-7), because
      conjugacy needs a nearly exact line search.
    - The projection transport is a vector transport, not parallel transport.
    - The counts of ``objective_evaluations`` include rejected trial points.
    - The Armijo test compares function values, which cannot resolve a
      decrease below rounding noise (about ``sqrt(eps)`` in the gradient norm
      for ``|f|`` of order one). A gradient tolerance below that may end as
      ``"max_iterations"`` or ``"stagnation"``; the result never reports
      convergence it did not meet. The conjugate gradient is more sensitive
      to this than steepest descent.

References:
    [EQ-OPT-RIEM-005], [EQ-OPT-RIEM-006], [EQ-OPT-RIEM-007],
    [EQ-OPT-RIEM-008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real as _positive
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Matrix, Vector, as_vector, symmetric_eigen
from uncertis.numerics.optimize._common import _EPS
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
)
from uncertis.numerics.optimize.manifold.embedded import (
    HessianManifold,
    Manifold,
    TransportManifold,
    _tangent_basis,
    require_manifold,
)
from uncertis.numerics.optimize.results import OptimizationResult

Objective = Callable[[Vector], float]
EuclideanGradient = Callable[[Vector], Sequence[float]]
EuclideanHessianAction = Callable[[Vector, Vector], Sequence[float]]

_STATUS_BY_REASON = {
    "gradient": "converged",
    "max_iterations": "max_iterations",
    "line_search": "stagnation",
    "nonfinite_objective": "nonfinite",
    "step": "stagnation",
    "nonfinite": "nonfinite",
}


@dataclass(frozen=True, slots=True)
class RiemannianResult:
    """Outcome of a Riemannian first-order method.

    Attributes:
        x: Final iterate (flat point).
        value: Objective value at ``x``.
        gradient_norm: Norm of the tangent gradient at ``x`` (``nan`` if the
            last gradient was not finite).
        iterations: Accepted steps.
        converged: ``True`` only for ``stop_reason == "gradient"``: a
            first-order stationary point, not a proven minimum.
        status: ``"converged"``, ``"max_iterations"``, ``"stagnation"`` or
            ``"nonfinite"`` (non-finite gradient, or an objective that was not
            finite at any trial of the last search).
        stop_reason: ``"gradient"``, ``"max_iterations"``, ``"line_search"``
            (no Armijo step found), ``"step"`` (accepted step below the step
            tolerance), ``"nonfinite_objective"`` (every trial of the last
            search had a non-finite value) or ``"nonfinite"`` (non-finite
            gradient).
        algorithm: ``"steepest_descent"``, ``"conjugate_gradient_pr_plus"`` or
            ``"conjugate_gradient_fr"``.
        objective_evaluations: Calls of the objective, rejected trials included.
        gradient_evaluations: Calls of the gradient.
        retractions: Retractions evaluated (successful or not).
        retraction_failures: Trial steps lost to a retraction that raised.
        nonfinite_values: Trial steps lost to a non-finite objective value.
        resets: Descent resets of the conjugate gradient to steepest descent.
        restarts: Periodic restarts of the conjugate gradient.
        step_size: Last accepted step ``t`` along the search direction.
        point_residual: Constraint residual of ``x`` (drift off the manifold).
        gradient_norm_history: Tangent gradient norm at every iterate, start
            included.
        message: Human-readable termination reason.

    References:
        [EQ-OPT-RIEM-005], [EQ-OPT-RIEM-006].

    """

    x: Vector
    value: float
    gradient_norm: float
    iterations: int
    converged: bool
    status: str
    stop_reason: str
    algorithm: str
    objective_evaluations: int
    gradient_evaluations: int
    retractions: int
    retraction_failures: int
    nonfinite_values: int
    resets: int
    restarts: int
    step_size: float
    point_residual: float
    gradient_norm_history: tuple[float, ...]
    message: str

    @_equation("EQ-OPT-RIEM-005")
    def as_optimization_result(self) -> OptimizationResult:
        """Return the common :class:`OptimizationResult` view.

        Returns:
            ``OptimizationResult`` with ``evaluations`` the number of objective
            calls.

        References:
            [EQ-OPT-RIEM-005]. No mathematical equation is evaluated.

        """
        return OptimizationResult(
            x=self.x,
            value=self.value,
            gradient_norm=self.gradient_norm,
            iterations=self.iterations,
            evaluations=self.objective_evaluations,
            converged=self.converged,
            message=self.message,
        )


@dataclass(frozen=True, slots=True)
class GradientCheck:
    """Directional-derivative check of a Riemannian gradient.

    Attributes:
        directional_derivative: ``<grad f(x), v>_x`` from the callbacks.
        differences: ``(t, dq)`` with the central quotient
            ``dq = (f(R(t v)) - f(R(-t v))) / (2 t)`` for ``t = 2^-j``.
        errors: ``(t, |dq - directional_derivative|)``.
        best_error: Smallest error of the scan.
        relative_error: ``best_error / max(|directional_derivative|, 1e-300)``.

    References:
        [EQ-OPT-RIEM-007].

    """

    directional_derivative: float
    differences: tuple[tuple[float, float], ...]
    errors: tuple[tuple[float, float], ...]
    best_error: float
    relative_error: float


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_count(value: object, name: str) -> int:
    """Validate a positive integer.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int")
    return value


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _scale(a: float, v: Sequence[float]) -> Vector:
    """Return ``a v``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return tuple(a * c for c in v)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _combine(a: float, u: Sequence[float], b: float, v: Sequence[float]) -> Vector:
    """Return ``a u + b v``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return tuple(a * p + b * q for p, q in zip(u, v, strict=True))


@_equation("EQ-OPT-RIEM-005")
def _has_hidden_metric(manifold: object) -> bool:
    """Return whether a product hides a component metric that it does not combine.

    A :class:`~uncertis.numerics.optimize.manifold.embedded.ProductManifold`
    maps the ambient gradient block by block (``riemannian_gradient``) and
    provides the block orthonormal frames, so it is not hidden here (it refuses
    a framed component without a gradient map and with a non-dot metric
    itself). A different object that exposes ``components`` with a component
    that has its own gradient map or frame but no such map of its own cannot be
    used by methods that take ``project_tangent`` as the gradient.

    References:
        [EQ-OPT-RIEM-005]. No mathematical equation is evaluated.

    """
    if hasattr(manifold, "riemannian_gradient"):
        return False
    for component in getattr(manifold, "components", ()):
        if hasattr(component, "riemannian_gradient") or hasattr(
            component, "to_orthonormal_frame"
        ):
            return True
        if _has_hidden_metric(component):
            return True
    return False


@_equation("EQ-OPT-RIEM-005")
def _gradient_of(
    manifold: Manifold, gradient: EuclideanGradient, x: Vector
) -> tuple[Vector, float] | None:
    """Return the tangent gradient and its norm, or ``None`` if not finite.

    References:
        [EQ-OPT-RIEM-005]. No mathematical equation is evaluated.

    """
    raw = tuple(gradient(x))
    if len(raw) != manifold.ambient_size:
        raise ValueError(
            f"gradient must have length {manifold.ambient_size}, got {len(raw)}"
        )
    if not all(math.isfinite(c) for c in raw):
        return None
    if _has_hidden_metric(manifold):
        raise ValueError(
            "a component of the product has a metric that is not the ambient dot "
            "product (riemannian_gradient / orthonormal frame); the first-order "
            "methods cannot use it"
        )
    mapper = getattr(manifold, "riemannian_gradient", None)
    tangent = (
        tuple(mapper(x, raw)) if callable(mapper) else manifold.project_tangent(x, raw)
    )
    length = manifold.norm(x, tangent)
    if not math.isfinite(length):
        return None
    return tangent, length


@dataclass(frozen=True, slots=True)
class _Options:
    """Validated shared options of the first-order methods.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """

    gradient_tolerance: float
    step_tolerance: float
    max_iterations: int
    initial_step: float
    sufficient_decrease: float
    shrink: float
    max_backtracks: int
    restart_every: int | None


@dataclass(frozen=True, slots=True)
class _Trial:
    """Accepted point of a backtracking search.

    References:
        [EQ-OPT-RIEM-005]. No equation is evaluated.

    """

    x: Vector
    value: float
    step: float


@dataclass(frozen=True, slots=True)
class _Search:
    """Outcome and bookkeeping of one backtracking search.

    References:
        [EQ-OPT-RIEM-005]. No equation is evaluated.

    """

    trial: _Trial | None
    evaluations: int
    retractions: int
    retraction_errors: int
    nonfinite_values: int


@_equation("EQ-OPT-RIEM-005")
@_equation("EQ-OPT-RIEM-006")
def _armijo(
    manifold: Manifold,
    objective: Objective,
    x: Vector,
    fx: float,
    direction: Vector,
    slope: float,
    first_step: float,
    *,
    sufficient_decrease: float,
    shrink: float,
    max_backtracks: int,
    refine: bool,
) -> _Search:
    """Backtrack ``t`` until ``f(R_x(t d)) <= f + c t slope`` (plus slack).

    The slack ``8 eps max(|f|, 1)`` accepts a decrease that rounding cannot
    resolve, so a nearly converged iterate is not rejected by noise. With
    ``refine`` one more trial is made at the minimizer
    ``-slope t^2 / (2 (f(t) - f(0) - slope t))`` of the quadratic through the
    accepted step (made only when the curvature gap exceeds ``64 eps max(|f|, 1)``, kept
    within a factor 20 of ``t`` and used only when it also
    satisfies the Armijo test and does not raise the value).

    Returns:
        The accepted trial or ``None`` and the counts of objective
        evaluations, retractions, failed retractions and non-finite values.

    References:
        [EQ-OPT-RIEM-005], [EQ-OPT-RIEM-006].

    """
    slack = 8.0 * _EPS * max(abs(fx), 1.0)
    t = first_step
    evaluations = retractions = errors = nonfinite = 0
    for _ in range(max_backtracks + 1):
        retractions += 1
        try:
            candidate = manifold.retract(x, _scale(t, direction))
        except ValueError:
            errors += 1
            t *= shrink
            continue
        value = float(objective(candidate))
        evaluations += 1
        if math.isfinite(value):
            if value <= fx + sufficient_decrease * t * slope + slack:
                trial = _Trial(candidate, value, t)
                if refine:
                    gap = value - fx - slope * t
                    if gap > 64.0 * _EPS * max(abs(fx), 1.0) and slope < 0.0:
                        ts = -slope * t * t / (2.0 * gap)
                        if 0.05 * t <= ts <= 20.0 * t and abs(ts - t) > 0.05 * t:
                            retractions += 1
                            try:
                                y = manifold.retract(x, _scale(ts, direction))
                            except ValueError:
                                errors += 1
                            else:
                                fy = float(objective(y))
                                evaluations += 1
                                if not math.isfinite(fy):
                                    nonfinite += 1
                                elif fy <= value and fy <= (
                                    fx + sufficient_decrease * ts * slope + slack
                                ):
                                    trial = _Trial(y, fy, ts)
                return _Search(trial, evaluations, retractions, errors, nonfinite)
        else:
            nonfinite += 1
        t *= shrink
    return _Search(None, evaluations, retractions, errors, nonfinite)


@_equation("EQ-OPT-RIEM-005")
@_equation("EQ-OPT-RIEM-006")
def _run(
    manifold: Manifold,
    objective: Objective,
    gradient: EuclideanGradient,
    x0: Sequence[float],
    *,
    method: str,
    options: _Options,
) -> RiemannianResult:
    """Shared loop of the steepest descent and the conjugate gradient.

    References:
        [EQ-OPT-RIEM-005], [EQ-OPT-RIEM-006].

    """
    gradient_tolerance = options.gradient_tolerance
    step_tolerance = options.step_tolerance
    max_iterations = options.max_iterations
    initial_step = options.initial_step
    restart_every = options.restart_every
    mf = require_manifold(manifold)
    transport: TransportManifold | None = None
    if method != "steepest_descent":
        if not isinstance(mf, TransportManifold):
            raise TypeError("the conjugate gradient needs a manifold with transport")
        transport = mf
        if hasattr(mf, "transport_available") and not mf.transport_available():
            raise TypeError("a component of the product has no transport")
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
    objective_evaluations = 1
    gradient_evaluations = 1
    first = _gradient_of(mf, gradient_of, x)
    if first is None:
        raise ValueError("the gradient is not finite at x0")
    g, gn = first
    unit = ObjectiveUnit.at_start(fx, g, x)
    fx, g, gn = unit.scaled(fx), unit.scaled_vector(g), unit.scaled(gn)
    history = [gn]
    d = _scale(-1.0, g)
    steepest = True
    iterations = retractions = failures = nonfinite_values = 0
    resets = restarts = 0
    step = 0.0
    prev_value: float | None = None
    prev_step: float | None = None
    prev_slope = 0.0
    since_restart = 0
    period = restart_every if restart_every is not None else max(mf.dimension, 1)
    reason = "max_iterations"
    while True:
        if gn <= gradient_tolerance:
            reason = "gradient"
            break
        if iterations >= max_iterations:
            break
        slope = mf.inner(x, g, d)
        dn = mf.norm(x, d)
        t0 = initial_step / dn
        if prev_step is not None and prev_value is not None and slope < 0.0:
            # Minimizer of the quadratic through the previous search: value
            # and slope at 0 and the value at the accepted step.
            gap = fx - prev_value - prev_slope * prev_step
            lo, hi = 1e-2 * prev_step, 1e2 * prev_step
            if abs(gap) <= 64.0 * _EPS * max(abs(fx), 1.0):
                # the decrease is not resolved in floating point: keep the scale
                t0 = prev_step
            elif gap > 0.0:
                t0 = min(max(-prev_slope * prev_step**2 / (2.0 * gap), lo), hi)
            else:
                t0 = hi
        search = _armijo(
            mf,
            value_of,
            x,
            fx,
            d,
            slope,
            t0,
            sufficient_decrease=options.sufficient_decrease,
            shrink=options.shrink,
            max_backtracks=options.max_backtracks,
            refine=method != "steepest_descent",
        )
        trial = search.trial
        objective_evaluations += search.evaluations
        retractions += search.retractions
        failures += search.retraction_errors
        nonfinite_values += search.nonfinite_values
        if trial is None and method != "steepest_descent" and not steepest:
            resets += 1
            d = _scale(-1.0, g)
            steepest = True
            since_restart = 0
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
        prev_value, prev_step, prev_slope = fx, trial.step, slope
        x, fx, step = trial.x, trial.value, trial.step
        iterations += 1
        moved = step * dn
        updated = _gradient_of(mf, gradient_of, x)
        gradient_evaluations += 1
        if updated is None:
            g, gn = g, math.nan
            history.append(gn)
            reason = "nonfinite"
            break
        g, gn = updated
        history.append(gn)
        if moved <= step_tolerance and gn > gradient_tolerance:
            reason = "step"
            break
        if method == "steepest_descent":
            d = _scale(-1.0, g)
            continue
        steepest = False
        assert transport is not None
        since_restart += 1
        if since_restart >= period:
            restarts += 1
            since_restart = 0
            d = _scale(-1.0, g)
            steepest = True
            continue
        old_g = transport.transport(previous_x, x, previous_g)
        old_d = transport.transport(previous_x, x, d)
        denominator = mf.inner(previous_x, previous_g, previous_g)
        if method == "conjugate_gradient_fr":
            beta = gn * gn / denominator
        else:
            beta = max(0.0, mf.inner(x, g, _combine(1.0, g, -1.0, old_g)) / denominator)
        candidate = _combine(-1.0, g, beta, old_d)
        cn = mf.norm(x, candidate)
        if not math.isfinite(cn) or mf.inner(x, g, candidate) >= -1e-8 * gn * cn:
            resets += 1
            since_restart = 0
            candidate = _scale(-1.0, g)
            steepest = True
        d = candidate
    stalled = reason in ("line_search", "step") and gn <= unit.stall_tolerance(
        gradient_tolerance
    )
    if stalled:
        reason = "gradient"
    messages = {
        "gradient": "first-order stationary point: tangent gradient norm within "
        "tolerance (second-order condition not checked)",
        "max_iterations": "iteration limit reached",
        "line_search": "no Armijo step found along the search direction",
        "nonfinite_objective": "the objective was not finite at any trial step",
        "step": "accepted step below the step tolerance before the gradient "
        "tolerance was met",
        "nonfinite": "the gradient became non-finite",
    }
    return RiemannianResult(
        x=x,
        value=unit.physical(fx),
        gradient_norm=unit.physical(gn),
        iterations=iterations,
        converged=reason == "gradient",
        status=_STATUS_BY_REASON[reason],
        stop_reason=reason,
        algorithm=method,
        objective_evaluations=objective_evaluations,
        gradient_evaluations=gradient_evaluations,
        retractions=retractions,
        retraction_failures=failures,
        nonfinite_values=nonfinite_values,
        resets=resets,
        restarts=restarts,
        step_size=step,
        point_residual=mf.check_point(x, tolerance=math.inf),
        gradient_norm_history=unit.physical_vector(history),
        message=unit.note(STALL_NOTE if stalled else messages[reason]),
    )


@_equation("EQ-OPT-RIEM-005")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 3.1, Algorithm 3.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Armijo sufficient-decrease backtracking. The Riemannian "
        "direction and retraction are separately sourced."
    ),
)
@_scientific_method(
    "uncertis.riemannian_steepest_descent",
    operation="numerics.manifold.riemannian_optimization",
)
def riemannian_steepest_descent(
    manifold: Manifold,
    objective: Objective,
    gradient: EuclideanGradient,
    x0: Sequence[float],
    *,
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-14,
    max_iterations: int = 1000,
    initial_step: float = 1.0,
    sufficient_decrease: float = 1e-4,
    shrink: float = 0.5,
    max_backtracks: int = 50,
) -> RiemannianResult:
    """Minimize ``f`` on a manifold by steepest descent with an Armijo search.

    Each step moves along ``-grad f`` through the retraction, with the largest
    ``t`` of the sequence ``t0 shrink^k`` satisfying ``f(R_x(t d)) <= f(x) + c t
    <grad f, d>``. A failed retraction or a non-finite trial value shrinks the
    step and is counted. The first trial moves ``initial_step`` in the metric
    norm; later trials start from a quadratic-interpolation guess limited to
    two decades around the previous step.

    Args:
        manifold: Manifold satisfying
        :class:`~uncertis.numerics.optimize.manifold.embedded.
            Manifold`.
        objective: ``f(x)`` for a flat point.
        gradient: Ambient (Euclidean) gradient of ``f`` as a flat vector.
        x0: Starting point on the manifold (checked).
        gradient_tolerance: Absolute tolerance on the tangent gradient norm.
        step_tolerance: Accepted metric step length at or below which the run
            stops as ``"stagnation"`` before the gradient test is met.
        max_iterations: Iteration limit.
        initial_step: Metric length of the first trial step.
        sufficient_decrease: Armijo constant ``c`` in ``(0, 1)``.
        shrink: Backtracking factor in ``(0, 1)``.
        max_backtracks: Trial steps per iteration after the first.

    Returns:
        A :class:`RiemannianResult`; ``converged`` means first-order
        stationarity only.

    Raises:
        ValueError: If ``x0`` is off the manifold or not finite, the objective
            or gradient is not finite at ``x0``, or an option is invalid.
        TypeError: If ``manifold`` does not satisfy the protocol.

    Equation:
        [EQ-OPT-RIEM-005].

    References:
        [EQ-OPT-RIEM-005], [REF-NOCEDAL-WRIGHT-2006, Chapter 3] (the Euclidean
        Armijo rule).

    """
    return _run(
        manifold,
        objective,
        gradient,
        x0,
        method="steepest_descent",
        options=_options(
            gradient_tolerance,
            step_tolerance,
            max_iterations,
            initial_step,
            sufficient_decrease,
            shrink,
            max_backtracks,
            None,
        ),
    )


@_equation("EQ-OPT-RIEM-006")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Chapter 5, pp. 120-129",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Euclidean nonlinear conjugate-gradient updates. Retraction, "
        "tangent-space transport and the manifold formulation are separate."
    ),
)
@_scientific_method(
    "uncertis.riemannian_conjugate_gradient",
    operation="numerics.manifold.riemannian_optimization",
)
def riemannian_conjugate_gradient(
    manifold: Manifold,
    objective: Objective,
    gradient: EuclideanGradient,
    x0: Sequence[float],
    *,
    beta_rule: str = "polak_ribiere_plus",
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-14,
    max_iterations: int = 1000,
    initial_step: float = 1.0,
    sufficient_decrease: float = 1e-4,
    shrink: float = 0.5,
    max_backtracks: int = 50,
    restart_every: int | None = None,
) -> RiemannianResult:
    """Minimize ``f`` on a manifold by nonlinear conjugate gradient.

    The direction is ``d_new = -g_new + beta T(d_old)`` with ``T`` the
    manifold's projection transport and ``beta`` either
    ``max(0, <g_new, g_new - T g_old> / <g_old, g_old>)`` (Polak-Ribiere
    plus) or ``<g_new, g_new> / <g_old, g_old>`` (Fletcher-Reeves). When the
    direction is not a descent direction (``<g, d> >= -1e-8 ||g|| ||d||``) it
    is reset to ``-g`` and counted. The line search is the Armijo backtracking
    of :func:`riemannian_steepest_descent` plus one trial at the minimizer of
    the quadratic through the accepted step (conjugacy needs a nearly exact
    search; steepest descent does not use it, being slower with it); if it
    fails along a conjugate direction the direction is reset once to ``-g``.

    Args:
        manifold: Manifold with a vector transport.
        objective: ``f(x)`` for a flat point.
        gradient: Ambient gradient of ``f`` as a flat vector.
        x0: Starting point on the manifold (checked).
        beta_rule: ``"polak_ribiere_plus"`` or ``"fletcher_reeves"``.
        gradient_tolerance: Absolute tolerance on the tangent gradient norm.
        step_tolerance: Metric step length at or below which the run stops as
            ``"stagnation"``.
        max_iterations: Iteration limit.
        initial_step: Metric length of the first trial step.
        sufficient_decrease: Armijo constant ``c`` in ``(0, 1)``.
        shrink: Backtracking factor in ``(0, 1)``.
        max_backtracks: Trial steps per iteration after the first.
        restart_every: Periodic restart to steepest descent after this many
            conjugate steps; default the manifold dimension.

    Returns:
        A :class:`RiemannianResult`; ``converged`` means first-order
        stationarity only.

    Raises:
        ValueError: If the start is invalid, an option is invalid or
            ``beta_rule`` is unknown.
        TypeError: If the manifold has no transport.

    Equation:
        [EQ-OPT-RIEM-006].

    References:
        [EQ-OPT-RIEM-006], [REF-NOCEDAL-WRIGHT-2006, Chapter 5] (the Euclidean
        Polak-Ribiere-plus and Fletcher-Reeves updates).

    """
    rules = {
        "polak_ribiere_plus": "conjugate_gradient_pr_plus",
        "fletcher_reeves": "conjugate_gradient_fr",
    }
    if beta_rule not in rules:
        raise ValueError(f"beta_rule must be one of {sorted(rules)}")
    if restart_every is not None:
        restart_every = _positive_count(restart_every, "restart_every")
    return _run(
        manifold,
        objective,
        gradient,
        x0,
        method=rules[beta_rule],
        options=_options(
            gradient_tolerance,
            step_tolerance,
            max_iterations,
            initial_step,
            sufficient_decrease,
            shrink,
            max_backtracks,
            restart_every,
        ),
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _options(
    gradient_tolerance: float,
    step_tolerance: float,
    max_iterations: int,
    initial_step: float,
    sufficient_decrease: float,
    shrink: float,
    max_backtracks: int,
    restart_every: int | None,
) -> _Options:
    """Validate the shared options and return them as keywords.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    c = require_finite_real(sufficient_decrease, name="sufficient_decrease")
    s = require_finite_real(shrink, name="shrink")
    if not 0.0 < c < 1.0:
        raise ValueError("sufficient_decrease must lie in (0, 1)")
    if not 0.0 < s < 1.0:
        raise ValueError("shrink must lie in (0, 1)")
    tolerance = require_finite_real(gradient_tolerance, name="gradient_tolerance")
    if tolerance < 0.0:
        raise ValueError("gradient_tolerance must be nonnegative")
    steps = require_finite_real(step_tolerance, name="step_tolerance")
    if steps < 0.0:
        raise ValueError("step_tolerance must be nonnegative")
    return _Options(
        gradient_tolerance=tolerance,
        step_tolerance=steps,
        max_iterations=_positive_count(max_iterations, "max_iterations"),
        initial_step=_positive(initial_step, "initial_step"),
        sufficient_decrease=c,
        shrink=s,
        max_backtracks=_positive_count(max_backtracks, "max_backtracks"),
        restart_every=restart_every,
    )


@_equation("EQ-OPT-RIEM-007")
@_scientific_method(
    "uncertis.check_gradient", operation="numerics.optimize.gradient_check"
)
def check_gradient(
    manifold: Manifold,
    objective: Objective,
    gradient: EuclideanGradient,
    x: Sequence[float],
    v: Sequence[float],
    *,
    exponents: Sequence[int] = tuple(range(2, 19)),
) -> GradientCheck:
    """Compare ``<grad f, v>`` with the central difference along the retraction.

    For any retraction ``d/dt f(R_x(t v))`` at ``t = 0`` equals
    ``<grad f(x), v>_x`` because ``DR_x(0)`` is the identity, so the quotient
    ``(f(R(t v)) - f(R(-t v))) / (2t)`` approaches the directional derivative
    with an error of order ``t^2`` until rounding dominates.

    Args:
        manifold: Manifold.
        objective: ``f(x)``.
        gradient: Ambient gradient of ``f``.
        x: Point on the manifold.
        v: Tangent vector at ``x``.
        exponents: The ``j`` of the scan ``t = 2^-j`` (at least one).

    Returns:
        The :class:`GradientCheck` record.

    Raises:
        ValueError: If ``x`` or ``v`` is invalid or no exponent is given.

    Equation:
        [EQ-OPT-RIEM-007].

    References:
        [EQ-OPT-RIEM-007].

    """
    mf = require_manifold(manifold)
    xv = tuple(x)
    mf.check_point(xv)
    mf.check_tangent(xv, v)
    vv = tuple(v)
    js = tuple(exponents)
    if not js:
        raise ValueError("exponents needs at least one entry")
    pair = _gradient_of(mf, gradient, xv)
    if pair is None:
        raise ValueError("the gradient is not finite at x")
    derivative = mf.inner(xv, pair[0], vv)
    quotients: list[tuple[float, float]] = []
    errors: list[tuple[float, float]] = []
    for j in js:
        t = 2.0**-j
        plus = float(objective(mf.retract(xv, _scale(t, vv))))
        minus = float(objective(mf.retract(xv, _scale(-t, vv))))
        quotient = (plus - minus) / (2.0 * t)
        quotients.append((t, quotient))
        errors.append((t, abs(quotient - derivative)))
    best = min(e for _, e in errors)
    return GradientCheck(
        directional_derivative=derivative,
        differences=tuple(quotients),
        errors=tuple(errors),
        best_error=best,
        relative_error=best / max(abs(derivative), 1e-300),
    )


@_equation("EQ-OPT-RIEM-008")
@_scientific_method(
    "uncertis.riemannian_hessian_eigenvalues",
    operation="numerics.manifold.hessian_spectrum",
)
def riemannian_hessian_eigenvalues(
    manifold: HessianManifold,
    x: Sequence[float],
    gradient: EuclideanGradient,
    hessian_action: EuclideanHessianAction,
) -> tuple[float, ...]:
    """Return the eigenvalues of the Riemannian Hessian in an orthonormal basis.

    The matrix ``H_ab = <b_a, Hess f(x)[b_b]>_x`` is built from
    ``manifold.riemannian_hvp`` for ``dim`` tangent vectors (dense, small
    problems only) and symmetrized before the eigenvalue solve. At a
    first-order stationary point all eigenvalues positive is the second-order
    sufficient condition for a strict local minimum; one negative eigenvalue
    excludes a minimum.

    Args:
        manifold: Manifold with ``riemannian_hvp``.
        x: Point on the manifold.
        gradient: Ambient gradient ``x -> grad f(x)``.
        hessian_action: Ambient Hessian action ``(x, v) -> Hess f(x) v``.

    Returns:
        The eigenvalues in ascending order.

    Raises:
        TypeError: If the manifold has no ``riemannian_hvp``.
        ValueError: If a callback returns the wrong length or the tangent basis
            cannot be built.

    Equation:
        [EQ-OPT-RIEM-008].

    References:
        [EQ-OPT-RIEM-008].

    """
    if not isinstance(manifold, HessianManifold):
        raise TypeError("the manifold has no riemannian_hvp")
    if hasattr(manifold, "hessian_available") and not manifold.hessian_available():
        raise TypeError("a component of the product has no riemannian_hvp")
    xv = tuple(x)
    manifold.check_point(xv)
    egrad = as_vector(gradient(xv), name="gradient")
    basis = _tangent_basis(manifold, xv)
    actions: list[Vector] = []
    for b in basis:
        ehvp = as_vector(hessian_action(xv, b), name="hessian_action")
        actions.append(manifold.riemannian_hvp(xv, b, egrad, ehvp))
    count = len(basis)
    rows = [
        [manifold.inner(xv, basis[a], actions[b]) for b in range(count)]
        for a in range(count)
    ]
    matrix: Matrix = tuple(
        tuple(0.5 * (rows[a][b] + rows[b][a]) for b in range(count))
        for a in range(count)
    )
    values, _ = symmetric_eigen(matrix)
    return tuple(values)
