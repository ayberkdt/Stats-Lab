"""Riemannian trust-region method with a Steihaug-CG tangent subproblem.

:func:`riemannian_trust_region` minimizes a smooth ``f`` over a manifold that
offers a Riemannian Hessian action
(:class:`~uncertis.numerics.optimize.manifold.embedded. HessianManifold`): every
manifold of :mod:`uncertis.numerics.optimize.manifold.embedded` whose components provide
``riemannian_hvp`` and
:class:`~uncertis.numerics.optimize.manifold.spd.SymmetricPositiveDefinite`. Each
attempt solves the tangent-space model

``min_p  <g, p>_x + 1/2 <Hess f(x)[p], p>_x   s.t.  ||p||_x <= Delta``

by :func:`uncertis.numerics.optimize.unconstrained.trust_region.steihaug_cg` (imported,
not copied), moves along the retraction ``y = R_x(p)`` and forms
``rho = (f(x) - f(y)) / m_pred`` with the model reduction
``m_pred = -(<g, p> + 1/2 <Hess[p], p>)`` [EQ-OPT-RIEM-010]. The radius rules and the
acceptance test are those of
:func:`~uncertis.numerics.optimize.unconstrained.trust_region.trust_region_newton_cg`
(Nocedal and Wright, Algorithm 4.1): ``rho < 1/4`` shrinks the radius to
``||p|| / 4``, ``rho > 3/4`` on the boundary doubles it up to ``max_radius``,
and the step is taken iff ``rho > eta``.

Steihaug-CG works in Euclidean coordinates. A manifold whose metric is the
ambient dot product (sphere, Stiefel, ``SO(3)``, Euclidean space) is used as
it is (the metric is checked at every iterate); a manifold with another
metric supplies ``to_orthonormal_frame`` and ``from_orthonormal_frame``, an
isometry from its tangent space to flat vectors with the Euclidean norm, and
the CG runs in that frame. A manifold with ``riemannian_gradient`` (SPD) uses
it; otherwise the Riemannian gradient is ``project_tangent`` of the ambient
gradient.

``escape_saddles=True`` adds a second-order test at first-order stationary
points: the Hessian is assembled in a metric-orthonormal tangent basis
(``dim`` Hessian actions, small problems only) and, if its smallest eigenvalue
is below ``-negative_curvature_tolerance``, the attempt moves a full radius
along that eigenvector (sign chosen to decrease ``f``) and the usual ratio test
decides. Without it a start at a stationary point (a saddle or a maximum) is
reported as converged at iteration zero, as every first-order test does.

:func:`check_second_order` compares ``f(R_x(t v))`` with the first- and
second-order Taylor models along the retraction.

Assumptions:
    ``gradient(x)`` returns the ambient (Euclidean) gradient and
    ``hessian_action(x, v)`` the ambient Hessian action ``D^2 f(x)[v]`` for
    the manifold's ``riemannian_hvp`` convention. The retraction need not be
    second order for convergence, but a second-order retraction (the SPD
    exponential, the sphere normalization) makes the Taylor model of order
    three at every point and not only at stationary points.

Common pitfalls:
    - ``converged`` is first-order stationarity ``||grad f||_x <= tol
      max(1, ||grad f(x_0)||)``, not a local minimum; ``escape_saddles`` tests
      negative curvature only and its absence is an estimate for the
      Hessian of one iterate, not a certificate.
    - ``max_iterations`` counts attempts, including rejected ones.
    - A product manifold with an SPD component runs: the product maps the
      gradient and the orthonormal frame block by block. A component with a
      non-ambient metric and no frame maps (a user manifold) is refused by the
      metric check of the product frame.
    - ``second_order_checked`` is ``False`` unless ``escape_saddles`` ran the
      test; a start with ``||g_0|| <= gradient_tolerance`` stops at once even
      next to a saddle.
    - On a manifold whose retraction is not second order the Hessian Taylor
      slope is 2 away from stationary points; that is the retraction, not a
      wrong Hessian (see :func:`check_second_order`).

Experimental (added in 0.29).

References:
    [EQ-OPT-RIEM-010], [REF-STEIHAUG-1983], [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    dot,
    norm,
    symmetric_eigen,
)
from uncertis.numerics.optimize._common import _EPS
from uncertis.numerics.optimize._objective_unit import UNIT_ONE, ObjectiveUnit
from uncertis.numerics.optimize.manifold.embedded import (
    _METRIC_TOLERANCE,
    HessianManifold,
    _tangent_basis,
)
from uncertis.numerics.optimize.manifold.first_order import _has_hidden_metric
from uncertis.numerics.optimize.results import OptimizationResult
from uncertis.numerics.optimize.unconstrained.trust_region import steihaug_cg

Objective = Callable[[Vector], float]
EuclideanGradient = Callable[[Vector], Sequence[float]]
EuclideanHessianAction = Callable[[Vector, Vector], Sequence[float]]

_BOUNDARY_SLACK = 1.0 - 1e-10
_ESCAPE_DIMENSION_LIMIT = 400


@dataclass(frozen=True, slots=True)
class RiemannianTrustRegionIteration:
    """One attempt of :func:`riemannian_trust_region`.

    Attributes:
        iteration: Attempt index ``k`` from 0; the last record is the stopping
            state and carries no step.
        objective: ``f(x_k)`` at the accepted iterate.
        gradient_norm: ``||grad f(x_k)||`` in the manifold metric.
        radius: Radius used for this attempt.
        step_norm: Metric norm of the trial step (0 for the stop record).
        rho: Actual over predicted reduction (``nan`` if the trial was lost, the
            predicted reduction was not resolvable or there was no step).
        predicted_reduction: Model decrease of the trial step.
        trial_objective: ``f(R_x(p))`` (``nan`` if lost or no step).
        accepted: Whether the trial was taken.
        inner_iterations: CG iterations of the subproblem (0 for an escape).
        inner_reason: Steihaug stop reason, ``"negative_curvature_escape"`` for
            a second-order escape step or ``"none"`` for the stop record.

    References:
        [EQ-OPT-RIEM-010].

    """

    iteration: int
    objective: float
    gradient_norm: float
    radius: float
    step_norm: float
    rho: float
    predicted_reduction: float
    trial_objective: float
    accepted: bool
    inner_iterations: int
    inner_reason: str


@dataclass(frozen=True, slots=True)
class RiemannianTrustRegionResult:
    """Outcome of :func:`riemannian_trust_region`.

    Attributes:
        x: Final accepted iterate (flat point).
        value: ``f(x)``.
        gradient_norm: Riemannian gradient norm at ``x`` (``nan`` after a
            non-finite gradient).
        iterations: Accepted steps.
        attempts: Trial steps (accepted plus rejected).
        converged: ``True`` only for ``stop_reason == "gradient"``.
        status: ``"converged"``, ``"max_iterations"``, ``"stagnation"`` (radius
            collapse) or ``"nonfinite"``.
        stop_reason: ``"gradient"``, ``"max_iterations"``,
            ``"radius_collapse"`` or ``"nonfinite"``.
        radius: Radius at the stop.
        history: One record per attempt plus the stopping record.
        objective_evaluations: Calls of the objective.
        gradient_evaluations: Calls of the gradient.
        hessian_actions: Calls of the ambient ``hessian_action`` (counting the
            ones of an escape test).
        inner_iterations: Total CG iterations.
        retractions: Retractions evaluated.
        retraction_failures: Trials lost to a retraction that raised or left the
            manifold.
        nonfinite_values: Trials lost to a non-finite objective value.
        negative_curvature_escapes: Escape steps tried (``escape_saddles``).
        minimum_curvature: Smallest eigenvalue of the dense tangent Hessian at
            the last point where the second-order test ran (``nan`` if no test
            ran); recorded whether or not it was negative, and not a bound for
            other points.
        second_order_checked: ``True`` if at least one second-order test ran
            (only with ``escape_saddles``). ``converged`` with
            ``second_order_checked == False`` is first-order stationarity only.
        point_residual: Constraint residual of ``x`` (drift off the manifold).
        message: Human-readable stop reason.

    References:
        [EQ-OPT-RIEM-010].

    """

    x: Vector
    value: float
    gradient_norm: float
    iterations: int
    attempts: int
    converged: bool
    status: str
    stop_reason: str
    radius: float
    history: tuple[RiemannianTrustRegionIteration, ...]
    objective_evaluations: int
    gradient_evaluations: int
    hessian_actions: int
    inner_iterations: int
    retractions: int
    retraction_failures: int
    nonfinite_values: int
    negative_curvature_escapes: int
    minimum_curvature: float
    second_order_checked: bool
    point_residual: float
    message: str

    @_equation("EQ-OPT-RIEM-010")
    def as_optimization_result(self) -> OptimizationResult:
        """Return the common :class:`OptimizationResult` view.

        Returns:
            ``OptimizationResult`` with ``evaluations`` the number of objective
            calls.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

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
class SecondOrderCheck:
    """Taylor test of a gradient and Hessian action along a retraction.

    Attributes:
        steps: The scanned ``t`` values.
        first_order_errors: ``|f(R(t v)) - f - t <g, v>|``.
        second_order_errors: ``|f(R(t v)) - f - t <g, v> - t^2 <Hess[v], v> / 2|``.
        gradient_slope: Slope of ``log2`` of the first-order errors against
            ``log2 t`` on the usable window (about 2 for a correct gradient).
        hessian_slope: The same for the second-order errors (about 3 for a
            correct Hessian and a second-order retraction or a stationary point;
            about 2 if the retraction is only first order away from stationary
            points).
        window: ``(t_min, t_max)`` of the entries used for the slopes (those
            with a second-order error above the noise floor), ``(nan, nan)`` if
            fewer than three qualify.

    References:
        [EQ-OPT-RIEM-010].

    """

    steps: tuple[float, ...]
    first_order_errors: tuple[float, ...]
    second_order_errors: tuple[float, ...]
    gradient_slope: float
    hessian_slope: float
    window: tuple[float, float]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive(value: object, name: str, *, strict: bool = True) -> float:
    """Validate a finite real, positive (``strict``) or nonnegative.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (strict and number == 0.0):
        raise ValueError(
            f"{name} must be finite and {'positive' if strict else 'nonnegative'}"
        )
    return number


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _count(value: object, name: str) -> int:
    """Validate a positive integer.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


@_equation("EQ-OPT-RIEM-010")
def _slope(points: Sequence[tuple[float, float]]) -> float:
    """Return the least-squares slope of ``log2 y`` against ``log2 t``.

    References:
        [EQ-OPT-RIEM-010]. Derived here.

    """
    logs = [(math.log2(t), math.log2(e)) for t, e in points]
    mean_t = math.fsum(a for a, _ in logs) / len(logs)
    mean_e = math.fsum(b for _, b in logs) / len(logs)
    spread = math.fsum((a - mean_t) ** 2 for a, _ in logs)
    return math.fsum((a - mean_t) * (b - mean_e) for a, b in logs) / spread


class _Geometry:
    """Frame, gradient and Hessian maps of one manifold and one problem.

    References:
        [EQ-OPT-RIEM-010]. No equation is evaluated.

    """

    @_equation("EQ-OPT-RIEM-010")
    def __init__(
        self,
        manifold: HessianManifold,
        gradient: EuclideanGradient,
        hessian_action: EuclideanHessianAction,
    ) -> None:
        """Bind the manifold and the callbacks.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        self.manifold = manifold
        self._gradient = gradient
        self._hessian = hessian_action
        self._to_frame = getattr(manifold, "to_orthonormal_frame", None)
        self._from_frame = getattr(manifold, "from_orthonormal_frame", None)
        self.framed = callable(self._to_frame) and callable(self._from_frame)
        self.gradient_calls = 0
        self.hessian_calls = 0

    @_equation("EQ-OPT-RIEM-010")
    def frame(self, x: Vector, v: Sequence[float]) -> Vector:
        """Return the Euclidean frame coordinates of the tangent vector ``v``.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        if self._to_frame is not None and self._from_frame is not None:
            return tuple(self._to_frame(x, v))
        return tuple(v)

    @_equation("EQ-OPT-RIEM-010")
    def unframe(self, x: Vector, w: Sequence[float]) -> Vector:
        """Return the tangent vector with frame coordinates ``w``.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        if self._to_frame is not None and self._from_frame is not None:
            return tuple(self._from_frame(x, w))
        return tuple(w)

    @_equation("EQ-OPT-RIEM-010")
    def ambient_gradient(self, x: Vector) -> Vector | None:
        """Return the counted ambient gradient, or ``None`` if not finite.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        self.gradient_calls += 1
        raw = tuple(float(c) for c in self._gradient(x))
        if len(raw) != self.manifold.ambient_size:
            raise ValueError(
                f"gradient must have length {self.manifold.ambient_size}, "
                f"got {len(raw)}"
            )
        return raw if all(math.isfinite(c) for c in raw) else None

    @_equation("EQ-OPT-RIEM-010")
    def riemannian_gradient(self, x: Vector, egrad: Vector) -> Vector:
        """Return the Riemannian gradient of the ambient gradient ``egrad``.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        mapper = getattr(self.manifold, "riemannian_gradient", None)
        if callable(mapper):
            return tuple(mapper(x, egrad))
        return tuple(self.manifold.project_tangent(x, egrad))

    @_equation("EQ-OPT-RIEM-010")
    def hessian_vector(self, x: Vector, egrad: Vector, v: Vector) -> Vector:
        """Return ``Hess f(x)[v]`` for a tangent ``v`` (one counted action).

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        self.hessian_calls += 1
        ehvp = tuple(float(c) for c in self._hessian(x, v))
        if len(ehvp) != self.manifold.ambient_size:
            raise ValueError(
                f"hessian_action must have length {self.manifold.ambient_size}, "
                f"got {len(ehvp)}"
            )
        return tuple(self.manifold.riemannian_hvp(x, v, egrad, ehvp))

    @_equation("EQ-OPT-RIEM-010")
    def check_metric(self, x: Vector, g: Vector) -> None:
        """Refuse a non-ambient metric without an orthonormal frame.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        if self.framed:
            return
        metric = self.manifold.inner(x, g, g)
        plain = dot(g, g)
        if abs(metric - plain) > _METRIC_TOLERANCE * (1.0 + plain):
            raise ValueError(
                "the manifold metric is not the ambient dot product and the "
                "manifold has no to_orthonormal_frame/from_orthonormal_frame"
            )


@_equation("EQ-OPT-RIEM-010")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
def _negative_curvature_step(
    geometry: _Geometry,
    x: Vector,
    egrad: Vector,
    g_frame: Vector,
    radius: float,
    tolerance: float,
) -> tuple[tuple[Vector, float] | None, float]:
    """Return ``(step or None, smallest eigenvalue)``; the step is ``(frame, gain)``.

    Builds the dense Hessian in a metric-orthonormal tangent basis
    (``dim`` actions), takes its smallest eigenpair and, if the eigenvalue is
    below ``-tolerance``, the step ``radius d`` with ``d`` the unit eigenvector
    signed to make ``<g, d> <= 0`` (the largest frame coordinate positive when
    ``<g, d> = 0``) and its predicted reduction. The smallest eigenvalue is
    returned in every case.

    References:
        [EQ-OPT-RIEM-010], [REF-GOLUB-VANLOAN-2013, Section 8.5].

    """
    manifold = geometry.manifold
    basis = _tangent_basis(manifold, x)
    images = [geometry.hessian_vector(x, egrad, b) for b in basis]
    count = len(basis)
    rows = [
        [manifold.inner(x, basis[a], images[b]) for b in range(count)]
        for a in range(count)
    ]
    matrix: Matrix = tuple(
        tuple(0.5 * (rows[a][b] + rows[b][a]) for b in range(count))
        for a in range(count)
    )
    values, vectors = symmetric_eigen(matrix)
    smallest = values[0]
    if not smallest < -tolerance:
        return None, smallest
    direction_ambient = tuple(
        math.fsum(vectors[a][0] * basis[a][i] for a in range(count))
        for i in range(manifold.ambient_size)
    )
    d = geometry.frame(x, direction_ambient)
    d = tuple(c / norm(d) for c in d)
    slope = dot(g_frame, d)
    if slope > 0.0 or (slope == 0.0 and _leading_sign(d) < 0.0):
        d = tuple(-c for c in d)
        slope = -slope
    step = tuple(radius * c for c in d)
    predicted = -(radius * slope + 0.5 * radius * radius * smallest)
    return (step, predicted), smallest


@_equation("EQ-OPT-RIEM-010")
def _leading_sign(d: Sequence[float]) -> float:
    """Return the sign of the entry of ``d`` with the largest magnitude.

    References:
        [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

    """
    biggest = max(d, key=abs)
    return 1.0 if biggest >= 0.0 else -1.0


@_equation("EQ-OPT-RIEM-010")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 7.1, Algorithm 7.2; Chapter 4, Algorithm 4.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives truncated CG and radius updates as Euclidean background. The "
        "implementation adds a Riemannian Hessian and retraction."
    ),
)
@_source("REF-STEIHAUG-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.riemannian_trust_region",
    operation="numerics.manifold.riemannian_optimization",
)
def riemannian_trust_region(
    manifold: HessianManifold,
    objective: Objective,
    gradient: EuclideanGradient,
    hessian_action: EuclideanHessianAction,
    initial: Sequence[float],
    *,
    radius: float = 1.0,
    max_radius: float = 1e3,
    eta: float = 0.1,
    gradient_tolerance: float = 1e-8,
    max_iterations: int = 200,
    inner_tolerance: float = 0.5,
    inner_max_iterations: int | None = None,
    minimum_radius: float = 1e-14,
    escape_saddles: bool = False,
    negative_curvature_tolerance: float = 1e-8,
) -> RiemannianTrustRegionResult:
    """Minimize ``f`` over a manifold by a Riemannian trust-region Newton-CG method.

    Per attempt: the Riemannian gradient ``g`` (``riemannian_gradient`` if the
    manifold has it, else ``project_tangent``), the model
    ``<g, p> + <Hess[p], p> / 2`` on ``||p||_x <= Delta`` solved by
    :func:`~uncertis.numerics.optimize.unconstrained.trust_region.steihaug_cg` with the
    inexact-Newton tolerance ``min(inner_tolerance, sqrt(||g||)) ||g||``
    [EQ-OPT-RIEM-010], the retraction ``y = R_x(p)`` and the ratio
    ``rho = (f(x) - f(y)) / m_pred``. A retraction that raises, a trial that
    leaves the manifold (``check_point`` raises) or a non-finite ``f(y)``
    rejects the step and shrinks the radius to ``||p|| / 4``. If the predicted
    reduction is below ``16 eps |f|`` the ratio is unresolved: the step is
    taken iff ``f`` did not increase by more than that floor. Stops, in this
    order: ``"gradient"`` (``||g||_x <= gradient_tolerance max(1, ||g_0||)``;
    with ``escape_saddles`` only if no negative curvature is found),
    ``"max_iterations"`` (attempts), ``"radius_collapse"`` (``Delta <=
    minimum_radius``), ``"nonfinite"`` (non-finite gradient or Hessian action
    at an accepted point).

    Args:
        manifold: A manifold with ``riemannian_hvp`` (and, for a metric that
            is not the ambient dot product, the orthonormal frame maps).
        objective: ``f(x)``; may be non-finite at trial points.
        gradient: ``x -> ambient gradient``.
        hessian_action: ``(x, v) -> ambient Hessian action D^2 f(x)[v]``.
        initial: Start point on the manifold; ``f`` and the gradient must be
            finite there.
        radius: Initial radius ``> 0`` (a metric length).
        max_radius: Largest radius ``>= radius``.
        eta: Acceptance threshold in ``[0, 1/4)``.
        gradient_tolerance: Relative gradient tolerance ``>= 0``.
        max_iterations: Cap on attempts.
        inner_tolerance: Forcing cap ``> 0``.
        inner_max_iterations: CG cap per attempt (default the frame length).
        minimum_radius: Radius floor ``> 0``.
        escape_saddles: Run the dense negative-curvature test at first-order
            stationary points (small manifolds only, ``ambient_size <= 400``).
        negative_curvature_tolerance: Eigenvalue threshold ``>= 0`` of that
            test.

    Returns:
        :class:`RiemannianTrustRegionResult`.

    Raises:
        TypeError: If an argument has the wrong type or the manifold has no
            Hessian action.
        ValueError: If an option is out of range, ``escape_saddles`` is set on
            a manifold with ``ambient_size > 400``, the manifold is a product
            with an SPD (non-ambient metric) component, ``initial`` is not a
            point, ``f`` or the gradient is not finite there, or the metric
            needs a frame the manifold does not provide.

    References:
        [EQ-OPT-RIEM-010], [REF-STEIHAUG-1983], [REF-NOCEDAL-WRIGHT-2006].

    """
    if not isinstance(manifold, HessianManifold):
        raise TypeError("the manifold has no riemannian_hvp")
    if hasattr(manifold, "hessian_available") and not manifold.hessian_available():
        raise TypeError("a component of the product has no riemannian_hvp")
    for name, fn in (
        ("objective", objective),
        ("gradient", gradient),
        ("hessian_action", hessian_action),
    ):
        if not callable(fn):
            raise TypeError(f"{name} must be callable")
    delta = _positive(radius, "radius")
    delta_max = _positive(max_radius, "max_radius")
    if delta > delta_max:
        raise ValueError("radius must not exceed max_radius")
    accept = _positive(eta, "eta", strict=False)
    if accept >= 0.25:
        raise ValueError("eta must lie in [0, 1/4)")
    gtol = _positive(gradient_tolerance, "gradient_tolerance", strict=False)
    cap = _count(max_iterations, "max_iterations")
    cg_cap = _positive(inner_tolerance, "inner_tolerance")
    inner_limit = (
        None
        if inner_max_iterations is None
        else _count(inner_max_iterations, "inner_max_iterations")
    )
    floor_radius = _positive(minimum_radius, "minimum_radius")
    curvature_tol = _positive(
        negative_curvature_tolerance, "negative_curvature_tolerance", strict=False
    )
    if escape_saddles and manifold.ambient_size > _ESCAPE_DIMENSION_LIMIT:
        raise ValueError(
            f"escape_saddles is limited to ambient_size <= {_ESCAPE_DIMENSION_LIMIT}"
        )
    if _has_hidden_metric(manifold):
        raise ValueError(
            "a component of the product has a metric that is not the ambient dot "
            "product (SymmetricPositiveDefinite); a product has no orthonormal "
            "frame, so the trust region cannot use it"
        )
    x = as_vector(initial, name="initial")
    manifold.check_point(x)

    unit = UNIT_ONE
    counts = {
        "objective": 0,
        "inner": 0,
        "retractions": 0,
        "retraction_failures": 0,
        "nonfinite": 0,
        "escapes": 0,
    }

    def evaluate(point: Vector) -> float:
        """Return the counted objective value (possibly non-finite).

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        counts["objective"] += 1
        value = objective(point)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("objective must return a real number")
        return unit.scaled(float(value))

    def gradient_in_unit(point: Vector) -> Vector:
        """Return the ambient gradient in the unit of the run.

        References:
            [EQ-OPT-UNIT-001].

        """
        return unit.scaled_vector(gradient(point))

    def hessian_in_unit(point: Vector, vector: Vector) -> Vector:
        """Return the ambient Hessian action in the unit of the run.

        References:
            [EQ-OPT-UNIT-001].

        """
        return unit.scaled_vector(hessian_action(point, vector))

    geometry = _Geometry(manifold, gradient_in_unit, hessian_in_unit)

    def state_at(point: Vector) -> tuple[Vector, Vector, float] | None:
        """Return ``(ambient gradient, frame gradient, norm)`` or ``None``.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        egrad = geometry.ambient_gradient(point)
        if egrad is None:
            return None
        tangent = geometry.riemannian_gradient(point, egrad)
        geometry.check_metric(point, tangent)
        frame = geometry.frame(point, tangent)
        length = norm(frame)
        if not math.isfinite(length):
            return None
        return egrad, frame, length

    f = evaluate(x)
    if not math.isfinite(f):
        raise ValueError("objective is not finite at the initial point")
    state = state_at(x)
    if state is None:
        raise ValueError("gradient is not finite at the initial point")
    egrad, g, gnorm = state
    unit = ObjectiveUnit.at_start(f, geometry.unframe(x, g), x)
    f, gnorm = unit.scaled(f), unit.scaled(gnorm)
    egrad, g = unit.scaled_vector(egrad), unit.scaled_vector(g)
    g0 = gnorm
    history: list[RiemannianTrustRegionIteration] = []
    accepted = 0
    attempts = 0
    reason = "max_iterations"
    minimum_curvature = math.nan
    second_order_checked = False
    while True:
        gnorm = norm(g)
        stop: str | None = None
        escape: tuple[Vector, float] | None = None
        if gnorm <= gtol * max(1.0, g0):
            if escape_saddles:
                escape, minimum_curvature = _negative_curvature_step(
                    geometry, x, egrad, g, delta, curvature_tol
                )
                second_order_checked = True
            if escape is None:
                stop = "gradient"
        if stop is None:
            if attempts >= cap:
                stop = "max_iterations"
            elif delta <= floor_radius:
                stalled = gnorm <= unit.stall_tolerance(gtol)
                stop = "gradient" if stalled else "radius_collapse"
        if stop is not None:
            history.append(
                RiemannianTrustRegionIteration(
                    attempts,
                    f,
                    gnorm,
                    delta,
                    0.0,
                    math.nan,
                    0.0,
                    math.nan,
                    False,
                    0,
                    "none",
                )
            )
            reason = stop
            break
        point = x
        point_egrad = egrad

        def action(
            w: Vector, _point: Vector = point, _egrad: Vector = point_egrad
        ) -> Sequence[float]:
            """Apply the frame Hessian at the current iterate (counted).

            References:
                [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

            """
            v = geometry.unframe(_point, w)
            return geometry.frame(_point, geometry.hessian_vector(_point, _egrad, v))

        if escape is not None:
            counts["escapes"] += 1
            step_frame, pred = escape
            inner_iterations = 0
            inner_reason = "negative_curvature_escape"
        else:
            tol_k = min(cg_cap, math.sqrt(gnorm)) * gnorm
            sub = steihaug_cg(
                g, action, delta, tolerance=tol_k, max_iterations=inner_limit
            )
            counts["inner"] += sub.iterations
            inner_iterations = sub.iterations
            inner_reason = sub.reason
            if sub.reason == "nonfinite":
                history.append(
                    RiemannianTrustRegionIteration(
                        attempts,
                        f,
                        gnorm,
                        delta,
                        0.0,
                        math.nan,
                        0.0,
                        math.nan,
                        False,
                        sub.iterations,
                        sub.reason,
                    )
                )
                reason = "nonfinite"
                break
            step_frame, pred = sub.step, sub.predicted_reduction
        pnorm = norm(step_frame)
        trial: Vector | None
        try:
            counts["retractions"] += 1
            trial = tuple(manifold.retract(x, geometry.unframe(x, step_frame)))
            manifold.check_point(trial, tolerance=math.inf)
        except ValueError:
            counts["retraction_failures"] += 1
            trial = None
        rho = math.nan
        take = False
        shrink = False
        grow = False
        f_record = math.nan
        if trial is None:
            shrink = True
        else:
            f_trial = evaluate(trial)
            if not math.isfinite(f_trial):
                counts["nonfinite"] += 1
                shrink = True
            else:
                f_record = f_trial
                actual = f - f_trial
                floor = 16.0 * _EPS * abs(f)
                if pred > floor:
                    rho = actual / pred
                    take = rho > accept
                    shrink = rho < 0.25
                    grow = rho > 0.75 and pnorm >= _BOUNDARY_SLACK * delta
                else:
                    take = actual >= -floor and pnorm > 0.0
                    shrink = not take
        history.append(
            RiemannianTrustRegionIteration(
                attempts,
                f,
                gnorm,
                delta,
                pnorm,
                rho,
                pred,
                f_record,
                take,
                inner_iterations,
                inner_reason,
            )
        )
        attempts += 1
        if shrink:
            delta = 0.25 * pnorm if pnorm > 0.0 else 0.25 * delta
        elif grow:
            delta = min(2.0 * delta, delta_max)
        if take and trial is not None:
            new_state = state_at(trial)
            x, f = trial, f_record
            accepted += 1
            if new_state is None:
                gnorm = math.nan
                reason = "nonfinite"
                break
            egrad, g, gnorm = new_state
    status = {
        "gradient": "converged",
        "max_iterations": "max_iterations",
        "radius_collapse": "stagnation",
        "nonfinite": "nonfinite",
    }[reason]
    message = {
        "gradient": "first-order stationary point (gradient norm tolerance met)",
        "max_iterations": "attempt limit reached",
        "radius_collapse": "trust radius fell below the minimum radius",
        "nonfinite": "non-finite gradient or Hessian action",
    }[reason]
    return RiemannianTrustRegionResult(
        x=x,
        value=unit.physical(f),
        gradient_norm=unit.physical(gnorm),
        iterations=accepted,
        attempts=attempts,
        converged=reason == "gradient",
        status=status,
        stop_reason=reason,
        radius=delta,
        history=tuple(
            replace(
                record,
                objective=unit.physical(record.objective),
                gradient_norm=unit.physical(record.gradient_norm),
                predicted_reduction=unit.physical(record.predicted_reduction),
                trial_objective=unit.physical(record.trial_objective),
            )
            for record in history
        ),
        objective_evaluations=counts["objective"],
        gradient_evaluations=geometry.gradient_calls,
        hessian_actions=geometry.hessian_calls,
        inner_iterations=counts["inner"],
        retractions=counts["retractions"],
        retraction_failures=counts["retraction_failures"],
        nonfinite_values=counts["nonfinite"],
        negative_curvature_escapes=counts["escapes"],
        minimum_curvature=unit.physical(minimum_curvature),
        second_order_checked=second_order_checked,
        point_residual=manifold.check_point(x, tolerance=math.inf),
        message=unit.note(message),
    )


@_equation("EQ-OPT-RIEM-010")
@_scientific_method(
    "uncertis.check_second_order", operation="numerics.manifold.taylor_check"
)
def check_second_order(
    manifold: HessianManifold,
    objective: Objective,
    gradient: EuclideanGradient,
    hessian_action: EuclideanHessianAction,
    x: Sequence[float],
    v: Sequence[float],
    *,
    exponents: Sequence[int] = tuple(range(2, 9)),
) -> SecondOrderCheck:
    """Compare ``f(R_x(t v))`` with its first- and second-order Taylor models.

    With the Riemannian gradient ``g`` and Hessian action ``Hess``,
    ``f(R_x(t v)) = f + t <g, v> + t^2/2 <Hess[v], v> + O(t^3)`` holds when
    the retraction is second order at ``x`` (the curve has zero covariant
    acceleration) or ``g = 0``; for a first-order retraction the ``t^2`` term
    has an extra ``<g, a>`` with ``a`` the covariant acceleration of the curve
    and the second-order error falls like ``t^2`` (slope 2) [EQ-OPT-RIEM-010].
    The slopes are least-squares slopes of ``log2 error`` against ``log2 t``
    over the entries whose second-order error is above ``64 eps (1 + |f|)``.

    Args:
        manifold: Manifold with ``riemannian_hvp``.
        objective: ``f(x)``.
        gradient: Ambient gradient.
        hessian_action: Ambient Hessian action.
        x: Point on the manifold.
        v: Nonzero tangent vector.
        exponents: The ``j`` of ``t = 2^-j`` (at least three).

    Returns:
        :class:`SecondOrderCheck`; slopes and window are ``nan`` if fewer than
        three entries are above the noise floor.

    Raises:
        TypeError: If the manifold has no Hessian action.
        ValueError: If ``x`` or ``v`` is invalid, the gradient is not finite or
            fewer than three exponents are given.

    References:
        [EQ-OPT-RIEM-010].

    """
    if not isinstance(manifold, HessianManifold):
        raise TypeError("the manifold has no riemannian_hvp")
    xv = as_vector(x, name="x")
    vv = as_vector(v, name="v")
    manifold.check_point(xv)
    manifold.check_tangent(xv, vv)
    js = tuple(exponents)
    if len(js) < 3:
        raise ValueError("exponents needs at least three entries")
    geometry = _Geometry(manifold, gradient, hessian_action)
    egrad = geometry.ambient_gradient(xv)
    if egrad is None:
        raise ValueError("the gradient is not finite at x")
    g = geometry.riemannian_gradient(xv, egrad)
    slope = manifold.inner(xv, g, vv)
    curvature = manifold.inner(xv, geometry.hessian_vector(xv, egrad, vv), vv)
    f0 = float(objective(xv))
    steps: list[float] = []
    first: list[float] = []
    second: list[float] = []
    for j in js:
        t = 2.0**-j
        value = float(objective(tuple(manifold.retract(xv, tuple(t * c for c in vv)))))
        linear = f0 + t * slope
        steps.append(t)
        first.append(abs(value - linear))
        second.append(abs(value - linear - 0.5 * t * t * curvature))
    floor = 64.0 * _EPS * (1.0 + abs(f0))
    usable = [i for i, e in enumerate(second) if e > floor and first[i] > floor]
    if len(usable) < 3:
        return SecondOrderCheck(
            tuple(steps),
            tuple(first),
            tuple(second),
            math.nan,
            math.nan,
            (math.nan, math.nan),
        )
    return SecondOrderCheck(
        tuple(steps),
        tuple(first),
        tuple(second),
        _slope([(steps[i], first[i]) for i in usable]),
        _slope([(steps[i], second[i]) for i in usable]),
        (steps[usable[-1]], steps[usable[0]]),
    )
