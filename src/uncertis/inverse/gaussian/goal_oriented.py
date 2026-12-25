"""Gauss-Newton Hessian operator and goal-oriented posterior variance, matrix-free.

For Gaussian data ``y = G(m) + eps``, ``eps ~ N(0, Gamma)``, and a Gaussian
prior ``m ~ N(m0, C0)``, the Gauss-Newton Hessian of the negative log
posterior at a point with Jacobian ``J = G'(m)`` is
``H = J' Gamma^-1 J + C0^-1`` [EQ-INV-GOAL-001]. :class:`GaussNewtonOperator`
applies ``H`` from products with ``J`` and ``J'``, one solve with the noise
covariance and one solve (or precision product) with the prior; no ``n x n``
array and no dense ``J`` is formed, and no covariance is inverted. ``H`` is
symmetric by construction and positive definite when the prior is
(``J' Gamma^-1 J`` is positive semidefinite and ``C0^-1`` is positive
definite).

For a linear goal ``q = c'm`` the posterior variance is ``c' H^-1 c``
[EQ-INV-GOAL-001]. It is exact for a linear forward model and a Gaussian
prior. For a nonlinear ``G`` it is the Gauss-Newton Laplace approximation at
the linearization point; the result carries a ``label`` that says which of the
two statements holds, selected by the caller with ``forward_model``.
:func:`goal_posterior_covariance` offers two routes.

- ``method="cg"`` or ``"minres"``: one Krylov solve of ``H x = c``. The
  residual ``r = c - H x`` is recomputed from the returned iterate (one more
  product with ``H``). For every ``x`` the exact identity
  ``c'H^-1 c = c'x + x'r + r'H^-1 r`` holds, and since ``J' Gamma^-1 J`` is
  positive semidefinite, ``H >= C0^-1`` and
  ``0 <= r'H^-1 r <= min(r'C0 r, ||r||^2/ell)`` for any ``ell <= lambda_min(H)``
  [EQ-INV-GOAL-002]. The result reports ``variance = c'x + x'r`` and the
  one-sided interval ``[variance, variance + q]``, ``q`` the minimum of the
  available parts: ``r'C0 r`` needs only an application of the prior
  covariance (any library covariance, dense included), ``||r||^2/ell`` needs
  a lower eigenvalue bound (automatic for a diagonal prior, ``1/max C0_ii``
  with a few ulps of safety, or supplied by the caller). The bounds assume
  that ``Gamma`` is symmetric positive definite (guaranteed only for the
  library covariance classes) and that ``rmatvec`` of the Jacobian is the
  adjoint of ``matvec`` (check with :func:`~uncertis.numerics.linalg.adjoint_test`; a
  non-symmetric ``H`` is refused by a probe in both Krylov routes); they hold
  in exact arithmetic of the final residual evaluation, whose rounding is not
  bounded. The basis label of the result says which assumptions apply.
- ``method="low_rank"``: the leading eigenpairs of the prior-preconditioned
  data-misfit Hessian ``K'K`` (``K = Gamma^-1/2 J C0^1/2``) by Lanczos
  (:func:`~uncertis.inverse.low_rank_posterior`) and the truncated variance
  ``c' C0 c - sum_k lambda_k/(1+lambda_k) (v_k' C0^1/2 c)^2``
  [EQ-INV-LG-007]. For exact leading eigenpairs the result exceeds the exact
  variance by at most ``lambda_r/(1+lambda_r) ||(I - V V') C0^1/2 c||^2``
  [EQ-INV-LG-011]. This bound is reported but is not certified: it needs the
  retained pairs to be the leading eigenpairs of ``K'K``, which small
  eigenpair residuals do not establish. Only products with ``J``, ``J'`` and
  the factors are used.

Counts of products with ``J`` and ``J'`` are reported separately, and of
applications of ``H``.

Relation to existing code. :mod:`uncertis.inverse.nonlinear.gauss_newton` is a
nonlinear least-squares SOLVER (it minimizes a penalized misfit with a line
search and a regularization schedule) and is not used here: this module only
builds the Hessian operator at a given linearization and asks one linear
question of its inverse. :mod:`uncertis.inverse.gaussian.qoi_covariance` computes the
same goal covariance in prior-whitened coordinates (CG on ``I + K'K``, which
needs a prior factor; it recomputes the true residual and states an entry
bound of ``10 tol sqrt(C0_ii C0_jj)``) and also gives cross covariances of
several goals. The operator route here works with the parameter-space ``H``
directly, accepts a prior given only through a precision, and reports a
quadratic residual bound. The low-rank route calls the existing
:func:`~uncertis.inverse.low_rank_posterior` and
:func:`~uncertis.inverse.qoi_low_rank_covariance` and adds only the accounting
of Jacobian products. The covariances are used through ``solve``/``apply``
(duck typing); :class:`~uncertis.core.observation_protocols.CovarianceLike`
is not required because its ``to_dense`` would invite densification. A goal
matrix ``C H^-1 C'`` is not implemented here (use ``qoi_posterior_covariance``).

Experimental (unreleased; ADR-0424).

References:
    [EQ-INV-GOAL-001], [EQ-INV-GOAL-002], [EQ-INV-GOAL-003],
    [REF-BUI-THANH-ETAL-2013], [REF-SPANTINI-ETAL-2015],
    [REF-KAIPIO-SOMERSALO-2007], [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import euclidean_norm as _euclidean_norm
from uncertis.core.random_streams import RandomStream, check_seed
from uncertis.inverse.gaussian.linear import low_rank_posterior
from uncertis.inverse.gaussian.qoi_covariance import qoi_low_rank_covariance
from uncertis.numerics.linalg import (
    BlockDiagonalCovariance,
    CountingOperator,
    DenseCovariance,
    DiagonalCovariance,
    DiagonalOperator,
    LinearOperator,
    OperatorBase,
    OperatorCounts,
    Vector,
    as_vector,
    check_operator_symmetry,
    conjugate_gradient,
    minres,
    require_operator,
)

ForwardModelKind = Literal["linear", "linearized"]
GoalMethod = Literal["cg", "minres", "low_rank"]

LABEL_LINEAR = "exact_linear_gaussian"
LABEL_LINEARIZED = "gauss_newton_laplace_approximation"

_FACTOR_TYPES = (DiagonalCovariance, DenseCovariance, BlockDiagonalCovariance)


@_equation("EQ-INV-GOAL-002")
def _norm(vector: Sequence[float]) -> float:
    """Return the Euclidean norm.

    References:
        [EQ-INV-GOAL-002].

    """
    return _euclidean_norm(vector)


@_equation("EQ-INV-GOAL-001")
def _has_solve(value: object) -> bool:
    """Return whether ``value`` offers ``dimension`` and ``solve``.

    References:
        [EQ-INV-GOAL-001].

    """
    return hasattr(value, "solve") and hasattr(value, "dimension")


class GaussNewtonOperator(OperatorBase):
    """The operator ``H v = J' Gamma^-1 (J v) + C0^-1 v`` from Jacobian products.

    ``H`` is square of order ``n`` (the number of parameters) and symmetric, so
    ``rmatvec`` equals ``matvec``. The Jacobian ``J`` (``m x n``) is used only
    through ``matvec`` and ``rmatvec`` of a counting wrapper; the noise
    covariance ``Gamma`` and the prior covariance ``C0`` are used only through
    ``solve`` (never inverted or densified). Alternatively the prior is given
    by its precision operator ``C0^-1``.

    Attributes:
        jacobian: The Jacobian operator as given.
        noise: Noise covariance (an object with ``dimension`` and ``solve``).
        prior: Prior covariance (an object with ``dimension`` and ``solve``),
            or ``None`` when ``prior_precision`` is given.
        prior_precision: Prior precision operator, or ``None``.
        forward_model: ``"linear"`` (``J`` is the exact derivative of a linear
            forward map: ``H^-1`` is the exact posterior covariance) or
            ``"linearized"`` (Gauss-Newton Laplace approximation).

    References:
        [EQ-INV-GOAL-001], [REF-BUI-THANH-ETAL-2013],
        [REF-KAIPIO-SOMERSALO-2007].

    """

    __slots__ = (
        "jacobian",
        "noise",
        "prior",
        "prior_precision",
        "forward_model",
        "_counted",
        "_applications",
    )

    @_equation("EQ-INV-GOAL-001")
    def __init__(
        self,
        jacobian: LinearOperator,
        *,
        noise: object,
        prior: object | None = None,
        prior_precision: LinearOperator | None = None,
        forward_model: ForwardModelKind = "linearized",
    ) -> None:
        """Validate the pieces and set the counters to zero.

        Args:
            jacobian: ``J`` (``m x n``).
            noise: Covariance of the data noise (dimension ``m``) with a
                ``solve`` method, for example a
                :class:`~uncertis.numerics.linalg.DiagonalCovariance`.
            prior: Prior covariance (dimension ``n``) with a ``solve`` method.
            prior_precision: Symmetric positive definite ``n x n`` operator
                ``C0^-1``; give exactly one of ``prior`` and
                ``prior_precision``.
            forward_model: ``"linear"`` or ``"linearized"`` (default; the
                safe label).

        Raises:
            TypeError: If a piece has the wrong type.
            ValueError: If exactly one prior description is not given, a
                dimension disagrees or ``forward_model`` is unknown.

        References:
            [EQ-INV-GOAL-001].

        """
        base = require_operator(jacobian, name="jacobian")
        rows, columns = base.shape
        if rows < 1 or columns < 1:
            raise ValueError("jacobian must have positive dimensions")
        if forward_model not in ("linear", "linearized"):
            raise ValueError("forward_model must be 'linear' or 'linearized'")
        if not _has_solve(noise):
            raise TypeError("noise must be a covariance with dimension and solve")
        if noise.dimension != rows:  # type: ignore[attr-defined]
            raise ValueError(
                f"noise has dimension {noise.dimension}, "  # type: ignore[attr-defined]
                f"expected {rows}"
            )
        if (prior is None) == (prior_precision is None):
            raise ValueError("give exactly one of prior and prior_precision")
        checked_precision: LinearOperator | None = None
        if prior is not None:
            if not _has_solve(prior):
                raise TypeError("prior must be a covariance with dimension and solve")
            if prior.dimension != columns:  # type: ignore[attr-defined]
                raise ValueError(
                    f"prior has dimension {prior.dimension}, "  # type: ignore[attr-defined]
                    f"expected {columns}"
                )
        else:
            checked_precision = require_operator(
                prior_precision, name="prior_precision"
            )
            if checked_precision.shape != (columns, columns):
                raise ValueError("prior_precision must be n x n")
        super().__init__(columns, columns, name="Gauss-Newton Hessian")
        self.jacobian = base
        self.noise = noise
        self.prior = prior
        self.prior_precision = checked_precision
        self.forward_model = forward_model
        self._counted = CountingOperator(base)
        self._applications = 0

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def counted_jacobian(self) -> CountingOperator:
        """Return the counting wrapper of ``J`` used by every application.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No equation is
            evaluated.

        """
        return self._counted

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def jacobian_counts(self) -> OperatorCounts:
        """Return the numbers of products with ``J`` (forward) and ``J'``.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No equation is
            evaluated.

        """
        return self._counted.counts

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def applications(self) -> int:
        """Return the number of applications of ``H`` so far.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No equation is
            evaluated.

        """
        return self._applications

    @property
    @_equation("EQ-INV-GOAL-001")
    def label(self) -> str:
        """Return what ``H^-1`` means: exact or the Laplace approximation.

        References:
            [EQ-INV-GOAL-001]. No further equation is evaluated.

        """
        return LABEL_LINEAR if self.forward_model == "linear" else LABEL_LINEARIZED

    @property
    @_equation("EQ-INV-GOAL-002")
    def library_covariances(self) -> bool:
        """Return whether the noise is one of the library covariance classes.

        Only then is ``Gamma`` known to be symmetric positive definite, which
        the bounds of :func:`goal_posterior_covariance` need
        (``J' Gamma^-1 J`` positive semidefinite). A foreign object with
        ``solve`` is accepted by the operator but never granted a bound
        without the caller's own lower bound.

        References:
            [EQ-INV-GOAL-002]. No further equation is evaluated.

        """
        return isinstance(self.noise, _FACTOR_TYPES)

    @_equation("EQ-INV-GOAL-002")
    @_scientific_method(
        "uncertis.gauss_newton_operator.smallest_eigenvalue_lower_bound",
        operation="inverse.goal_oriented.hessian_eigenvalue_bound",
    )
    def smallest_eigenvalue_lower_bound(self) -> float | None:
        """Return a guaranteed lower bound of ``lambda_min(H)``, or ``None``.

        ``J' Gamma^-1 J`` is positive semidefinite when ``Gamma`` is symmetric
        positive definite and ``J'`` is the adjoint of ``J``, so
        ``lambda_min(H) >= lambda_min(C0^-1)``. The bound is returned only for
        library noise covariances and for a diagonal prior covariance
        (``1 / max_i C0_ii``) or a diagonal prior precision (its smallest
        entry); it is shrunk by a few units in the last place, because the
        stored values are rounded (``DiagonalCovariance`` keeps standard
        deviations, whose squares can differ from the variances by one ulp).
        Otherwise ``None`` is returned.

        Returns:
            The bound, or ``None``.

        References:
            [EQ-INV-GOAL-002].

        """
        if not self.library_covariances:
            return None
        margin = 1.0 + 2.0**-50
        if isinstance(self.prior, DiagonalCovariance):
            largest = max(s * s for s in self.prior.standard_deviations)
            return 1.0 / (largest * margin)
        if isinstance(self.prior_precision, DiagonalOperator):
            smallest = min(self.prior_precision.diagonal)
            return smallest / margin if smallest > 0.0 else None
        return None

    @_equation("EQ-INV-GOAL-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``J'(Gamma^-1 (J v)) + C0^-1 v``.

        References:
            [EQ-INV-GOAL-001].

        """
        self._applications += 1
        misfit = self.noise.solve(self._counted.matvec(vector))  # type: ignore[attr-defined]
        data_term = self._counted.rmatvec(tuple(misfit))
        if self.prior is not None:
            prior_term = self.prior.solve(vector)  # type: ignore[attr-defined]
        else:
            assert self.prior_precision is not None
            prior_term = self.prior_precision.matvec(vector)
        return tuple(a + b for a, b in zip(data_term, prior_term, strict=True))

    @_equation("EQ-INV-GOAL-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``H v`` (``H`` is symmetric).

        References:
            [EQ-INV-GOAL-001].

        """
        return self._forward(vector)


@dataclass(frozen=True, slots=True)
class GoalPosteriorResult:
    """Posterior variance of a linear goal ``c'm`` with its accounting.

    Attributes:
        variance: The estimate of ``c' H^-1 c``. Krylov routes: ``c'x + x'r``
            with ``r = c - H x`` recomputed, the lower end of the interval
            ``[variance, variance + error_bound]`` that contains the exact
            value. Low-rank route: an upper estimate of the exact value for
            exact leading eigenpairs.
        method: ``"cg"``, ``"minres"`` or ``"low_rank"``.
        label: ``"exact_linear_gaussian"`` or
            ``"gauss_newton_laplace_approximation"``: whether ``H^-1`` is the
            exact posterior covariance or its Laplace approximation.
        status: ``"converged"``, ``"max_iterations"``, ``"breakdown"``,
            ``"stagnation"``, ``"singular"``, ``"cancelled"``,
            ``"nonfinite"`` or ``"unsupported"``. Anything but
            ``"converged"`` means the stated tolerance was not met.
        converged: ``status == "converged"``.
        stop_reason: Stop reason of the Krylov solver (``"eigenpairs"`` or
            ``"eigenpair_residual"`` for the low-rank route).
        iterations: Krylov iterations; for the low-rank route the Lanczos steps
            actually performed (fewer than requested when an invariant
            subspace was found).
        tolerance: The requested relative residual tolerance (Krylov routes)
            or relative eigenpair residual tolerance (low-rank route).
        relative_residual: ``||c - H x|| / ||c||`` recomputed from the
            returned iterate (``nan`` for the low-rank route).
        error_bound: Krylov routes: the width ``q`` of the one-sided interval,
            ``q = min(r'C0 r, ||r||^2/ell)`` over the parts that are available
            (EQ-INV-GOAL-002); ``nan`` if neither is. Low-rank route: the
            truncation bound of the excess, valid only for exact leading
            eigenpairs.
        error_bound_basis: ``"residual_library_covariance"`` (the bound rests
            on library covariance classes: symmetric positive definite ``Gamma`` and
            ``C0``, and on ``rmatvec`` of the Jacobian being its adjoint, which is not
            checked; see :func:`~uncertis.numerics.linalg.adjoint_test`),
            ``"residual_caller_ell"`` (a caller-supplied ``ell`` entered the
            minimum: the bound is only as good as that claim),
            ``"unavailable"`` or ``"truncation_exact_pairs_assumed"`` (low-rank,
            not certified). Rounding of the residual evaluation is not
            bounded in any case.
        prior_variance: ``c' C0 c`` when the prior covariance can be applied,
            else ``nan``.
        solution: ``x`` with ``H x = c`` (empty for the low-rank route).
        rank: Retained eigenpairs (0 for the Krylov routes).
        smallest_retained_eigenvalue: ``lambda_rank`` (``nan`` for the Krylov
            routes).
        max_eigenpair_residual: Largest eigenpair residual of the retained
            pairs (``nan`` for the Krylov routes).
        jacobian_counts: Products with ``J`` and ``J'`` spent by this call.
            Krylov routes: the symmetry probe of the operator (two products)
            and the residual recomputation are included. Low-rank route: one
            product with each of ``J`` and ``J'`` is spent on the unused
            posterior mean of the zero data, so the counts are the Lanczos
            steps plus one.
        hessian_applications: Applications of ``H`` spent by this call.
        raw_estimate: ``c'x``, the plain inner product of the goal and the
            returned iterate (Krylov routes; equals ``variance`` for the
            low-rank route).
        requested_rank: The requested ``rank`` (0 for the Krylov routes).
        rank_reduced: ``True`` if fewer eigenpairs than requested were
            retained, because Lanczos found an invariant subspace; the
            remaining spectrum within the Krylov space is then zero.

    References:
        [EQ-INV-GOAL-001], [EQ-INV-GOAL-002], [EQ-INV-GOAL-003].

    """

    variance: float
    method: str
    label: str
    status: str
    converged: bool
    stop_reason: str
    iterations: int
    tolerance: float
    relative_residual: float
    error_bound: float
    error_bound_basis: str
    prior_variance: float
    solution: Vector
    rank: int
    smallest_retained_eigenvalue: float
    max_eigenpair_residual: float
    jacobian_counts: OperatorCounts
    hessian_applications: int
    raw_estimate: float
    requested_rank: int
    rank_reduced: bool

    @property
    @_equation("EQ-INV-GOAL-002")
    @_equation("EQ-INV-GOAL-003")
    def interval(self) -> tuple[float, float]:
        """Return the interval implied by ``error_bound`` (``nan`` ends if none).

        Krylov routes: ``[variance, variance + error_bound]`` (one-sided).
        Low-rank route: the exact variance lies in
        ``[variance - error_bound, variance]`` when the retained pairs are
        exact leading eigenpairs.

        References:
            [EQ-INV-GOAL-002], [EQ-INV-GOAL-003].

        """
        if self.method == "low_rank":
            return (self.variance - self.error_bound, self.variance)
        return (self.variance, self.variance + self.error_bound)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_tolerance(value: object, name: str) -> float:
    """Return a finite positive float tolerance.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite and positive.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


@_equation("EQ-INV-GOAL-001")
def _prior_variance(hessian: GaussNewtonOperator, goal: Vector) -> float:
    """Return ``c' C0 c`` when the prior covariance can be applied, else ``nan``.

    References:
        [EQ-INV-GOAL-001].

    """
    apply = getattr(hessian.prior, "apply", None)
    if apply is None:
        return math.nan
    return _dot(goal, apply(goal))


@_equation("EQ-INV-GOAL-001")
@_equation("EQ-INV-GOAL-002")
@_source(
    "REF-HESTENES-STIEFEL-1952",
    where="Section 3, Eq. (3:2a)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
def _krylov_goal(
    hessian: GaussNewtonOperator,
    goal: Vector,
    method: str,
    tolerance: float,
    max_iterations: int | None,
    lower_bound: float | None,
    caller_bound: bool,
) -> GoalPosteriorResult:
    """Return the goal variance from one CG or MINRES solve of ``H x = c``.

    With ``r = c - H x`` recomputed, ``c'H^-1 c = c'x + x'r + r'H^-1 r`` and
    ``0 <= r'H^-1 r <= min(r'C0 r, ||r||^2/ell)`` [EQ-INV-GOAL-002]. Both
    solvers refuse a non-symmetric operator (MINRES by its own probe, CG by the
    same probe made here).

    References:
        [EQ-INV-GOAL-001], [EQ-INV-GOAL-002],
        [REF-HESTENES-STIEFEL-1952, Section 3, Eq. (3:2a)].

    """
    forward_before = hessian.jacobian_counts
    applications_before = hessian.applications
    if method == "cg":
        check_operator_symmetry(hessian)
        solved = conjugate_gradient(
            hessian, goal, tolerance=tolerance, max_iterations=max_iterations
        )
    else:
        solved = minres(
            hessian, goal, tolerance=tolerance, max_iterations=max_iterations
        )
    solution = tuple(solved.solution)
    residual = tuple(c - h for c, h in zip(goal, hessian.matvec(solution), strict=True))
    goal_norm = _norm(goal)
    residual_norm = _norm(residual)
    relative = residual_norm / goal_norm if goal_norm > 0.0 else residual_norm
    raw = _dot(goal, solution)
    variance = raw + _dot(solution, residual)
    status = solved.status
    if not math.isfinite(variance):
        status = "nonfinite"
    parts: list[float] = []
    basis = "unavailable"
    if hessian.library_covariances and isinstance(hessian.prior, _FACTOR_TYPES):
        parts.append(_dot(residual, hessian.prior.apply(residual)))
        basis = "residual_library_covariance"
    if lower_bound is not None:
        parts.append(residual_norm * residual_norm / lower_bound)
        basis = "residual_caller_ell" if caller_bound else "residual_library_covariance"
    bound = min(parts) if parts else math.nan
    after = hessian.jacobian_counts
    return GoalPosteriorResult(
        variance=variance,
        method=method,
        label=hessian.label,
        status=status,
        converged=status == "converged",
        stop_reason=solved.stop_reason,
        iterations=solved.iterations,
        tolerance=tolerance,
        relative_residual=relative,
        error_bound=bound,
        error_bound_basis=basis,
        prior_variance=_prior_variance(hessian, goal),
        solution=solution,
        rank=0,
        smallest_retained_eigenvalue=math.nan,
        max_eigenpair_residual=math.nan,
        jacobian_counts=OperatorCounts(
            after.forward - forward_before.forward,
            after.transpose - forward_before.transpose,
        ),
        hessian_applications=hessian.applications - applications_before,
        raw_estimate=raw,
        requested_rank=0,
        rank_reduced=False,
    )


@_equation("EQ-INV-GOAL-003")
@_equation("EQ-INV-LG-007")
@_equation("EQ-INV-LG-011")
def _low_rank_goal(
    hessian: GaussNewtonOperator,
    goal: Vector,
    rank: int,
    oversampling: int,
    tolerance: float,
    seed: int | RandomStream | None,
) -> GoalPosteriorResult:
    """Return the truncated goal variance from the leading eigenpairs of ``K'K``.

    References:
        [EQ-INV-GOAL-003], [EQ-INV-LG-007], [EQ-INV-LG-011].

    """
    if hessian.prior is None or not isinstance(hessian.prior, _FACTOR_TYPES):
        raise ValueError(
            "the low-rank route needs the prior as a covariance factor "
            "(diagonal, dense or block diagonal), not a precision operator"
        )
    if not isinstance(hessian.noise, _FACTOR_TYPES):
        raise ValueError("the low-rank route needs the noise as a covariance factor")
    before = hessian.jacobian_counts
    posterior = low_rank_posterior(
        hessian.counted_jacobian,
        (0.0,) * hessian.jacobian.shape[0],
        noise=hessian.noise,
        prior_factor=hessian.prior.factor_operator(),
        rank=rank,
        oversampling=oversampling,
        seed=seed,
        method="lanczos",
    )
    summary = qoi_low_rank_covariance(posterior, qoi=(goal,))
    after = hessian.jacobian_counts
    variance = summary.latent_covariance[0][0]
    leading = max(posterior.eigenvalues[0], 1.0)
    worst = summary.max_residual_norm
    if not math.isfinite(variance):
        status = "nonfinite"
    elif worst <= tolerance * leading:
        status = "converged"
    else:
        status = "max_iterations"
    return GoalPosteriorResult(
        variance=variance,
        method="low_rank",
        label=hessian.label,
        status=status,
        converged=status == "converged",
        stop_reason="eigenpairs" if status == "converged" else "eigenpair_residual",
        iterations=posterior.counts.forward,
        tolerance=tolerance,
        relative_residual=math.nan,
        error_bound=summary.variance_error_bound[0],
        error_bound_basis="truncation_exact_pairs_assumed",
        prior_variance=summary.prior_covariance[0][0],
        solution=(),
        rank=summary.rank,
        smallest_retained_eigenvalue=summary.smallest_retained_eigenvalue,
        max_eigenpair_residual=worst,
        jacobian_counts=OperatorCounts(
            after.forward - before.forward, after.transpose - before.transpose
        ),
        hessian_applications=0,
        raw_estimate=variance,
        requested_rank=rank,
        rank_reduced=summary.rank < rank,
    )


@_equation("EQ-INV-GOAL-001")
@_equation("EQ-INV-GOAL-002")
@_equation("EQ-INV-GOAL-003")
@_scientific_method(
    "uncertis.goal_posterior_covariance", operation="inverse.goal.posterior_variance"
)
def goal_posterior_covariance(
    hessian: GaussNewtonOperator,
    goal: Sequence[float],
    *,
    method: GoalMethod = "cg",
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    smallest_eigenvalue_lower_bound: float | None = None,
    rank: int | None = None,
    oversampling: int | None = None,
    seed: int | RandomStream | None = 0,
) -> GoalPosteriorResult:
    """Return the posterior variance ``c' H^-1 c`` of the linear goal ``c'm``.

    Only products with ``J``, ``J'`` and solves with the covariances are used;
    ``H^-1`` is never formed. See the module description for the three routes
    and their error statements. ``tolerance`` is the relative residual
    ``||c - H x|| <= tol ||c||`` of the Krylov solvers (their own stopping
    rule, which may confirm against the true residual) or, for the low-rank
    route, the largest accepted relative eigenpair residual (relative to
    ``max(lambda_1, 1)``).

    Args:
        hessian: The :class:`GaussNewtonOperator` of the problem.
        goal: ``c`` (length ``n``).
        method: ``"cg"`` (default), ``"minres"`` or ``"low_rank"``.
        tolerance: Positive tolerance (see above).
        max_iterations: Iteration cap of the Krylov routes (default: the
            solver's own default); refused for ``"low_rank"``.
        smallest_eigenvalue_lower_bound: A lower bound of ``lambda_min(H)``
            (positive) claimed by the caller, used in the minimum of the
            error bound with its own basis label ``"residual_caller_ell"``;
            Krylov routes only. Without it a guaranteed bound is used when
            the covariances are library classes with a diagonal prior.
        rank: Number of eigenpairs of the low-rank route (required there,
            refused for the Krylov routes).
        oversampling: Extra Lanczos steps of the low-rank route (default 10;
            refused for the Krylov routes).
        seed: Seed or stream of the Lanczos start vector (used by the
            low-rank route only).

    Returns:
        :class:`GoalPosteriorResult`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a dimension or option is invalid, an argument of the
            other route is given (``rank``, ``oversampling`` with a Krylov
            method; ``max_iterations``, ``smallest_eigenvalue_lower_bound``
            with ``"low_rank"``), the low-rank route is asked for a prior or
            noise that is not a covariance factor, or the operator ``H`` is
            not symmetric (the Jacobian's ``rmatvec`` is not its adjoint).

    References:
        [EQ-INV-GOAL-001], [EQ-INV-GOAL-002], [EQ-INV-GOAL-003].

    """
    check_seed(seed)
    if not isinstance(hessian, GaussNewtonOperator):
        raise TypeError("hessian must be a GaussNewtonOperator")
    if method not in ("cg", "minres", "low_rank"):
        raise ValueError("method must be 'cg', 'minres' or 'low_rank'")
    tol = _require_tolerance(tolerance, "tolerance")
    vector = as_vector(goal, name="goal")
    if len(vector) != hessian.shape[0]:
        raise ValueError(f"goal has length {len(vector)}, expected {hessian.shape[0]}")
    if method == "low_rank":
        if max_iterations is not None or smallest_eigenvalue_lower_bound is not None:
            raise ValueError(
                "max_iterations and smallest_eigenvalue_lower_bound belong to "
                "the Krylov routes"
            )
        if rank is None:
            raise ValueError("the low-rank route needs rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        extra = 10 if oversampling is None else oversampling
        if isinstance(extra, bool) or not isinstance(extra, int):
            raise TypeError("oversampling must be an integer")
        if extra < 0:
            raise ValueError("oversampling must be non-negative")
        return _low_rank_goal(hessian, vector, rank, extra, tol, seed)
    if rank is not None or oversampling is not None:
        raise ValueError("rank and oversampling belong to the low-rank route")
    lower: float | None
    caller = smallest_eigenvalue_lower_bound is not None
    if smallest_eigenvalue_lower_bound is not None:
        lower = _require_tolerance(
            smallest_eigenvalue_lower_bound, "smallest_eigenvalue_lower_bound"
        )
    else:
        lower = hessian.smallest_eigenvalue_lower_bound()
    return _krylov_goal(hessian, vector, method, tol, max_iterations, lower, caller)


__all__ = [
    "GaussNewtonOperator",
    "GoalPosteriorResult",
    "goal_posterior_covariance",
]
