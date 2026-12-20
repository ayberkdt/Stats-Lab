"""Posterior covariance of a few linear quantities of interest from operator actions.

For a linear(ized) Gaussian inverse problem ``y = A x + eps`` with prior
``x ~ N(mu, P P')`` and noise factor ``W = Gamma^-1/2``, the posterior
covariance of ``q`` linear quantities ``G x`` is the ``q x q`` matrix
``G C_post G'``. The ``n x n`` covariance ``C_post`` is never formed.

Two routes are provided:

- :func:`qoi_posterior_covariance` (exact). In prior-whitened coordinates
  ``x = mu + P z`` the posterior precision of ``z`` is ``I + K'K`` with
  ``K = W A P`` [EQ-INV-LG-003]. With ``b_i = P' g_i`` (``g_i`` the ``i``-th
  row of ``G``) the QoI covariance is ``B' (I + K'K)^-1 B`` with
  ``B = [b_1 ... b_q]`` [EQ-INV-LG-010]. One conjugate-gradient solve per QoI
  row, on the well conditioned operator ``I + K'K`` (all eigenvalues are at
  least one, so the prior acts as the preconditioner), gives the exact matrix
  including the cross covariances. Every solve reports its iterations and its
  true relative residual; a solve that does not converge, stops on a
  non-positive curvature or fails the true-residual check raises.
- :func:`qoi_low_rank_covariance` (truncated). From the leading eigenpairs of
  ``K'K`` of :func:`~uncertis.inverse.low_rank_posterior` or
  :func:`~uncertis.inverse.matrix_free_lis` the covariance is
  ``B' B - sum_k lambda_k/(1+lambda_k) (B'v_k)(B'v_k)'`` [EQ-INV-LG-007].
  When the retained pairs are the exact leading eigenpairs, this matrix
  exceeds the exact one by a positive semidefinite error that is bounded by
  ``lambda_r/(1+lambda_r)`` times the part of ``B`` outside the retained
  subspace [EQ-INV-LG-011]. The bound is reported with the rank and the
  smallest retained eigenvalue. It needs the retained pairs to be the LEADING
  eigenpairs; small eigenpair residuals do not establish that (a Lanczos run
  can miss a repeated eigenvalue), and no bound for approximate pairs is
  derived.

Accuracy of the exact route (derived here): the stopping rule gives a true
residual ``||r_i|| <= 10 tol ||b_i||`` for solve ``i``. Because every
eigenvalue of ``I + K'K`` is at least one, an entry of the returned matrix
differs from the exact one by at most ``10 tol sqrt(C0_ii C0_jj)``, where
``C0 = G C0 G'`` is the prior covariance of the quantities (``prior_covariance``
of the result). Relative to a small posterior entry the error can be larger,
by up to ``1 + lambda_max(K'K)``.

Either route can add a new-observation noise covariance, which turns the
latent covariance ``G C_post G'`` into the predicted measurement covariance
``G C_post G' + R_new``; the two matrices are reported under separate names.

Not covered: nonlinear posteriors beyond Gauss-Newton, sampling comparisons
and differentiable design. Experimental.

References:
    [EQ-INV-LG-003], [EQ-INV-LG-006], [EQ-INV-LG-007], [EQ-INV-LG-010],
    [EQ-INV-LG-011], [REF-BUI-THANH-ETAL-2013], [REF-SPANTINI-ETAL-2015],
    [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import unit_vector as _unit
from uncertis.inverse.function_space.matrix_free import MatrixFreeLIS
from uncertis.inverse.gaussian.linear import (
    LowRankGaussianPosterior,
    _require_noise,
    _resolve_prior_factor,
    _symmetric_from_columns,
    _whitened_operator,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    CountingOperator,
    DenseCovariance,
    LinearOperator,
    Matrix,
    OperatorCounts,
    Vector,
    conjugate_gradient,
    require_operator,
)

_RESIDUAL_SLACK = 10.0
"""Allowed ratio of the true to the requested relative residual."""


@_equation("EQ-INV-LG-010")
def _qoi_operator(qoi: object, size: int) -> LinearOperator:
    """Return the QoI operator ``G`` (``q x size``) after validation.

    Raises:
        TypeError: If ``qoi`` is neither an operator nor a dense matrix.
        ValueError: If ``q = 0`` or the number of columns is not ``size``.

    References:
        [EQ-INV-LG-010].

    """
    if isinstance(qoi, (tuple, list)) and len(qoi) == 0:
        raise ValueError("qoi must have at least one row")
    operator = require_operator(qoi, name="qoi")
    rows, columns = operator.shape
    if rows < 1:
        raise ValueError("qoi must have at least one row")
    if columns != size:
        raise ValueError(f"qoi has {columns} columns, expected {size}")
    return operator


@_equation("EQ-INV-LG-006")
def _noise_matrix(new_noise: object, count: int) -> Matrix:
    """Return the dense ``count x count`` covariance of the new observations.

    Args:
        new_noise: A ``count x count`` symmetric positive definite matrix
            (rows) or a covariance factor of dimension ``count``.
        count: Number of quantities ``q``.

    Raises:
        TypeError: If ``new_noise`` has the wrong type.
        ValueError: If the dimension is wrong or the matrix is not symmetric
            positive definite.

    References:
        [EQ-INV-LG-006].

    """
    covariance = (
        DenseCovariance(new_noise)
        if isinstance(new_noise, (tuple, list))
        else new_noise
    )
    dimension = getattr(covariance, "dimension", None)
    factor_operator = getattr(covariance, "factor_operator", None)
    if dimension is None or factor_operator is None:
        raise TypeError(
            "new_noise must be a matrix or a uncertis.numerics.linalg covariance"
        )
    if dimension != count:
        raise ValueError(f"new_noise has dimension {dimension}, expected {count}")
    factor = factor_operator()
    columns = [factor.matvec(factor.rmatvec(_unit(count, j))) for j in range(count)]
    return _symmetric_from_columns(columns)


@_equation("EQ-INV-LG-006")
def _add_matrices(left: Matrix, right: Matrix) -> Matrix:
    """Return the entrywise sum of two equally sized matrices.

    References:
        [EQ-INV-LG-006].

    """
    return tuple(
        tuple(a + b for a, b in zip(row_a, row_b, strict=True))
        for row_a, row_b in zip(left, right, strict=True)
    )


@_equation("EQ-INV-LG-010")
def _gram(left: Sequence[Vector], right: Sequence[Vector]) -> Matrix:
    """Return the matrix ``[left_i . right_j]`` (symmetrized when equal).

    References:
        [EQ-INV-LG-010].

    """
    columns = [tuple(_dot(a, b) for a in left) for b in right]
    return _symmetric_from_columns(columns)


@dataclass(frozen=True, slots=True)
class QoICovariance:
    """Exact posterior covariance of ``q`` linear quantities of interest.

    Attributes:
        latent_covariance: ``G C_post G'`` (``q x q``, cross covariances
            included).
        predicted_measurement_covariance: ``G C_post G' + R_new`` when a new
            noise covariance was given, otherwise ``None``.
        prior_covariance: ``G C0 G'`` (``q x q``), the covariance before the
            data.
        iterations: CG iterations of each of the ``q`` solves.
        relative_residuals: True relative residuals
            ``||b_i - (I + K'K) w_i|| / ||b_i||`` of the solves (recomputed
            from the returned solution; ``0`` for a zero right-hand side).
        stop_reasons: CG stop reason of each solve.
        tolerance: Requested relative tolerance of every solve.
        solves: Number of CG solves (``q``).
        precision_applications: Applications of ``I + K'K`` over all solves,
            including the true-residual checks.
        forward_counts: Forward and transpose applications of ``A``.
        factor_counts: Forward and transpose applications of ``P``
            (the ``q`` products ``P' g_i`` included).
        qoi_counts: Forward and transpose applications of ``G``.
        dimension: ``n``.
        factor_columns: ``r``, the whitened dimension.

    References:
        [EQ-INV-LG-010].

    """

    latent_covariance: Matrix
    predicted_measurement_covariance: Matrix | None
    prior_covariance: Matrix
    iterations: tuple[int, ...]
    relative_residuals: Vector
    stop_reasons: tuple[str, ...]
    tolerance: float
    solves: int
    precision_applications: int
    forward_counts: OperatorCounts
    factor_counts: OperatorCounts
    qoi_counts: OperatorCounts
    dimension: int
    factor_columns: int


@_equation("EQ-INV-LG-003")
@_equation("EQ-INV-LG-010")
@_source(
    "REF-HESTENES-STIEFEL-1952",
    where="Section 3, Eq. (3:2a)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.qoi_posterior_covariance",
    operation="inverse.linear_gaussian.qoi_covariance",
)
def qoi_posterior_covariance(
    operator: object,
    *,
    noise: object,
    prior_factor: object,
    qoi: object,
    new_noise: object | None = None,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
) -> QoICovariance:
    """Return ``G C_post G'`` by one CG solve per QoI row, without ``C_post``.

    The solves are ``(I + K'K) w_i = P' g_i`` with ``K = W A P``; the matrix is
    ``B' (I + K'K)^-1 B`` [EQ-INV-LG-010]. Only actions of ``A``, ``A'``,
    ``P``, ``P'``, ``G'`` and the noise whitening are used; no ``n x n`` or
    ``r x r`` array is formed. Use a Jacobian wrapped by
    :func:`~uncertis.inverse.jvp_vjp_operator` for ``A`` to obtain the
    Gauss-Newton (linearized) posterior.

    Args:
        operator: ``A`` (``m x n``), an operator or a dense matrix.
        noise: Covariance factor of the noise (dimension ``m``).
        prior_factor: ``P`` (``n x r``), an operator or covariance factor.
        qoi: ``G`` (``q x n``), an operator or a dense matrix; only its
            transpose is applied, to the ``q`` unit vectors.
        new_noise: Optional covariance of ``q`` new noisy readings of the
            quantities (a symmetric positive definite ``q x q`` matrix or a
            covariance factor of dimension ``q``); the predicted measurement
            covariance is then reported next to the latent one.
        tolerance: Relative residual tolerance of every CG solve.
        max_iterations: CG iteration cap per solve (default ``2 r``).

    Returns:
        :class:`QoICovariance`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, ``q = 0``, the tolerance is not
            positive, a CG solve stops on a non-positive curvature (the
            precision is not positive definite; a transpose that is not the
            adjoint of ``A`` can cause this but not always, so check an
            operator pair with :func:`uncertis.numerics.linalg.adjoint_test`), does
            not converge within
            the iteration cap, or fails the true-residual check (true
            relative residual above ten times ``tolerance``).

    References:
        [EQ-INV-LG-003], [EQ-INV-LG-010],
        [REF-HESTENES-STIEFEL-1952, Section 3, Eq. (3:2a)].

    """
    forward = require_operator(operator, name="operator")
    m, n = forward.shape
    if m < 1 or n < 1:
        raise ValueError("operator must have positive dimensions")
    checked_noise = _require_noise(noise, m)
    factor = _resolve_prior_factor(None, prior_factor, n)
    goal = _qoi_operator(qoi, n)
    q = goal.shape[0]
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("tolerance must be a real number")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be a positive finite number")
    noise_matrix = None if new_noise is None else _noise_matrix(new_noise, q)
    counted_forward = CountingOperator(forward)
    counted_factor = CountingOperator(factor)
    counted_goal = CountingOperator(goal)
    k = _whitened_operator(counted_forward, checked_noise, counted_factor)
    r = counted_factor.shape[1]

    def precision(z: Vector) -> Vector:
        """Return ``(I + K'K) z``.

        References:
            [EQ-INV-LG-003].

        """
        gram = k.rmatvec(k.matvec(z))
        return tuple(a + b for a, b in zip(z, gram, strict=True))

    precision_operator = CallbackOperator((r, r), precision, precision, name="I + K'K")
    rhs = [counted_factor.rmatvec(counted_goal.rmatvec(_unit(q, i))) for i in range(q)]
    solutions: list[Vector] = []
    iterations: list[int] = []
    residuals: list[float] = []
    reasons: list[str] = []
    applications = 0
    for i, b in enumerate(rhs):
        result = conjugate_gradient(
            precision_operator,
            b,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        applications += result.counts.forward
        if result.stop_reason == "breakdown":
            raise ValueError(
                f"solve {i}: non-positive curvature after {result.iterations} "
                "iterations; the precision I + K'K is not positive definite "
                "(check that the transpose of the operator is its adjoint)"
            )
        if not result.converged:
            raise ValueError(
                f"solve {i}: no convergence in {result.iterations} iterations "
                f"({result.stop_reason}); the covariance is not returned"
            )
        scale = math.sqrt(_dot(b, b))
        relative = 0.0 if scale == 0.0 else result.true_residual_norm / scale
        if relative > _RESIDUAL_SLACK * tolerance:
            raise ValueError(
                f"solve {i}: true relative residual {relative:.3e} exceeds "
                f"{_RESIDUAL_SLACK:g} times the tolerance {tolerance:.3e}"
            )
        solutions.append(tuple(result.solution))
        iterations.append(result.iterations)
        residuals.append(relative)
        reasons.append(result.stop_reason)
    latent = _gram(rhs, solutions)
    return QoICovariance(
        latent_covariance=latent,
        predicted_measurement_covariance=(
            None if noise_matrix is None else _add_matrices(latent, noise_matrix)
        ),
        prior_covariance=_gram(rhs, rhs),
        iterations=tuple(iterations),
        relative_residuals=tuple(residuals),
        stop_reasons=tuple(reasons),
        tolerance=float(tolerance),
        solves=q,
        precision_applications=applications,
        forward_counts=counted_forward.counts,
        factor_counts=counted_factor.counts,
        qoi_counts=counted_goal.counts,
        dimension=n,
        factor_columns=r,
    )


@dataclass(frozen=True, slots=True)
class QoILowRankCovariance:
    """Low-rank posterior covariance of ``q`` quantities with its truncation bound.

    Attributes:
        latent_covariance: ``B'B - sum_k s_k (B'v_k)(B'v_k)'`` with
            ``s_k = lambda_k/(1+lambda_k)``.
        predicted_measurement_covariance: The same plus ``R_new``, or
            ``None``.
        prior_covariance: ``G C0 G'``.
        rank: Number of retained eigenpairs.
        smallest_retained_eigenvalue: ``lambda_rank`` (indicator of how far the
            spectrum was resolved).
        omitted_shrinkage_bound: ``tau = lambda_rank/(1+lambda_rank)``, an upper
            bound of ``lambda_k/(1+lambda_k)`` for every omitted direction.
        error_bound_matrix: ``tau B'(I - V V')B`` (``q x q``). If the retained
            pairs are the exact leading eigenpairs of ``K'K``, then
            ``0 <= (low-rank) - (exact) <= error_bound_matrix`` in the
            positive semidefinite order [EQ-INV-LG-011]. This is not
            established for approximate pairs, even with small residuals.
        variance_error_bound: The diagonal of ``error_bound_matrix``: an upper
            bound of the excess of each low-rank variance over the exact one.
        max_residual_norm: Largest residual norm of the retained eigenpairs
            (a diagnostic only: a small value does NOT certify the bound,
            which needs the retained pairs to be the leading ones; Lanczos
            can miss a repeated eigenvalue with small residuals).
        qoi_counts: Forward and transpose applications of ``G``.
        factor_counts: Forward and transpose applications of ``P``.

    References:
        [EQ-INV-LG-007], [EQ-INV-LG-011].

    """

    latent_covariance: Matrix
    predicted_measurement_covariance: Matrix | None
    prior_covariance: Matrix
    rank: int
    smallest_retained_eigenvalue: float
    omitted_shrinkage_bound: float
    error_bound_matrix: Matrix
    variance_error_bound: Vector
    max_residual_norm: float
    qoi_counts: OperatorCounts
    factor_counts: OperatorCounts


@_equation("EQ-INV-LG-007")
@_equation("EQ-INV-LG-011")
@_scientific_method(
    "uncertis.qoi_low_rank_covariance",
    operation="inverse.linear_gaussian.qoi_covariance",
)
def qoi_low_rank_covariance(
    posterior: LowRankGaussianPosterior | MatrixFreeLIS,
    *,
    qoi: object,
    new_noise: object | None = None,
) -> QoILowRankCovariance:
    """Return the low-rank ``G C_post G'`` with the truncation accounting.

    The retained eigenpairs come from
    :func:`~uncertis.inverse.low_rank_posterior` or from
    :func:`~uncertis.inverse.matrix_free_lis`. No solve and no application of
    ``A`` is needed; the cost is ``q`` products ``P' g_i`` and ``rank`` inner
    products per quantity.

    The low-rank matrix keeps the prior variance in the omitted directions, so
    for exact leading eigenpairs it is an upper bound of the exact matrix:
    ``0 <= C_lr - C <= tau B'(I - V V')B`` with ``tau = lambda_r/(1+lambda_r)``
    (derived here, [EQ-INV-LG-011]). This needs the retained pairs to be the
    leading eigenpairs; small residuals do not show that, and no bound for
    approximate pairs is derived.

    Args:
        posterior: A :class:`LowRankGaussianPosterior` or a converged
            :class:`MatrixFreeLIS` with at least one retained direction.
        qoi: ``G`` (``q x n``), an operator or a dense matrix.
        new_noise: Optional covariance of ``q`` new noisy readings (see
            :func:`qoi_posterior_covariance`).

    Returns:
        :class:`QoILowRankCovariance`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, ``q = 0``, a ``MatrixFreeLIS`` is
            not converged, retains no direction or was built from more than
            one Jacobian (its Hessian is then an average, not the Hessian of
            one posterior).

    References:
        [EQ-INV-LG-007], [EQ-INV-LG-011].

    """
    if isinstance(posterior, LowRankGaussianPosterior):
        count = posterior.rank
        values = posterior.eigenvalues[:count]
        vectors = posterior.eigenvectors[:count]
        residual_norms = posterior.residual_norms[:count]
    elif isinstance(posterior, MatrixFreeLIS):
        if not posterior.converged:
            raise ValueError("the LIS rank is not decided; do not use it as is")
        if posterior.point_count != 1:
            raise ValueError(
                "a MatrixFreeLIS of several Jacobians averages their Hessians "
                "and is not the posterior of one linearized problem"
            )
        count = posterior.rank
        values = posterior.eigenvalues[:count]
        vectors = posterior.basis
        residual_norms = posterior.residual_norms[:count]
    else:
        raise TypeError("posterior must be a LowRankGaussianPosterior or MatrixFreeLIS")
    if count < 1:
        raise ValueError("no retained direction: the truncation bound is undefined")
    factor = posterior.prior_factor
    goal = _qoi_operator(qoi, factor.shape[0])
    q = goal.shape[0]
    noise_matrix = None if new_noise is None else _noise_matrix(new_noise, q)
    counted_factor = CountingOperator(factor)
    counted_goal = CountingOperator(goal)
    b = [counted_factor.rmatvec(counted_goal.rmatvec(_unit(q, i))) for i in range(q)]
    lam = [max(float(v), 0.0) for v in values]
    shrink = [v / (1.0 + v) for v in lam]
    coefficients = [[_dot(v, bi) for v in vectors] for bi in b]
    outside: list[Vector] = []
    for bi, c in zip(b, coefficients, strict=True):
        residual = list(bi)
        for coefficient, v in zip(c, vectors, strict=True):
            residual = [x - coefficient * y for x, y in zip(residual, v, strict=True)]
        outside.append(tuple(residual))
    prior = _gram(b, b)
    latent = tuple(
        tuple(
            prior[i][j]
            - math.fsum(
                s * ci * cj
                for s, ci, cj in zip(
                    shrink, coefficients[i], coefficients[j], strict=True
                )
            )
            for j in range(q)
        )
        for i in range(q)
    )
    latent = _symmetric_from_columns([tuple(row) for row in latent])
    tau = shrink[-1]
    bound = tuple(tuple(tau * x for x in row) for row in _gram(outside, outside))
    return QoILowRankCovariance(
        latent_covariance=latent,
        predicted_measurement_covariance=(
            None if noise_matrix is None else _add_matrices(latent, noise_matrix)
        ),
        prior_covariance=prior,
        rank=count,
        smallest_retained_eigenvalue=lam[-1],
        omitted_shrinkage_bound=tau,
        error_bound_matrix=bound,
        variance_error_bound=tuple(bound[i][i] for i in range(q)),
        max_residual_norm=max(residual_norms, default=0.0),
        qoi_counts=counted_goal.counts,
        factor_counts=counted_factor.counts,
    )


__all__ = [
    "QoICovariance",
    "QoILowRankCovariance",
    "qoi_low_rank_covariance",
    "qoi_posterior_covariance",
]
