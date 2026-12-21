"""Preconditioners from covariance objects, and backward error on solver results.

A Gauss-Newton or Laplace Hessian of a linear-Gaussian inverse problem has the
form ``H = J' R^-1 J + C^-1`` with the Jacobian ``J``, the noise covariance
``R`` and the prior covariance ``C``. The prior covariance is the natural
approximate inverse of ``H``, because ``H`` differs from ``C^-1`` only by the
data term ``J' R^-1 J`` whose rank is at most ``min(m, n)``. This module turns
the library's covariance objects into the two standard forms
[EQ-LINALG-COVPRE-001]:

- :func:`prior_preconditioner` (the LEFT form): the operator ``P = C`` for the
  ``preconditioner`` argument of :func:`uncertis.numerics.linalg.conjugate_gradient`,
  which then iterates on ``C H`` in the ``C^-1`` inner product and never
  applies ``C^-1`` outside of ``H`` itself;
- :func:`split_prior_preconditioning` (the SYMMETRIC SPLIT form): with a
  factor ``C = L L'`` the operator ``L' H L = I + L' J' R^-1 J L`` is
  symmetric positive definite, so plain CG applies; the right-hand side is
  ``L' b`` and the solution is ``x = L y``. Its eigenvalues are those of
  ``C H``, whatever factor ``L`` is used. :func:`prior_preconditioned_misfit`
  builds ``I + L' J' R^-1 J L`` directly from the Jacobian, the noise and the
  prior, without applying ``C^-1`` at all.

Both forms need a symmetric positive DEFINITE prior. A covariance that is only
positive semidefinite (for example a
:class:`~uncertis.numerics.linalg.DenseMatrixCovariance` with a zero eigenvalue, or a
:class:`~uncertis.numerics.linalg.LowRankPlusDiagonalCovariance` with a zero diagonal
entry that is not compensated) has no inverse, hence no ``C^-1`` in ``H``,
and no Cholesky factor with a positive diagonal: it is refused with
``ValueError``, never regularized.

:func:`attach_backward_error` evaluates the normwise backward error
(:func:`uncertis.numerics.linalg.normwise_backward_error`) of a solver's solution on the
ORIGINAL system and returns it together with the unchanged result; the solvers
are not modified, and the status of the result is never upgraded.
:func:`solve_prior_preconditioned` runs conjugate gradients in either form and
reports the backward error and the original residual of the recovered ``x``.

Experimental (unreleased; ADR-0438).

References:
    [EQ-LINALG-COVPRE-001], [EQ-LINALG-COVPRE-002], [EQ-LINALG-KRY-011],
    [EQ-LINALG-PMR-002], [REF-HESTENES-STIEFEL-1952],
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.covariance_like import CovarianceFactorView
from uncertis.numerics.linalg.covariance_operators import (
    DenseCovariance,
    is_covariance_factor,
)
from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.krylov import (
    BackwardErrorEstimate,
    KrylovResult,
    conjugate_gradient,
    normwise_backward_error,
)
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    OperatorBase,
    OperatorCounts,
    require_operator,
)

__all__ = [
    "KrylovResultWithBackwardError",
    "PriorPreconditionedMisfit",
    "PriorPreconditionedSolve",
    "PriorPreconditioner",
    "SplitPriorPreconditioning",
    "attach_backward_error",
    "prior_preconditioned_misfit",
    "prior_preconditioner",
    "solve_prior_preconditioned",
    "split_prior_preconditioning",
]

_FORMS = ("split", "left")


@_equation("EQ-LINALG-COVPRE-001")
def _dimension_of(prior: object) -> int:
    """Return ``prior.dimension`` as an integer.

    References:
        [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

    """
    dimension = getattr(prior, "dimension", None)
    if not isinstance(dimension, int) or isinstance(dimension, bool):
        raise TypeError("prior must be a covariance object with an integer dimension")
    return dimension


@_equation("EQ-LINALG-COVPRE-001")
def _unwrap(prior: object) -> object:
    """Return the library factor wrapped by a ``CovarianceFactorView``.

    Any other object is returned as it is, so a view is used with its own
    factor and is not densified.

    References:
        [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

    """
    return prior.factor if isinstance(prior, CovarianceFactorView) else prior


@_equation("EQ-LINALG-COVPRE-001")
def _require_definite_prior(
    prior: object, role: str, *, what: str = "prior", inverse: str = "C^-1"
) -> None:
    """Refuse a prior that is not known to be positive definite.

    A library covariance factor is positive definite by construction. A
    covariance-like object must report ``is_positive_definite`` true.

    Args:
        prior: The candidate prior covariance.
        role: Short text for the error message (the form that needs it).
        what: Name of the covariance in the message (``"prior"`` or
            ``"noise"``).
        inverse: The inverse the covariance must have (``"C^-1"`` or
            ``"R^-1"``).

    Raises:
        TypeError: If the object has no ``apply`` and no
            ``is_positive_definite``.
        ValueError: If the object is only positive semidefinite.

    References:
        [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

    """
    prior = _unwrap(prior)
    if is_covariance_factor(prior):
        return
    flag = getattr(prior, "is_positive_definite", None)
    if flag is None or not hasattr(prior, "apply"):
        raise TypeError(
            f"{role}: {what} must be a library covariance factor or a "
            "covariance-like object with apply and is_positive_definite"
        )
    if not bool(flag):
        raise ValueError(
            f"{role}: the {what} covariance is only positive semidefinite; "
            f"H = J'R^-1 J + C^-1 needs {inverse}, and no regularization is "
            "applied"
        )


@_equation("EQ-LINALG-COVPRE-001")
def _split_factor(prior: object) -> tuple[Any, str]:
    """Return a factor object ``(L, source)`` with ``C = L L'``.

    A library covariance factor is used as it is (``"factor"``: ``L`` is its
    own factor ``C`` of ``Gamma = C C'``). A positive definite
    covariance-like object is densified and factored by Cholesky
    (``"dense_cholesky"``), which costs ``O(n^2)`` storage and ``O(n^3)``
    operations.

    Raises:
        TypeError: If the object offers neither a factor nor ``to_dense``.
        ValueError: If the object is only positive semidefinite.

    References:
        [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

    """
    _require_definite_prior(prior, "split form")
    prior = _unwrap(prior)
    if is_covariance_factor(prior):
        return prior, "factor"
    to_dense = getattr(prior, "to_dense", None)
    if to_dense is None:
        raise TypeError(
            "split form: a covariance-like prior needs to_dense to be factored"
        )
    try:
        return DenseCovariance(to_dense()), "dense_cholesky"
    except ValueError as error:
        raise ValueError(
            "split form: the prior covariance has no Cholesky factor with a "
            f"positive diagonal ({error})"
        ) from error


class PriorPreconditioner(OperatorBase):
    """The operator ``P = C`` (left prior preconditioner), applied as ``C v``.

    Pass it as ``preconditioner`` of
    :func:`~uncertis.numerics.linalg.conjugate_gradient` for ``H = J' R^-1 J + C^-1``.
    ``P`` is symmetric positive definite whenever ``C`` is, as that routine
    requires; the covariance is applied, never inverted.

    Attributes:
        prior: The prior covariance object.

    References:
        [EQ-LINALG-COVPRE-001], [EQ-LINALG-KRY-011].

    """

    __slots__ = ("prior",)

    @_equation("EQ-LINALG-COVPRE-001")
    def __init__(self, prior: object) -> None:
        """Validate the prior.

        Args:
            prior: A library covariance factor or a positive definite
                covariance-like object with ``apply``.

        Raises:
            TypeError: If the object is not a covariance.
            ValueError: If the covariance is only positive semidefinite.

        References:
            [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

        """
        _require_definite_prior(prior, "left form")
        size = _dimension_of(prior)
        super().__init__(size, size, name="prior preconditioner")
        self.prior = prior

    @_equation("EQ-LINALG-COVPRE-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``C v``.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        return tuple(self.prior.apply(vector))  # type: ignore[attr-defined]

    @_equation("EQ-LINALG-COVPRE-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``C v`` (the covariance is symmetric).

        References:
            [EQ-LINALG-COVPRE-001].

        """
        return self._forward(vector)


@_equation("EQ-LINALG-COVPRE-001")
@_equation("EQ-LINALG-KRY-011")
@_scientific_method(
    "uncertis.prior_preconditioner", operation="numerics.preconditioning.prior_split"
)
def prior_preconditioner(prior: object) -> PriorPreconditioner:
    """Return the left prior preconditioner ``P = C`` of a Gauss-Newton Hessian.

    Args:
        prior: Prior covariance ``C`` (library factor, or covariance-like
            object that reports ``is_positive_definite``).

    Returns:
        :class:`PriorPreconditioner`.

    Raises:
        TypeError: If ``prior`` is not a covariance object.
        ValueError: If ``prior`` is only positive semidefinite.

    Equation:
        [EQ-LINALG-COVPRE-001].

    References:
        [EQ-LINALG-COVPRE-001], [EQ-LINALG-KRY-011].

    """
    return PriorPreconditioner(prior)


class SplitPriorPreconditioning(OperatorBase):
    """The symmetric split operator ``L' H L`` of a Hessian with ``C = L L'``.

    ``H x = b`` becomes ``(L' H L) y = L' b`` with ``x = L y``. The operator
    is symmetric whenever ``H`` is, and positive definite whenever ``H`` is;
    its eigenvalues equal those of ``C H`` for every factor ``L`` of ``C``.
    ``H`` is applied once per application and counted apart from the factor
    products.

    Attributes:
        hessian: The Hessian operator ``H`` as given (symmetric positive
            definite; symmetry is assumed and not checked).
        prior: The prior covariance object as given.
        factor_source: ``"factor"`` (a library covariance factor was used as
            ``L``) or ``"dense_cholesky"`` (a covariance-like prior was
            densified and factored).

    References:
        [EQ-LINALG-COVPRE-001].

    """

    __slots__ = (
        "hessian",
        "prior",
        "factor_source",
        "_factor",
        "_counted",
        "_factor_applications",
    )

    @_equation("EQ-LINALG-COVPRE-001")
    def __init__(self, hessian: LinearOperator, prior: object) -> None:
        """Validate the pieces and split the prior.

        Args:
            hessian: Square operator ``H`` (for example a
                :class:`~uncertis.inverse.GaussNewtonOperator`).
            prior: Prior covariance ``C``, positive definite.

        Raises:
            TypeError: If ``prior`` is not a covariance object.
            ValueError: If ``H`` is not square, the dimensions differ, or the
                prior is only positive semidefinite (no factor exists).

        References:
            [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

        """
        base = require_operator(hessian, name="hessian")
        rows, columns = base.shape
        if rows != columns or rows < 1:
            raise ValueError("hessian must be square with positive dimension")
        factor, source = _split_factor(prior)
        if _dimension_of(factor) != rows:
            raise ValueError(
                f"prior has dimension {_dimension_of(factor)}, expected {rows}"
            )
        super().__init__(rows, rows, name="prior-split Hessian")
        self.hessian = base
        self.prior = prior
        self.factor_source = source
        self._factor = factor
        self._counted = CountingOperator(base)
        self._factor_applications = 0

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def hessian_counts(self) -> OperatorCounts:
        """Return the numbers of products with ``H`` made by this operator.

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
    def factor_applications(self) -> int:
        """Return the number of products with ``L`` and ``L'`` made so far.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No equation is
            evaluated.

        """
        return self._factor_applications

    @_equation("EQ-LINALG-COVPRE-001")
    def transform_rhs(self, data: Sequence[float]) -> Vector:
        """Return ``L' b``, the right-hand side of the split system.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        self._factor_applications += 1
        return tuple(self._factor.unwhiten_transpose(data))

    @_equation("EQ-LINALG-COVPRE-001")
    def recover(self, split_solution: Sequence[float]) -> Vector:
        """Return ``x = L y`` from the solution ``y`` of the split system.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        self._factor_applications += 1
        return tuple(self._factor.unwhiten(split_solution))

    @_equation("EQ-LINALG-COVPRE-001")
    def transform_initial(self, initial: Sequence[float]) -> Vector:
        """Return ``y_0 = L^-1 x_0`` for a start ``x_0`` of the original system.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        self._factor_applications += 1
        return tuple(self._factor.whiten(initial))

    @_equation("EQ-LINALG-COVPRE-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``L'(H(L y))``.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        self._factor_applications += 2
        scaled = self._factor.unwhiten(vector)
        return tuple(self._factor.unwhiten_transpose(self._counted.matvec(scaled)))

    @_equation("EQ-LINALG-COVPRE-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return the same map (``L' H L`` is symmetric for symmetric ``H``).

        References:
            [EQ-LINALG-COVPRE-001].

        """
        return self._forward(vector)


@_equation("EQ-LINALG-COVPRE-001")
@_scientific_method(
    "uncertis.split_prior_preconditioning",
    operation="numerics.preconditioning.prior_split",
)
def split_prior_preconditioning(
    hessian: LinearOperator, prior: object
) -> SplitPriorPreconditioning:
    """Return the symmetric split form ``L' H L`` of ``H`` for ``C = L L'``.

    Args:
        hessian: Square symmetric positive definite operator ``H``.
        prior: Prior covariance ``C``; positive definite.

    Returns:
        :class:`SplitPriorPreconditioning`.

    Raises:
        TypeError: If ``prior`` is not a covariance object.
        ValueError: If the shapes disagree or ``prior`` is only positive
            semidefinite (refused, not regularized).

    Equation:
        [EQ-LINALG-COVPRE-001].

    References:
        [EQ-LINALG-COVPRE-001].

    """
    return SplitPriorPreconditioning(hessian, prior)


class PriorPreconditionedMisfit(OperatorBase):
    """The operator ``I + L' J' R^-1 J L`` built from ``J``, ``R`` and ``C = L L'``.

    It equals ``L' (J' R^-1 J + C^-1) L`` exactly (``L' C^-1 L = I``), but the
    prior enters only through ``L`` and ``L'``: ``C^-1`` is never applied. The
    Jacobian is used through ``matvec`` and ``rmatvec`` of a counting wrapper
    and the noise only through ``solve``.

    Attributes:
        jacobian: The Jacobian operator as given (``m x n``).
        noise: Noise covariance with ``solve`` and ``dimension``.
        prior: Prior covariance object (``n``).
        factor_source: As for :class:`SplitPriorPreconditioning`.

    References:
        [EQ-LINALG-COVPRE-001].

    """

    __slots__ = ("jacobian", "noise", "prior", "factor_source", "_factor", "_counted")

    @_equation("EQ-LINALG-COVPRE-001")
    def __init__(self, jacobian: LinearOperator, noise: object, prior: object) -> None:
        """Validate the pieces and split the prior.

        Args:
            jacobian: ``J`` (``m x n``).
            noise: Noise covariance with ``dimension == m`` and ``solve``,
                positive definite.
            prior: Prior covariance with dimension ``n``, positive definite.

        Raises:
            TypeError: If a covariance is not a covariance object.
            ValueError: If a dimension disagrees or a covariance is only
                positive semidefinite.

        References:
            [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

        """
        base = require_operator(jacobian, name="jacobian")
        rows, columns = base.shape
        if rows < 1 or columns < 1:
            raise ValueError("jacobian must have positive dimensions")
        _require_definite_prior(noise, "noise covariance", what="noise", inverse="R^-1")
        if not hasattr(noise, "solve"):
            raise TypeError("noise covariance must provide solve")
        if _dimension_of(noise) != rows:
            raise ValueError(f"noise has dimension {_dimension_of(noise)}, want {rows}")
        factor, source = _split_factor(prior)
        if _dimension_of(factor) != columns:
            raise ValueError(
                f"prior has dimension {_dimension_of(factor)}, expected {columns}"
            )
        super().__init__(columns, columns, name="prior-preconditioned misfit")
        self.jacobian = base
        self.noise = noise
        self.prior = prior
        self.factor_source = source
        self._factor = factor
        self._counted = CountingOperator(base)

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def jacobian_counts(self) -> OperatorCounts:
        """Return the numbers of products with ``J`` and ``J'`` so far.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No equation is
            evaluated.

        """
        return self._counted.counts

    @property
    @_equation("EQ-LINALG-COVPRE-001")
    def max_distinct_eigenvalues(self) -> int:
        """Return ``min(min(m, n) + 1, n)``, a bound on the distinct eigenvalues.

        ``I + K`` with ``K = L' J' R^-1 J L`` positive semidefinite of rank
        ``rank(K) <= min(m, n)`` has at most ``rank(K) + 1`` distinct
        eigenvalues (``1`` and the ``rank(K)`` others; ``1`` is absent when
        ``rank(K) = n``) and of course at most ``n``. Conjugate gradients
        stops after as many steps as the start residual has distinct
        eigenvalue components, so it needs at most this many steps in exact
        arithmetic. In floating point the bound holds only approximately.

        References:
            [EQ-LINALG-COVPRE-001]. The bound is derived here from the rank
            of ``K``.

        """
        rows, columns = self.jacobian.shape
        return min(min(rows, columns) + 1, columns)

    @_equation("EQ-LINALG-COVPRE-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``y + L'(J'(R^-1 (J (L y))))``.

        References:
            [EQ-LINALG-COVPRE-001].

        """
        scaled = self._factor.unwhiten(vector)
        misfit = self.noise.solve(self._counted.matvec(scaled))
        back = self._factor.unwhiten_transpose(self._counted.rmatvec(tuple(misfit)))
        return tuple(y + g for y, g in zip(vector, back, strict=True))

    @_equation("EQ-LINALG-COVPRE-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return the same map (the operator is symmetric).

        References:
            [EQ-LINALG-COVPRE-001].

        """
        return self._forward(vector)


@_equation("EQ-LINALG-COVPRE-001")
@_scientific_method(
    "uncertis.prior_preconditioned_misfit",
    operation="numerics.preconditioning.prior_split",
)
def prior_preconditioned_misfit(
    jacobian: LinearOperator, noise: object, prior: object
) -> PriorPreconditionedMisfit:
    """Return ``I + L' J' R^-1 J L`` for ``C = L L'`` without applying ``C^-1``.

    Args:
        jacobian: ``J`` (``m x n``).
        noise: Noise covariance ``R`` (positive definite, with ``solve``).
        prior: Prior covariance ``C`` (positive definite).

    Returns:
        :class:`PriorPreconditionedMisfit`.

    Raises:
        TypeError: If a covariance is not a covariance object.
        ValueError: If a dimension disagrees or a covariance is only positive
            semidefinite.

    Equation:
        [EQ-LINALG-COVPRE-001].

    References:
        [EQ-LINALG-COVPRE-001].

    """
    return PriorPreconditionedMisfit(jacobian, noise, prior)


@dataclass(frozen=True, slots=True)
class KrylovResultWithBackwardError:
    """A solver result together with the backward error of its solution.

    The wrapped ``result`` is the solver's own object, unchanged. The backward
    error is evaluated on the system ``A x = b`` that was passed to
    :func:`attach_backward_error`, with the solution of the result (or the one
    given), by one extra counted product ``A x`` and, when ``||A||_2`` is not
    given, a power iteration (a lower estimate, so ``eta`` leans high).

    Attributes:
        result: The solver's result.
        backward_error: :class:`~uncertis.numerics.linalg.BackwardErrorEstimate` of
            ``result.solution`` (or of the given solution).
        recursive_residual_gap: ``|result.residual_norm - ||b - A x||| /
            max(||b - A x||, ||b||)``, the distance of the solver's own
            residual figure from the recomputed one, when ``solution`` was NOT
            given (``0`` when ``b = 0`` and both residuals vanish). It is
            ``None`` when a ``solution`` was given: the solver's residual then
            belongs to another (transformed) system and the comparison would
            not measure drift.
        least_squares_caveat: ``True`` when the result comes from a
            least-squares method (``cgls``, ``lsqr``, ``lsmr``), has a damping,
            or the operator is not square. ``eta`` is then the backward error
            of ``A x = b`` taken as a consistent system; it is NOT a
            least-squares backward error (the exact least-squares solution of
            an inconsistent system has a large ``eta``), and ``accepts`` is
            not a convergence judgement for it.

    References:
        [EQ-LINALG-COVPRE-002], [EQ-LINALG-PMR-002].

    """

    result: KrylovResult
    backward_error: BackwardErrorEstimate
    recursive_residual_gap: float | None
    least_squares_caveat: bool

    @property
    @_equation("EQ-LINALG-PMR-002")
    def eta(self) -> float:
        """Return the normwise backward error ``eta``.

        References:
            [EQ-LINALG-PMR-002]. No further equation is evaluated.

        """
        return self.backward_error.eta

    @property
    @_equation("EQ-LINALG-COVPRE-002")
    def solution(self) -> Vector:
        """Return the solution of the wrapped result.

        References:
            [EQ-LINALG-COVPRE-002]. No mathematical equation is evaluated.

        """
        return self.result.solution

    @property
    @_equation("EQ-LINALG-COVPRE-002")
    def status(self) -> str:
        """Return the status of the wrapped result, unchanged.

        A small ``eta`` never upgrades a result that did not converge.

        References:
            [EQ-LINALG-COVPRE-002]. No mathematical equation is evaluated.

        """
        return self.result.status

    @_equation("EQ-LINALG-COVPRE-002")
    def accepts(self, eta_tolerance: float) -> bool:
        """Return whether the result converged AND ``eta <= eta_tolerance``.

        Args:
            eta_tolerance: Finite non-negative threshold on ``eta``.

        Returns:
            ``True`` only when ``result.status == "converged"`` and ``eta`` is
            finite and not above the threshold. When ``operator_norm_source``
            is ``"estimate"`` the test uses an estimate of ``||A||``, not a
            certified bound.

        Raises:
            ValueError: If the threshold is negative or not finite.

        References:
            [EQ-LINALG-COVPRE-002].

        """
        if not (math.isfinite(eta_tolerance) and eta_tolerance >= 0.0):
            raise ValueError("eta_tolerance must be finite and non-negative")
        eta = self.backward_error.eta
        return (
            self.result.status == "converged"
            and math.isfinite(eta)
            and (eta <= eta_tolerance)
        )


@_equation("EQ-LINALG-COVPRE-002")
@_equation("EQ-LINALG-PMR-002")
@_scientific_method(
    "uncertis.attach_backward_error", operation="numerics.linalg.backward_error_report"
)
def attach_backward_error(
    operator: LinearOperator,
    data: Sequence[float],
    result: KrylovResult,
    *,
    solution: Sequence[float] | None = None,
    operator_norm: float | None = None,
    norm_iterations: int = 100,
    norm_tolerance: float = 1e-8,
    seed: int = 0,
) -> KrylovResultWithBackwardError:
    """Attach the normwise backward error of a solver result, leaving it intact.

    Args:
        operator: The ORIGINAL operator ``A`` of the system ``A x = b``.
        data: ``b``.
        result: A result of :func:`~uncertis.numerics.linalg.conjugate_gradient`,
            :func:`~uncertis.numerics.linalg.minres` or any other
            :class:`~uncertis.numerics.linalg.KrylovResult` of a solve of ``A x = b``.
            For ``cgls``, ``lsqr``, ``lsmr`` or a damped run, ``eta`` is the
            backward error of ``A x = b`` as a consistent system, not a
            least-squares backward error; the returned
            ``least_squares_caveat`` is then ``True``.
        solution: The solution to judge; defaults to ``result.solution``. Pass
            it when the solver worked on a transformed system (for example the
            split form) and ``x`` was recovered by the caller.
        operator_norm: Finite ``||A||_2`` if known (skips the estimate).
        norm_iterations: Iteration cap of the power iteration.
        norm_tolerance: Relative-change tolerance of the power iteration.
        seed: Seed of the power-iteration start.

    Returns:
        :class:`KrylovResultWithBackwardError`.

    Raises:
        TypeError: If ``result`` is not a
        :class:`~uncertis.numerics.linalg.KrylovResult`.
        ValueError: As :func:`~uncertis.numerics.linalg.normwise_backward_error` (wrong
            length or non-finite vector, invalid norm).

    Equation:
        [EQ-LINALG-COVPRE-002].

    References:
        [EQ-LINALG-COVPRE-002], [EQ-LINALG-PMR-002].

    """
    if not isinstance(result, KrylovResult):
        raise TypeError("result must be a KrylovResult")
    chosen = result.solution if solution is None else solution
    estimate = normwise_backward_error(
        operator,
        data,
        chosen,
        operator_norm=operator_norm,
        norm_iterations=norm_iterations,
        norm_tolerance=norm_tolerance,
        seed=seed,
    )
    scale = max(estimate.residual_norm, estimate.data_norm)
    gap: float | None
    if solution is not None:
        gap = None
    elif scale == 0.0:
        gap = 0.0
    else:
        gap = abs(result.residual_norm - estimate.residual_norm) / scale
    rows, columns = operator.shape
    caveat = (
        result.method in ("cgls", "lsqr", "lsmr")
        or result.damping != 0.0
        or rows != columns
    )
    return KrylovResultWithBackwardError(result, estimate, gap, caveat)


@dataclass(frozen=True, slots=True)
class PriorPreconditionedSolve:
    """Outcome of :func:`solve_prior_preconditioned`.

    Attributes:
        solution: ``x`` of the ORIGINAL system ``H x = b`` (``L y`` for the
            split form).
        krylov: The conjugate-gradient result of the system actually
            iterated (its ``solution`` is ``y`` for the split form, ``x`` for
            the left form); its residual and stopping test refer to that
            system.
        form: ``"split"`` or ``"left"``.
        backward_error: Backward error of ``x`` on the original system.
        original_relative_residual: ``||b - H x|| / ||b||`` (``0`` for
            ``b = 0``).
        hessian_products: Applications of ``H`` made by the iteration
            (excluding the backward-error estimate, see
            ``backward_error.counts``).
        original_residual_ok: ``None`` when no ``original_tolerance`` was
            given, otherwise whether ``original_relative_residual`` is not
            above it.

    References:
        [EQ-LINALG-COVPRE-001], [EQ-LINALG-COVPRE-002].

    """

    solution: Vector
    krylov: KrylovResult
    form: str
    backward_error: BackwardErrorEstimate
    original_relative_residual: float
    hessian_products: int
    original_residual_ok: bool | None

    @property
    @_equation("EQ-LINALG-COVPRE-001")
    def status(self) -> str:
        """Return the status of the iteration (never upgraded).

        The stopping test of the split form acts on ``L'(b - H x)``; look at
        ``original_relative_residual`` and ``backward_error`` for the system
        asked about.

        References:
            [EQ-LINALG-COVPRE-001]. No mathematical equation is evaluated.

        """
        return self.krylov.status


@_equation("EQ-LINALG-COVPRE-001")
@_equation("EQ-LINALG-COVPRE-002")
@_equation("EQ-LINALG-KRY-011")
@_scientific_method(
    "uncertis.solve_prior_preconditioned",
    operation="numerics.linalg.prior_preconditioned_solve",
)
def solve_prior_preconditioned(
    hessian: LinearOperator,
    data: Sequence[float],
    prior: object,
    *,
    form: str = "split",
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    verify_residual: bool = False,
    original_tolerance: float | None = None,
    operator_norm: float | None = None,
    seed: int = 0,
) -> PriorPreconditionedSolve:
    """Solve ``H x = b`` by conjugate gradients with a prior preconditioner.

    ``form="split"`` iterates on ``L' H L y = L' b`` and returns ``x = L y``;
    ``form="left"`` runs preconditioned CG on ``H x = b`` with ``P = C``. Both
    stop on a relative residual ``tolerance`` of the system they iterate.

    Args:
        hessian: Square SPD operator ``H``.
        data: ``b``.
        prior: Prior covariance ``C`` (positive definite).
        form: ``"split"`` (default) or ``"left"``.
        initial: Start ``x_0`` of the original system.
        tolerance: Relative tolerance of the iterated system.
        max_iterations: Iteration cap (CG default ``2 n``).
        verify_residual: Passed to CG.
        original_tolerance: Optional threshold on ``||b - H x|| / ||b||`` that
            sets ``original_residual_ok``.
        operator_norm: Known ``||H||_2`` for the backward error.
        seed: Seed of the power-iteration start of the norm estimate.

    Returns:
        :class:`PriorPreconditionedSolve`.

    Raises:
        ValueError: If ``form`` is unknown, a shape disagrees, or the prior is
            only positive semidefinite.

    Equation:
        [EQ-LINALG-COVPRE-001], [EQ-LINALG-COVPRE-002].

    References:
        [EQ-LINALG-COVPRE-001], [EQ-LINALG-COVPRE-002], [EQ-LINALG-KRY-011].

    """
    if form not in _FORMS:
        raise ValueError(f"form must be one of {_FORMS}, got {form!r}")
    if original_tolerance is not None and not (
        math.isfinite(original_tolerance) and original_tolerance >= 0.0
    ):
        raise ValueError("original_tolerance must be finite and non-negative")
    base = require_operator(hessian, name="hessian")
    if form == "left":
        counted = CountingOperator(base)
        krylov = conjugate_gradient(
            counted,
            data,
            initial=initial,
            tolerance=tolerance,
            max_iterations=max_iterations,
            verify_residual=verify_residual,
            preconditioner=prior_preconditioner(prior),
        )
        solution = krylov.solution
        products = counted.counts.forward
    else:
        split = split_prior_preconditioning(base, prior)
        krylov = conjugate_gradient(
            split,
            split.transform_rhs(data),
            initial=None if initial is None else split.transform_initial(initial),
            tolerance=tolerance,
            max_iterations=max_iterations,
            verify_residual=verify_residual,
        )
        solution = split.recover(krylov.solution)
        products = split.hessian_counts.forward
    estimate = normwise_backward_error(
        base, data, solution, operator_norm=operator_norm, seed=seed
    )
    relative = (
        0.0
        if estimate.data_norm == 0.0
        else estimate.residual_norm / estimate.data_norm
    )
    ok: bool | None = None
    if original_tolerance is not None:
        ok = relative <= original_tolerance
    return PriorPreconditionedSolve(
        solution=tuple(solution),
        krylov=krylov,
        form=form,
        backward_error=estimate,
        original_relative_residual=relative,
        hessian_products=products,
        original_residual_ok=ok,
    )
