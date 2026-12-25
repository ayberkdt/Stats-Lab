"""Derivatives of a KKT point of a parametric optimization problem.

A constrained problem ``min_x f(x, theta)`` subject to ``c(x, theta) = 0`` and
``g(x, theta) <= 0`` has, near a regular solution, a smooth map
``theta -> z(theta)`` with ``z = (x, lambda, nu_A)``: the primal point, the
equality multipliers and the multipliers of the active inequalities, for the
Lagrangian ``L = f + lambda' c + nu' g`` and ``nu >= 0``. Differentiating the
KKT residual ``R(z, theta) = (grad_x L, c, g_A)`` gives, with the unregularized
matrix ``K = R_z``, the tangent ``K dz = -R_theta d`` for a direction ``d`` and,
for an outer goal ``Q(z, theta)``, the adjoint ``K' a = Q_z`` and the gradient
``Q_theta - R_theta' a`` [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002]. This is the
derivative of the mathematical solution map, not of the iterations of a
solver; the two need not agree. The derivation is classical (implicit function
theorem; [REF-NOCEDAL-WRIGHT-2006], [REF-GRIEWANK-WALTHER-2008], not read in
this work) and is rederived in ADR-0422.

The module does not bind to an optimizer. The caller gives a record of the
solution (:class:`KKTPoint`) and a :class:`ParametricKKTProblem` of dense
callables for the gradient, the constraints and their derivative blocks. The
dense small path: ``K`` is factored by
:func:`uncertis.numerics.linalg.symmetric_indefinite_factorization` (the KKT matrix is
symmetric), once per map, and reused for every tangent and adjoint solve. A
nonsymmetric residual map is handled by :class:`ImplicitSolutionMap` with
pivoted elimination and an explicit transposed matrix.

Two routes were added in ADR-0449, both opt-in and separate from the dense
path (whose results are unchanged):

* The operator route (:func:`operator_kkt_solution_map`,
  :class:`OperatorKKTProblem`) solves the tangent and adjoint equations by
  MINRES on a KKT operator built from operators, with no dense matrix. It has
  no inertia: the second-order condition is not checked. Nonsingularity is not
  proved: ``K`` is probed for a singularity witness and a lower bound of
  ``cond_2(K)`` from operator products only. Every solve is accepted only on a
  blockwise residual recomputed from the unsolved operators.
* The regularized approximation (:func:`regularized_kkt_solution_map`,
  :meth:`BilevelObjective.approximate`) differentiates the Tikhonov-regularized
  KKT map ``-(K'K + alpha I)^-1 K'``. It exists where the certified route
  refuses (a weakly active row, a singular ``K``), is never certified (its
  result classes carry no ``status`` and ``certified`` is always ``False``),
  records the regularization and the treatment of weakly active rows, and
  reports its difference to the certified derivative where that exists.

When a derivative is refused
    Every result carries a ``status`` from the common list; only
    ``"converged"`` carries a derivative, every other status carries
    ``None`` and a ``reason``. The refusals are:

    * ``"invalid_structure"``: a callback returned the wrong shape, the
      Lagrangian Hessian is not symmetric, or the classification of the
      inequality rows finds a negative multiplier or a broken complementarity
      that the record test did not already refuse.
    * ``"unsupported"``: the record is not a KKT point to the tolerance
      (scaled stationarity, equality and inequality violation, dual sign,
      complementarity, and the relative size of the Newton correction
      ``K^-1 R`` of the primal point; a violated constraint is refused here
      by default), or the point is not a strict local minimizer by the
      inertia test (or its inertia is unreliable) while
      ``require_second_order`` is true.
    * ``"nondifferentiable"``: a constraint is weakly active (zero multiplier
      and zero constraint value within the tolerances). The solution map may
      have different one-sided derivatives there, or may still be
      differentiable (``g = x - theta`` with ``f = (x - theta)^2 / 2``); a
      classical derivative is not certified and none is returned.
    * ``"singular"``: ``K`` has a zero pivot or a solve fails its residual
      test. This covers dependent active constraint gradients (LICQ fails) and
      a singular reduced Hessian. It does not say that the solution map is
      not differentiable: ``min (x - theta)^4`` has the smooth solution
      ``x = theta`` and a zero Hessian, so the implicit system is singular
      and the derivative is simply not certified.
    * ``"breakdown"``: a tangent or adjoint equation recomputed from the
      unsolved blocks has a scaled residual above the tolerance.
    * ``"nonfinite"``: a callback returned NaN or infinity, or a goal passed
      to ``KKTSolutionMap.vjp`` is not finite.
    * ``"singular"`` is also returned when the optional ``max_condition`` is
      exceeded by the condition estimate.

    The operator route refuses by the same statuses; it adds ``"singular"``
    for a singularity witness, ``"max_iterations"`` and ``"breakdown"`` for a
    Krylov solve whose blockwise residual test fails.

Assumptions
    The solution is a KKT point to the stated tolerance, ``K`` is nonsingular
    (LICQ and a nonsingular reduced Hessian), the active set is strictly
    complementary and is the same in a neighbourhood of ``theta``, and the
    callbacks are the exact derivatives of the problem that was solved. The
    classification uses scaled margins and tolerances: a solver that stops
    with a loose tolerance can make a degenerate problem look regular, so
    pass tolerances that match the solver. A condition number returned is
    a lower bound on ``cond_1(K)`` in exact arithmetic (from alternating
    solves with ``K`` and ``K'``); it is not an upper bound and not an error
    bound. The default scales of the classification assume that the
    primal point has unit scale; pass ``primal_scales`` otherwise.

Common pitfalls:
    - The callback ``lagrangian_mixed`` is the derivative with respect to
      ``theta`` of the whole Lagrangian gradient, including the terms of the
      constraints (``sum lambda_i d(grad c_i)/d theta`` and the same for the
      active ``nu``). Forgetting them returns the derivative of another
      problem; the finite-difference study of this module catches that.
    - Inactive multipliers are passed to the callbacks as exactly zero.
    - A weakly active constraint at a computed solution is a matter of the
      tolerances: with a loose tolerance a nearly degenerate constraint is
      refused, with a tight one it is classified.

References:
    [REF-NOCEDAL-WRIGHT-2006] (KKT conditions, classical, not read in this
    work), [REF-GRIEWANK-WALTHER-2008] (implicit differentiation, classical,
    not read in this work), [REF-GOLUB-VANLOAN-2013] (factorizations).

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number, seeded_generator
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _norm_inf
from uncertis.numerics._shared import matrix_norm_inf as _matrix_norm_inf
from uncertis.numerics.implicit._shared import is_sequence as _is_sequence
from uncertis.numerics.implicit._shared import scaled as _scaled
from uncertis.numerics.linalg.dense import lu_solve
from uncertis.numerics.linalg.kkt import (
    NumericallySingularError,
    SymmetricIndefiniteFactorization,
    assemble_kkt_matrix,
    symmetric_indefinite_factorization,
)
from uncertis.numerics.linalg.krylov import lanczos_eigenpairs
from uncertis.numerics.linalg.minres import minres
from uncertis.numerics.linalg.operators import (
    ComposedOperator,
    CountingOperator,
    DenseOperator,
    OperatorBase,
    SelectionOperator,
    VStackOperator,
    require_operator,
)
from uncertis.numerics.linalg.qr import householder_qr
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]

SOLUTION_DERIVATIVE_TOLERANCE = 1e-10
ACTIVE_SET_TOLERANCE = 1e-8
KKT_RECORD_TOLERANCE = 1e-8
KKT_SOLUTION_FLOOR = 1e-6
FINITE_DIFFERENCE_STEPS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)

_CONVERGED = "converged"
CONDITION_METHOD = (
    "1-norm lower bound in exact arithmetic by alternating solves with K and K'"
)
_STATIONARITY_NOISE_FLOOR = 1e-8

__all__ = [
    "ACTIVE_SET_TOLERANCE",
    "CONDITION_METHOD",
    "FINITE_DIFFERENCE_STEPS",
    "KKT_RECORD_TOLERANCE",
    "KKT_SOLUTION_FLOOR",
    "OPERATOR_CONDITION_METHOD",
    "OPERATOR_NOT_ESTABLISHED",
    "OPERATOR_SINGULAR_WITNESS",
    "OPERATOR_SOLUTION_TOLERANCE",
    "REGULARIZED_LABEL",
    "SOLUTION_DERIVATIVE_TOLERANCE",
    "ActiveSetClassification",
    "ApproximateBilevelResult",
    "BilevelObjective",
    "BilevelResult",
    "DotTestResult",
    "FiniteDifferenceRow",
    "FiniteDifferenceStudy",
    "ImplicitSolutionMap",
    "InnerSolution",
    "KKTPoint",
    "KKTSolutionMap",
    "OperatorDerivativeCertificate",
    "OperatorKKTProblem",
    "OperatorSolutionMap",
    "ParametricKKTProblem",
    "RegularizedAdjoint",
    "RegularizedDerivativeCertificate",
    "RegularizedKKTMap",
    "RegularizedTangent",
    "SolutionAdjoint",
    "SolutionDerivativeCertificate",
    "SolutionDerivativeInputError",
    "SolutionTangent",
    "classify_active_set",
    "finite_difference_study",
    "kkt_solution_map",
    "operator_kkt_solution_map",
    "operator_problem_from_dense",
    "regularized_kkt_solution_map",
]


class SolutionDerivativeInputError(ValueError):
    """An argument of this module is malformed (type, shape or finiteness).

    This is a caller error and is raised. A numerical refusal (singular,
    nondifferentiable, not converged) is returned as a result with a status.

    References:
        [EQ-IMPL-KKT-001].

    """


class _Refusal(Exception):  # noqa: N818 - internal control flow, not an error
    """Internal signal that carries a refusal status and a reason.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self, status: str, reason: str) -> None:
        """Store the status and the reason.

        Args:
            status: A status from the common list.
            reason: Human-readable cause.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        super().__init__(reason)
        self.status = status
        self.reason = reason


# ---------------------------------------------------------------------------
# Small dense helpers (compensated sums; no dependence on the factored data)
# ---------------------------------------------------------------------------


@_equation("EQ-IMPL-KKT-003")
def _matrix_norm_one(matrix: Sequence[Sequence[float]]) -> float:
    """Return the 1-norm (largest absolute column sum) of a matrix.

    Args:
        matrix: Rows.

    Returns:
        ``max_j sum_i |M_ij|``.

    References:
        [EQ-IMPL-KKT-003].

    """
    if not matrix:
        return 0.0
    return max(math.fsum(abs(row[j]) for row in matrix) for j in range(len(matrix[0])))


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    """Return ``M v`` with compensated sums.

    Args:
        matrix: Rows.
        vector: Vector of the column count.

    Returns:
        The product.

    References:
        No named equation is evaluated. [REF-GOLUB-VANLOAN-2013].

    """
    return tuple(_dot(row, vector) for row in matrix)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.6",
    review="locator_checked",
    relation="background",
)
def _rmatvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    """Return ``M' v`` with compensated sums, from the rows of ``M``.

    Args:
        matrix: Rows of ``M`` (``r x c``).
        vector: Vector of length ``r``.

    Returns:
        The product, of length ``c``.

    References:
        No named equation is evaluated. [REF-GOLUB-VANLOAN-2013].

    """
    if not matrix:
        return ()
    cols = len(matrix[0])
    return tuple(
        math.fsum(vector[i] * matrix[i][j] for i in range(len(matrix)))
        for j in range(cols)
    )


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _transpose(matrix: Sequence[Sequence[float]]) -> Matrix:
    """Return the transpose of a non-empty matrix.

    Args:
        matrix: Rows.

    Returns:
        The transposed rows.

    References:
        No named equation is evaluated. [REF-GOLUB-VANLOAN-2013].

    """
    return tuple(zip(*matrix, strict=True))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _input_vector(name: str, values: object, size: int | None = None) -> Vector:
    """Return a finite float vector for an argument, else raise.

    Args:
        name: Argument name for the message.
        values: Candidate sequence (may be empty if ``size`` is 0 or ``None``).
        size: Required length, or ``None`` for any length.

    Returns:
        The values as floats.

    Raises:
        SolutionDerivativeInputError: On a wrong type, length or a non-finite
            entry.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if not _is_sequence(values):
        raise SolutionDerivativeInputError(f"{name} must be a sequence of numbers")
    assert isinstance(values, Sequence)
    if size is not None and len(values) != size:
        raise SolutionDerivativeInputError(f"{name} must have length {size}")
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise SolutionDerivativeInputError(f"{name} must hold real numbers")
        value = float(item)
        if not math.isfinite(value):
            raise SolutionDerivativeInputError(f"{name} must be finite")
        out.append(value)
    return tuple(out)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _positive(name: str, value: object) -> float:
    """Return a positive finite float, else raise.

    Args:
        name: Argument name for the message.
        value: Candidate.

    Returns:
        The value as a float.

    Raises:
        SolutionDerivativeInputError: If it is not positive and finite.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SolutionDerivativeInputError(f"{name} must be a real number")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise SolutionDerivativeInputError(f"{name} must be positive and finite")
    return number


@_equation("EQ-IMPL-KKT-003")
def _callback_vector(name: str, values: object, size: int) -> Vector:
    """Validate the output of a callback as a finite vector.

    Args:
        name: Callback name for the reason text.
        values: Returned object.
        size: Required length.

    Returns:
        The values as floats.

    Raises:
        _Refusal: ``invalid_structure`` for the wrong shape or type,
            ``nonfinite`` for NaN or infinity.

    References:
        [EQ-IMPL-KKT-003].

    """
    if not _is_sequence(values) or len(values) != size:  # type: ignore[arg-type]
        raise _Refusal("invalid_structure", f"{name} must return {size} numbers")
    out: list[float] = []
    for item in values:  # type: ignore[attr-defined]
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise _Refusal("invalid_structure", f"{name} must return real numbers")
        value = float(item)
        if not math.isfinite(value):
            raise _Refusal("nonfinite", f"{name} returned a non-finite value")
        out.append(value)
    return tuple(out)


@_equation("EQ-IMPL-KKT-003")
def _callback_matrix(name: str, values: object, rows: int, cols: int) -> Matrix:
    """Validate the output of a callback as a finite ``rows x cols`` matrix.

    Args:
        name: Callback name for the reason text.
        values: Returned object.
        rows: Required row count.
        cols: Required column count.

    Returns:
        The matrix as a tuple of float tuples.

    Raises:
        _Refusal: As in :func:`_callback_vector`.

    References:
        [EQ-IMPL-KKT-003].

    """
    if not _is_sequence(values) or len(values) != rows:  # type: ignore[arg-type]
        raise _Refusal("invalid_structure", f"{name} must return {rows} rows")
    return tuple(
        _callback_vector(name, row, cols)
        for row in values  # type: ignore[attr-defined]
    )


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SolutionDerivativeCertificate:
    """Evidence attached to one derivative of a solution map.

    All residuals are scaled (dimensionless) unless stated. Fields that do not
    apply to a route are ``None`` or empty.

    Attributes:
        status: ``"converged"`` for a certified derivative, else the refusal
            status.
        reason: Empty for a derivative, otherwise the cause.
        tolerance: Tolerance of the tangent, adjoint and solve residuals.
        stationarity: Scaled ``|grad f + Jc' lambda + JA' nu|_inf`` of the
            record (all inequality rows).
        equality_violation: Scaled ``|c|_inf``.
        inequality_violation: Scaled ``max(g, 0)``.
        dual_sign_violation: Scaled ``max(-nu, 0)``.
        complementarity: Scaled ``max |nu_i g_i|``.
        active: Indices of the strictly active inequalities.
        weakly_active: Indices that are active in value and in multiplier.
        min_active_dual_margin: Smallest scaled multiplier among the active
            constraints (``None`` if none are active).
        min_inactive_primal_margin: Smallest scaled slack ``-g/scale`` among
            the inactive constraints (``None`` if none).
        inertia: ``(positive, negative, zero)`` of ``K``.
        inertia_reliable: The factorization's own flag.
        second_order_sufficient: Whether the inertia is ``(n, m + a, 0)``,
            which is the strong second-order condition on the null space of
            the active constraint gradients; ``None`` if not tested.
        condition_estimate: A lower bound on ``cond_1(K)`` in exact
            arithmetic, from alternating solves with ``K`` and ``K'``; not an
            upper bound and not an error bound.
        condition_method: Name of the estimator.
        tangent_residual: Scaled residual of ``K dz + R_theta d`` recomputed
            from the unsolved blocks (tangent results only).
        adjoint_residual: Scaled residual of ``K' a - Q_z`` recomputed from
            the unsolved blocks (adjoint results only).
        factorizations: Number of factorizations of ``K`` so far (the
            nonsymmetric route refactors at every solve).
        auxiliary_solves: Linear solves spent on the condition estimate and
            the Newton-correction test, not counted in ``solves``.
        solves: Number of linear solves so far.
        regularization: Shift added to ``K`` (always ``0.0`` here).
        derivative_source: What was differentiated.
        assumptions: The assumptions the derivative rests on.

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-003].

    """

    status: str
    reason: str = ""
    tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE
    stationarity: float | None = None
    equality_violation: float | None = None
    inequality_violation: float | None = None
    dual_sign_violation: float | None = None
    complementarity: float | None = None
    active: tuple[int, ...] = ()
    weakly_active: tuple[int, ...] = ()
    min_active_dual_margin: float | None = None
    min_inactive_primal_margin: float | None = None
    inertia: tuple[int, int, int] | None = None
    inertia_reliable: bool | None = None
    second_order_sufficient: bool | None = None
    condition_estimate: float | None = None
    condition_method: str = "none"
    tangent_residual: float | None = None
    adjoint_residual: float | None = None
    factorizations: int = 0
    solves: int = 0
    auxiliary_solves: int = 0
    regularization: float = 0.0
    derivative_source: str = "implicit differentiation of the unregularized KKT map"
    assumptions: tuple[str, ...] = (
        "KKT point to the stated tolerance",
        "K nonsingular (LICQ and nonsingular reduced Hessian)",
        "strict complementarity with a locally constant active set",
        "callbacks are the exact derivatives of the problem that was solved",
    )


@dataclass(frozen=True)
class SolutionTangent:
    """Tangent of a solution map along one direction.

    Attributes:
        status: ``"converged"`` or a refusal status.
        reason: Empty or the cause.
        dz: ``K^-1 (-R_theta d)`` as one vector ``(dx, dlambda, dnu_active)``,
            or ``None``.
        dx: Derivative of the primal point (``None`` if refused).
        dlambda: Derivative of the equality multipliers.
        dnu: Derivative of all inequality multipliers; zero for inactive rows.
        certificate: Evidence.

    References:
        [EQ-IMPL-KKT-001].

    """

    status: str
    reason: str
    dz: Vector | None
    dx: Vector | None
    dlambda: Vector | None
    dnu: Vector | None
    certificate: SolutionDerivativeCertificate


@dataclass(frozen=True)
class SolutionAdjoint:
    """Adjoint solution and gradient of an outer goal.

    Attributes:
        status: ``"converged"`` or a refusal status.
        reason: Empty or the cause.
        adjoint: ``a`` with ``K' a = Q_z``, or ``None``.
        gradient: ``Q_theta - R_theta' a`` (the total derivative of the goal
            with respect to ``theta``), or ``None``.
        certificate: Evidence.

    References:
        [EQ-IMPL-KKT-002].

    """

    status: str
    reason: str
    adjoint: Vector | None
    gradient: Vector | None
    certificate: SolutionDerivativeCertificate


@dataclass(frozen=True)
class DotTestResult:
    """Dot-product identity between the tangent and the adjoint.

    For a map ``J = dz/dtheta``, ``<w, J d>`` (tangent solve) must equal
    ``<J' w, d>`` (adjoint solve).

    Attributes:
        status: ``"converged"`` if the two sides agree to the tolerance,
            ``"breakdown"`` if they do not, or the refusal of the map.
        tangent_side: ``<w, J d>``.
        adjoint_side: ``<J' w, d>``.
        scaled_difference: ``|tangent_side - adjoint_side|`` over
            ``sum |w_i (J d)_i| + sum |(J' w)_j d_j|``.
        tolerance: Accepted scaled difference.

    References:
        [EQ-IMPL-KKT-004].

    """

    status: str
    tangent_side: float | None
    adjoint_side: float | None
    scaled_difference: float | None
    tolerance: float


# ---------------------------------------------------------------------------
# Linear algebra of the dense map
# ---------------------------------------------------------------------------


class ImplicitSolutionMap:
    """Tangent and adjoint solves for ``K dz = -R_theta d`` with checks.

    ``K`` is the Jacobian of a residual ``R(z, theta)`` with respect to ``z``
    and ``R_theta`` its Jacobian with respect to the parameters. With
    ``symmetric=True`` (a KKT matrix) ``K`` is factored once by the symmetric
    indefinite factorization and the factors are reused; with
    ``symmetric=False`` (a general residual) each solve uses pivoted
    elimination of ``K`` and, for the adjoint, of the explicit transpose.
    The tangent and adjoint residuals are recomputed from ``check_jacobian_z``
    (the unsolved blocks), not from the matrix that was factored, and a solve
    with a scaled residual above the tolerance is refused as ``"breakdown"``.

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-003].

    """

    @_equation("EQ-IMPL-KKT-001")
    @_equation("EQ-IMPL-KKT-003")
    def __init__(
        self,
        jacobian_z: Sequence[Sequence[float]],
        jacobian_theta: Sequence[Sequence[float]],
        *,
        symmetric: bool = False,
        check_jacobian_z: Sequence[Sequence[float]] | None = None,
        tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE,
        max_condition: float | None = None,
    ) -> None:
        """Factor ``K`` and estimate its condition.

        Args:
            jacobian_z: Square ``K`` (``N x N``).
            jacobian_theta: ``R_theta`` (``N x p``).
            symmetric: Use the symmetric indefinite factorization.
            check_jacobian_z: Matrix used for the residual tests; defaults to
                ``jacobian_z``. Pass independently assembled blocks.
            tolerance: Accepted scaled residual of every solve.
            max_condition: If given, a condition estimate above it makes the
                map ``singular`` (default ``None``: no limit).

        Raises:
            SolutionDerivativeInputError: On a shape mismatch, a non-finite
                entry or a non-positive ``max_condition``.

        References:
            [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-003].

        """
        self.tolerance = _positive("tolerance", tolerance)
        if max_condition is not None:
            max_condition = _positive("max_condition", max_condition)
        k = _input_matrix("jacobian_z", jacobian_z)
        size = len(k)
        if any(len(row) != size for row in k):
            raise SolutionDerivativeInputError("jacobian_z must be square")
        r_theta = _input_matrix("jacobian_theta", jacobian_theta, rows=size)
        check = (
            k
            if check_jacobian_z is None
            else _input_matrix("check_jacobian_z", check_jacobian_z, rows=size)
        )
        if any(len(row) != size for row in check):
            raise SolutionDerivativeInputError("check_jacobian_z must be square")
        self.size = size
        self.parameter_count = len(r_theta[0])
        self.symmetric = bool(symmetric)
        self._k = k
        self._check = check
        self._r_theta = r_theta
        self._factorization: SymmetricIndefiniteFactorization | None = None
        self.factorizations = 0
        self.solves = 0
        self.auxiliary_solves = 0
        self._auxiliary = False
        self.max_condition = max_condition
        self.status = _CONVERGED
        self.reason = ""
        self.inertia: tuple[int, int, int] | None = None
        self.inertia_reliable: bool | None = None
        self.condition_estimate: float | None = None
        self._prepare()

    @_equation("EQ-IMPL-KKT-003")
    def _prepare(self) -> None:
        """Factor ``K`` once (symmetric route) and estimate its condition.

        References:
            [EQ-IMPL-KKT-003].

        """
        if self.symmetric:
            try:
                fact = symmetric_indefinite_factorization(self._k)
            except ValueError as error:
                self.status = "invalid_structure"
                self.reason = f"K is not a valid symmetric matrix: {error}"
                return
            self.factorizations += 1
            self._factorization = fact
            self.inertia = fact.inertia
            self.inertia_reliable = fact.inertia_reliable
            if fact.zero_pivots:
                self.status = "singular"
                self.reason = (
                    f"K has {fact.zero_pivots} zero pivot(s): the implicit system "
                    "is singular (dependent active constraint gradients or a "
                    "singular reduced Hessian); the derivative is not certified, "
                    "which does not show that the solution map is not smooth"
                )
                return
        else:
            try:
                lu_solve(self._k, (1.0,) * self.size)
            except ValueError as error:
                self.status = "singular"
                self.reason = (
                    f"K is singular to working precision: {error}; the "
                    "derivative is not certified"
                )
                return
            self.factorizations += 1
        try:
            self.condition_estimate = self._estimate_condition()
        except (NumericallySingularError, ValueError) as error:
            self.status = "singular"
            self.reason = f"a solve with K failed: {error}"
            return
        if (
            self.max_condition is not None
            and self.condition_estimate is not None
            and self.condition_estimate > self.max_condition
        ):
            self.status = "singular"
            self.reason = (
                f"the condition estimate {self.condition_estimate:.3e} exceeds "
                f"max_condition {self.max_condition:.3e}; the derivative is not "
                "certified"
            )

    @_equation("EQ-IMPL-KKT-001")
    def _raw_solve(self, rhs: Vector, *, transpose: bool) -> Vector:
        """Solve ``K x = rhs`` (or ``K' x = rhs``) once, with refinement.

        Args:
            rhs: Right-hand side.
            transpose: Solve with the transposed matrix.

        Returns:
            The solution.

        Raises:
            NumericallySingularError: From the factorization.
            ValueError: From the pivoted elimination of a singular matrix.

        References:
            [EQ-IMPL-KKT-001].

        """
        if self._factorization is not None:
            fact = self._factorization
            x = self._count(fact.solve(rhs))
            for _ in range(2):
                resid = tuple(
                    math.fsum([b, *(-a * c for a, c in zip(row, x, strict=True))])
                    for b, row in zip(rhs, self._k, strict=True)
                )
                if _norm_inf(resid) == 0.0:
                    break
                step = self._count(fact.solve(resid))
                candidate = tuple(xi + si for xi, si in zip(x, step, strict=True))
                new = tuple(
                    math.fsum(
                        [b, *(-a * c for a, c in zip(row, candidate, strict=True))]
                    )
                    for b, row in zip(rhs, self._k, strict=True)
                )
                if _norm_inf(new) >= _norm_inf(resid):
                    break
                x = candidate
            return x
        matrix = self._transposed() if transpose else self._k
        if self._auxiliary:
            self.auxiliary_solves += 1
        else:
            self.factorizations += 1
            self.solves += 1
        return tuple(lu_solve(matrix, rhs))

    @_equation("EQ-IMPL-KKT-007")
    def newton_correction(self, residual: Sequence[float]) -> Vector:
        """Return ``K^-1 residual``, counted as an auxiliary solve.

        Args:
            residual: Residual ``R(z, theta)`` of the record, length ``N``.

        Returns:
            The Newton correction (the step of Newton's method for ``R = 0``).

        Raises:
            NumericallySingularError: From the factorization.
            ValueError: From the pivoted elimination of a singular matrix.

        References:
            [EQ-IMPL-KKT-007].

        """
        self._auxiliary = True
        try:
            return self._raw_solve(
                _input_vector("residual", residual, self.size), transpose=False
            )
        finally:
            self._auxiliary = False

    @_equation("EQ-IMPL-KKT-003")
    def _count(self, value: Vector) -> Vector:
        """Count one solve with the stored factors and pass the value through.

        Args:
            value: The result of the solve.

        Returns:
            ``value`` unchanged.

        References:
            No mathematical equation is evaluated. [EQ-IMPL-KKT-003].

        """
        if self._auxiliary:
            self.auxiliary_solves += 1
        else:
            self.solves += 1
        return value

    @_equation("EQ-IMPL-KKT-002")
    def _transposed(self) -> Matrix:
        """Return the explicit transpose of the matrix that is solved.

        Returns:
            ``K'`` as rows.

        References:
            [EQ-IMPL-KKT-002].

        """
        return _transpose(self._k)

    @_equation("EQ-IMPL-KKT-003")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _estimate_condition(self) -> float:
        """Estimate ``cond_1(K)`` from below by alternating solves.

        The iteration maximizes ``|K^-1 x|_1`` over the unit 1-ball by at most
        five alternating solves with ``K`` and ``K'`` (a sign-vector power
        iteration; the idea is classical and was not read in this work). Every
        probe has 1-norm one, so in exact arithmetic the value is a lower
        bound on ``|K^-1|_1``. The solves are counted as auxiliary.

        Returns:
            ``|K|_1`` times the estimate of ``|K^-1|_1``.

        References:
            [EQ-IMPL-KKT-003], [REF-GOLUB-VANLOAN-2013].

        """
        n = self.size
        self._auxiliary = True
        try:
            return self._estimate_loop(n)
        finally:
            self._auxiliary = False

    @_equation("EQ-IMPL-KKT-003")
    def _estimate_loop(self, n: int) -> float:
        """Run the alternating iteration of the condition estimate.

        Args:
            n: Size of ``K``.

        Returns:
            ``|K|_1`` times the lower bound of ``|K^-1|_1``.

        References:
            [EQ-IMPL-KKT-003].

        """
        x = [1.0 / n] * n
        estimate = 0.0
        last_sign: list[float] | None = None
        for _ in range(5):
            y = self._raw_solve(tuple(x), transpose=False)
            estimate = max(estimate, math.fsum(abs(v) for v in y))
            sign = [1.0 if v >= 0.0 else -1.0 for v in y]
            if last_sign == sign:
                break
            last_sign = sign
            z = self._raw_solve(tuple(sign), transpose=True)
            j = max(range(n), key=lambda i: abs(z[i]))
            if abs(z[j]) <= _dot(z, x):
                break
            x = [0.0] * n
            x[j] = 1.0
        return _matrix_norm_one(self._k) * estimate

    @_equation("EQ-IMPL-KKT-001")
    def _refusal_certificate(
        self, status: str, reason: str
    ) -> SolutionDerivativeCertificate:
        """Return a certificate for a refused map.

        Args:
            status: Refusal status.
            reason: Cause.

        Returns:
            The certificate with the diagnostics known so far.

        References:
            [EQ-IMPL-KKT-001].

        """
        return SolutionDerivativeCertificate(
            status=status,
            reason=reason,
            tolerance=self.tolerance,
            inertia=self.inertia,
            inertia_reliable=self.inertia_reliable,
            condition_estimate=self.condition_estimate,
            condition_method=CONDITION_METHOD
            if self.condition_estimate is not None
            else "none",
            factorizations=self.factorizations,
            solves=self.solves,
            auxiliary_solves=self.auxiliary_solves,
        )

    @_equation("EQ-IMPL-KKT-001")
    def certificate(self) -> SolutionDerivativeCertificate:
        """Return the map-level certificate (no tangent or adjoint residual).

        Returns:
            Status, inertia, condition estimate and counts.

        References:
            [EQ-IMPL-KKT-001].

        """
        return self._refusal_certificate(self.status, self.reason)

    @_equation("EQ-IMPL-KKT-001")
    @_equation("EQ-IMPL-KKT-003")
    def tangent_vector(self, direction: Sequence[float]) -> SolutionTangent:
        """Return ``dz = -K^-1 R_theta d`` and the independent residual.

        Args:
            direction: Parameter direction ``d`` of length ``p``.

        Returns:
            A :class:`SolutionTangent`; ``dx``, ``dlambda`` and ``dnu`` are
            ``None`` here (the caller of the KKT wrapper splits ``dz``).

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-KKT-001].

        References:
            [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-003].

        """
        d = _input_vector("direction", direction, self.parameter_count)
        if self.status != _CONVERGED:
            return SolutionTangent(
                self.status, self.reason, None, None, None, None, self.certificate()
            )
        forcing = tuple(-v for v in _matvec(self._r_theta, d))
        try:
            dz = self._raw_solve(forcing, transpose=False)
        except (NumericallySingularError, ValueError) as error:
            return self._failed_tangent("singular", f"a solve with K failed: {error}")
        # Independent check from the unsolved blocks: K dz + R_theta d.
        residual = [
            a + b
            for a, b in zip(
                _matvec(self._check, dz), _matvec(self._r_theta, d), strict=True
            )
        ]
        scale = _matrix_norm_inf(self._check) * _norm_inf(dz) + _norm_inf(
            _matvec(self._r_theta, d)
        )
        scaled = _scaled(_norm_inf(residual), scale)
        cert = replace(self.certificate(), tangent_residual=scaled)
        if not scaled <= self.tolerance:
            reason = (
                f"tangent residual {scaled:.3e} exceeds the tolerance "
                f"{self.tolerance:.3e}"
            )
            return SolutionTangent(
                "breakdown",
                reason,
                None,
                None,
                None,
                None,
                replace(cert, status="breakdown", reason=reason),
            )
        return SolutionTangent(_CONVERGED, "", dz, None, None, None, cert)

    @_equation("EQ-IMPL-KKT-001")
    def _failed_tangent(self, status: str, reason: str) -> SolutionTangent:
        """Return a refused tangent after a failed solve.

        Args:
            status: Refusal status.
            reason: Cause.

        Returns:
            The refusal record.

        References:
            [EQ-IMPL-KKT-001].

        """
        cert = self._refusal_certificate(status, reason)
        return SolutionTangent(status, reason, None, None, None, None, cert)

    @_equation("EQ-IMPL-KKT-002")
    @_equation("EQ-IMPL-KKT-003")
    def adjoint_vector(
        self,
        goal_z: Sequence[float],
        goal_theta: Sequence[float] | None = None,
    ) -> SolutionAdjoint:
        """Return ``a = K^-T Q_z`` and the gradient ``Q_theta - R_theta' a``.

        Args:
            goal_z: ``Q_z`` of length ``N``.
            goal_theta: ``Q_theta`` of length ``p`` (zeros if ``None``).

        Returns:
            A :class:`SolutionAdjoint`.

        Raises:
            SolutionDerivativeInputError: On a malformed argument.

        Equation:
            [EQ-IMPL-KKT-002].

        References:
            [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-003].

        """
        q_z = _input_vector("goal_z", goal_z, self.size)
        q_theta = (
            (0.0,) * self.parameter_count
            if goal_theta is None
            else _input_vector("goal_theta", goal_theta, self.parameter_count)
        )
        if self.status != _CONVERGED:
            return SolutionAdjoint(
                self.status, self.reason, None, None, self.certificate()
            )
        try:
            a = self._raw_solve(q_z, transpose=True)
        except (NumericallySingularError, ValueError) as error:
            reason = f"a transpose solve with K failed: {error}"
            return SolutionAdjoint(
                "singular",
                reason,
                None,
                None,
                self._refusal_certificate("singular", reason),
            )
        # Independent check from the columns of the unsolved matrix:
        # sum_i a_i K[i][j] - Q_z[j] (the identity <a, K e_j> = Q_z[j]).
        residual = [u - v for u, v in zip(_rmatvec(self._check, a), q_z, strict=True)]
        scale = _matrix_norm_one(self._check) * _norm_inf(a) + _norm_inf(q_z)
        scaled = _scaled(_norm_inf(residual), scale)
        cert = replace(self.certificate(), adjoint_residual=scaled)
        if not scaled <= self.tolerance:
            reason = (
                f"adjoint residual {scaled:.3e} exceeds the tolerance "
                f"{self.tolerance:.3e}; the transpose solve does not satisfy "
                "<a, K e_j> = Q_z[j]"
            )
            return SolutionAdjoint(
                "breakdown",
                reason,
                None,
                None,
                replace(cert, status="breakdown", reason=reason),
            )
        rt_a = _rmatvec(self._r_theta, a)
        gradient = tuple(q - r for q, r in zip(q_theta, rt_a, strict=True))
        return SolutionAdjoint(_CONVERGED, "", a, gradient, cert)

    @_equation("EQ-IMPL-KKT-004")
    def dot_test(
        self,
        direction: Sequence[float] | None = None,
        cotangent: Sequence[float] | None = None,
        *,
        tolerance: float = 1e-9,
    ) -> DotTestResult:
        """Check ``<w, J d> = <J' w, d>`` with one tangent and one adjoint solve.

        Args:
            direction: ``d`` of length ``p`` (a fixed deterministic vector if
                ``None``).
            cotangent: ``w`` of length ``N`` (a fixed deterministic vector if
                ``None``).
            tolerance: Accepted scaled difference.

        Returns:
            A :class:`DotTestResult`; its status is ``"breakdown"`` when the
            two sides differ, which is what a wrong transpose produces.

        Raises:
            SolutionDerivativeInputError: On a malformed argument.

        Equation:
            [EQ-IMPL-KKT-004].

        References:
            [EQ-IMPL-KKT-004].

        """
        tol = _positive("tolerance", tolerance)
        d = (
            tuple((1.0 + 0.5 * j) * (-1.0) ** j for j in range(self.parameter_count))
            if direction is None
            else _input_vector("direction", direction, self.parameter_count)
        )
        w = (
            tuple((1.0 + 0.3 * i) * (-1.0) ** i for i in range(self.size))
            if cotangent is None
            else _input_vector("cotangent", cotangent, self.size)
        )
        tangent = self.tangent_vector(d)
        adjoint = self.adjoint_vector(w)
        if tangent.dz is None or adjoint.gradient is None:
            status = tangent.status if tangent.dz is None else adjoint.status
            return DotTestResult(status, None, None, None, tol)
        # J d = dz, and the adjoint gradient with Q_theta = 0 is
        # -R_theta' K^-T w = J' w.
        left = _dot(w, tangent.dz)
        right = _dot(adjoint.gradient, d)
        scale = math.fsum(
            abs(a * b) for a, b in zip(w, tangent.dz, strict=True)
        ) + math.fsum(abs(g * x) for g, x in zip(adjoint.gradient, d, strict=True))
        diff = _scaled(abs(left - right), scale)
        status = _CONVERGED if diff <= tol else "breakdown"
        return DotTestResult(status, left, right, diff, tol)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _input_matrix(name: str, values: object, *, rows: int | None = None) -> Matrix:
    """Return a finite non-empty rectangular matrix for an argument.

    Args:
        name: Argument name for the message.
        values: Candidate rows.
        rows: Required row count, or ``None``.

    Returns:
        The matrix as float tuples.

    Raises:
        SolutionDerivativeInputError: On any shape or finiteness problem.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if not _is_sequence(values) or len(values) == 0:  # type: ignore[arg-type]
        raise SolutionDerivativeInputError(
            f"{name} must be a non-empty sequence of rows"
        )
    assert isinstance(values, Sequence)
    if rows is not None and len(values) != rows:
        raise SolutionDerivativeInputError(f"{name} must have {rows} rows")
    out = tuple(_input_vector(name, row) for row in values)
    width = len(out[0])
    if width == 0 or any(len(row) != width for row in out):
        raise SolutionDerivativeInputError(f"{name} must be rectangular and non-empty")
    return out


# ---------------------------------------------------------------------------
# KKT record, problem callbacks and active-set classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KKTPoint:
    """A caller-supplied record of a solution of a parametric problem.

    Attributes:
        x: Primal point (length ``n``).
        theta: Parameters (length ``p``).
        equality_multipliers: ``lambda`` for ``L = f + lambda' c + nu' g``.
        inequality_multipliers: ``nu >= 0`` for every inequality row.

    References:
        [EQ-IMPL-KKT-001].

    """

    x: tuple[float, ...]
    theta: tuple[float, ...]
    equality_multipliers: tuple[float, ...] = ()
    inequality_multipliers: tuple[float, ...] = ()


@dataclass(frozen=True)
class ParametricKKTProblem:
    """Dense callables that describe a parametric constrained problem.

    All callables take the primal point ``x`` and the parameters ``theta`` as
    tuples (and the multipliers where stated) and return tuples of floats
    (matrices as tuples of rows). Equality callables may be ``None`` for no
    equality constraints, and likewise the inequality callables.

    Attributes:
        gradient: ``grad_x f(x, theta)`` (length ``n``).
        lagrangian_hessian: ``(x, lambda, nu, theta) -> grad_xx L`` (``n x n``,
            symmetric) with the inactive ``nu`` passed as zero.
        lagrangian_mixed: ``(x, lambda, nu, theta) -> d grad_x L / d theta``
            (``n x p``), including the ``theta`` dependence of the constraint
            gradients weighted by the multipliers.
        equality: ``c(x, theta)`` (length ``m``).
        equality_jacobian: ``J_c`` (``m x n``).
        equality_theta: ``c_theta`` (``m x p``).
        inequality: ``g(x, theta)`` (length ``q``).
        inequality_jacobian: ``J_g`` (``q x n``).
        inequality_theta: ``g_theta`` (``q x p``).

    References:
        [EQ-IMPL-KKT-001].

    """

    gradient: Callable[[Vector, Vector], Sequence[float]]
    lagrangian_hessian: Callable[
        [Vector, Vector, Vector, Vector], Sequence[Sequence[float]]
    ]
    lagrangian_mixed: Callable[
        [Vector, Vector, Vector, Vector], Sequence[Sequence[float]]
    ]
    equality: Callable[[Vector, Vector], Sequence[float]] | None = None
    equality_jacobian: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = (
        None
    )
    equality_theta: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = None
    inequality: Callable[[Vector, Vector], Sequence[float]] | None = None
    inequality_jacobian: (
        Callable[[Vector, Vector], Sequence[Sequence[float]]] | None
    ) = None
    inequality_theta: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = (
        None
    )


@dataclass(frozen=True)
class ActiveSetClassification:
    """Classification of the inequality rows by scaled margins.

    A row is *active* if ``-g/p <= active_tolerance`` and ``nu/d >
    active_tolerance``; *inactive* if ``-g/p > active_tolerance`` and ``nu/d <=
    active_tolerance``; *weakly active* if both are within the tolerance;
    anything else (violated, negative multiplier, complementarity broken) is
    structurally invalid. ``p`` and ``d`` are the primal and dual scales.

    Attributes:
        status: ``"converged"`` (a clean strict classification),
            ``"nondifferentiable"`` (some row is weakly active) or
            ``"invalid_structure"``.
        reason: Empty or the cause.
        active: Strictly active row indices.
        inactive: Strictly inactive row indices.
        weakly_active: Weakly active row indices.
        primal_margins: Scaled ``-g_i / p_i`` for every row.
        dual_margins: Scaled ``nu_i / d_i`` for every row.
        active_tolerance: Threshold used on both margins.

    References:
        [EQ-IMPL-KKT-005].

    """

    status: str
    reason: str
    active: tuple[int, ...]
    inactive: tuple[int, ...]
    weakly_active: tuple[int, ...]
    primal_margins: tuple[float, ...]
    dual_margins: tuple[float, ...]
    active_tolerance: float


@_equation("EQ-IMPL-KKT-005")
@_scientific_method(
    "uncertis.classify_active_set", operation="numerics.implicit.active_set_status"
)
def classify_active_set(
    values: Sequence[float],
    multipliers: Sequence[float],
    primal_scales: Sequence[float],
    dual_scales: Sequence[float],
    *,
    active_tolerance: float = ACTIVE_SET_TOLERANCE,
) -> ActiveSetClassification:
    """Classify inequality rows ``g_i <= 0`` with multipliers ``nu_i >= 0``.

    Args:
        values: ``g_i`` at the solution.
        multipliers: ``nu_i``.
        primal_scales: Positive scales ``p_i`` of ``g_i``.
        dual_scales: Positive scales ``d_i`` of ``nu_i``.
        active_tolerance: Threshold on the scaled margins ``-g_i/p_i`` and
            ``nu_i/d_i``; it should be at least the accuracy of the solver.

    Returns:
        An :class:`ActiveSetClassification`. A weakly active row gives status
        ``"nondifferentiable"`` and a violated row, a multiplier below
        ``-active_tolerance`` or a row that is neither active nor inactive
        gives ``"invalid_structure"``.

    Raises:
        SolutionDerivativeInputError: On malformed arguments.

    Equation:
        [EQ-IMPL-KKT-005].

    References:
        [EQ-IMPL-KKT-005].

    """
    tol = _positive("active_tolerance", active_tolerance)
    g = _input_vector("values", values)
    nu = _input_vector("multipliers", multipliers, len(g))
    p = _input_vector("primal_scales", primal_scales, len(g))
    d = _input_vector("dual_scales", dual_scales, len(g))
    if any(s <= 0.0 for s in (*p, *d)):
        raise SolutionDerivativeInputError("scales must be positive")
    primal = tuple(-gi / pi for gi, pi in zip(g, p, strict=True))
    dual = tuple(ni / di for ni, di in zip(nu, d, strict=True))
    active: list[int] = []
    inactive: list[int] = []
    weak: list[int] = []
    problems: list[str] = []
    for i, (a, b) in enumerate(zip(primal, dual, strict=True)):
        if a < -tol:
            problems.append(f"row {i} is violated (scaled margin {a:.3e})")
        elif b < -tol:
            problems.append(f"row {i} has a negative multiplier (scaled {b:.3e})")
        elif a <= tol and b > tol:
            active.append(i)
        elif a > tol and b <= tol:
            inactive.append(i)
        elif a <= tol and b <= tol:
            weak.append(i)
        else:
            problems.append(
                f"row {i} is inactive in value (scaled {a:.3e}) but has a "
                f"multiplier (scaled {b:.3e}): complementarity fails"
            )
    if problems:
        status, reason = "invalid_structure", "; ".join(problems)
    elif weak:
        status = "nondifferentiable"
        reason = (
            f"inequality row(s) {tuple(weak)} are weakly active (multiplier and "
            "constraint value both within the tolerance); the solution map may "
            "have different one-sided derivatives there, and a classical "
            "derivative is not certified, so none is returned"
        )
    else:
        status, reason = _CONVERGED, ""
    return ActiveSetClassification(
        status, reason, tuple(active), tuple(inactive), tuple(weak), primal, dual, tol
    )


# ---------------------------------------------------------------------------
# KKT map
# ---------------------------------------------------------------------------


class KKTSolutionMap:
    """The linearized KKT map of one solution record, with its refusals.

    Build it with :func:`kkt_solution_map`. When ``status`` is not
    ``"converged"`` no derivative is available and every method returns the
    refusal; otherwise :meth:`jvp` and :meth:`vjp` use one factorization of
    the unregularized KKT matrix ``K``.

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-005].

    """

    @_equation("EQ-IMPL-KKT-001")
    def __init__(
        self,
        status: str,
        reason: str,
        certificate: SolutionDerivativeCertificate,
        inner: ImplicitSolutionMap | None,
        classification: ActiveSetClassification | None,
        sizes: tuple[int, int, int, int, int],
    ) -> None:
        """Store the pieces built by :func:`kkt_solution_map`.

        Args:
            status: Status of the map.
            reason: Cause of a refusal.
            certificate: Record-level certificate.
            inner: Dense map, or ``None`` if refused before it was built.
            classification: Active-set classification, if reached.
            sizes: ``(n, m, q, a, p)``.

        References:
            [EQ-IMPL-KKT-001].

        """
        self.status = status
        self.reason = reason
        self._certificate = certificate
        self.inner = inner
        self.classification = classification
        self.n, self.m, self.q, self.a, self.p = sizes

    @property
    @_equation("EQ-IMPL-KKT-001")
    def certificate(self) -> SolutionDerivativeCertificate:
        """Return the certificate with the current factorization and solve counts.

        Returns:
            The record-level certificate.

        References:
            [EQ-IMPL-KKT-001].

        """
        if self.inner is None:
            return self._certificate
        return replace(
            self._certificate,
            factorizations=self.inner.factorizations,
            solves=self.inner.solves,
            auxiliary_solves=self.inner.auxiliary_solves,
        )

    @_equation("EQ-IMPL-KKT-005")
    def _active_rows(self) -> tuple[int, ...]:
        """Return the strictly active inequality indices.

        Returns:
            The indices in increasing order.

        References:
            [EQ-IMPL-KKT-005].

        """
        return self._certificate.active

    @_equation("EQ-IMPL-KKT-001")
    def jvp(self, direction: Sequence[float]) -> SolutionTangent:
        """Return ``(dx, dlambda, dnu)`` along a parameter direction.

        Args:
            direction: ``d`` of length ``p``.

        Returns:
            A :class:`SolutionTangent`. ``dnu`` has one entry per inequality
            row, zero for the inactive rows.

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-KKT-001].

        References:
            [EQ-IMPL-KKT-001].

        """
        if self.inner is None or self.status != _CONVERGED:
            _input_vector("direction", direction, self.p)
            cert = replace(self.certificate, status=self.status, reason=self.reason)
            return SolutionTangent(
                self.status, self.reason, None, None, None, None, cert
            )
        result = self.inner.tangent_vector(direction)
        cert = replace(
            self.certificate,
            status=result.status,
            reason=result.reason,
            tangent_residual=result.certificate.tangent_residual,
        )
        if result.dz is None:
            return replace(result, certificate=cert)
        dz = result.dz
        dx = dz[: self.n]
        dlam = dz[self.n : self.n + self.m]
        dnu_active = dz[self.n + self.m :]
        dnu = [0.0] * self.q
        for slot, row in enumerate(self._active_rows()):
            dnu[row] = dnu_active[slot]
        return SolutionTangent(_CONVERGED, "", dz, dx, dlam, tuple(dnu), cert)

    @_equation("EQ-IMPL-KKT-002")
    def vjp(
        self,
        goal_x: Sequence[float],
        goal_lambda: Sequence[float] | None = None,
        goal_nu: Sequence[float] | None = None,
        goal_theta: Sequence[float] | None = None,
    ) -> SolutionAdjoint:
        """Return the total gradient of an outer goal ``Q(x, lambda, nu, theta)``.

        Args:
            goal_x: ``Q_x`` (length ``n``).
            goal_lambda: ``Q_lambda`` (length ``m``; zeros if ``None``).
            goal_nu: ``Q_nu`` for every inequality row (length ``q``; zeros if
                ``None``); the entries of inactive rows do not contribute
                because those multipliers are zero in a neighbourhood.
            goal_theta: Explicit ``Q_theta`` (length ``p``; zeros if ``None``).

        Returns:
            A :class:`SolutionAdjoint` with ``gradient = Q_theta - R_theta' a``;
            a goal with a NaN or infinite entry returns status ``"nonfinite"``.

        Raises:
            SolutionDerivativeInputError: On a goal of the wrong length or
                type.

        Equation:
            [EQ-IMPL-KKT-002].

        References:
            [EQ-IMPL-KKT-002].

        """
        for name, goal in (
            ("goal_x", goal_x),
            ("goal_lambda", goal_lambda),
            ("goal_nu", goal_nu),
            ("goal_theta", goal_theta),
        ):
            if goal is not None and _has_nonfinite(goal):
                reason = f"{name} is not finite"
                cert = replace(self.certificate, status="nonfinite", reason=reason)
                return SolutionAdjoint("nonfinite", reason, None, None, cert)
        qx = _input_vector("goal_x", goal_x, self.n)
        ql = (
            (0.0,) * self.m
            if goal_lambda is None
            else _input_vector("goal_lambda", goal_lambda, self.m)
        )
        qn = (
            (0.0,) * self.q
            if goal_nu is None
            else _input_vector("goal_nu", goal_nu, self.q)
        )
        qt = (
            (0.0,) * self.p
            if goal_theta is None
            else _input_vector("goal_theta", goal_theta, self.p)
        )
        if self.inner is None or self.status != _CONVERGED:
            cert = replace(self.certificate, status=self.status, reason=self.reason)
            return SolutionAdjoint(self.status, self.reason, None, None, cert)
        qz = (*qx, *ql, *(qn[row] for row in self._active_rows()))
        result = self.inner.adjoint_vector(qz, qt)
        cert = replace(
            self.certificate,
            status=result.status,
            reason=result.reason,
            adjoint_residual=result.certificate.adjoint_residual,
        )
        return replace(result, certificate=cert)

    @_equation("EQ-IMPL-KKT-004")
    def dot_test(self, *, tolerance: float = 1e-9) -> DotTestResult:
        """Check the tangent-adjoint dot identity on the KKT map.

        Args:
            tolerance: Accepted scaled difference.

        Returns:
            A :class:`DotTestResult`; a refused map returns its status.

        Equation:
            [EQ-IMPL-KKT-004].

        References:
            [EQ-IMPL-KKT-004].

        """
        if self.inner is None or self.status != _CONVERGED:
            return DotTestResult(self.status, None, None, None, tolerance)
        return self.inner.dot_test(tolerance=tolerance)


@_equation("EQ-IMPL-KKT-003")
def _fmt(value: float | None) -> str:
    """Format an optional scaled residual for a message.

    Args:
        value: Residual or ``None``.

    Returns:
        Scientific notation, or a note for ``None``.

    References:
        No mathematical equation is evaluated. [EQ-IMPL-KKT-003].

    """
    return "n/a (no constraint terms)" if value is None else f"{value:.3e}"


@_equation("EQ-IMPL-KKT-003")
def _has_nonfinite(values: object) -> bool:
    """Return whether a sequence of numbers holds a NaN or an infinity.

    Args:
        values: Candidate sequence.

    Returns:
        ``True`` if some real entry is not finite.

    References:
        No mathematical equation is evaluated. [EQ-IMPL-KKT-003].

    """
    if not _is_sequence(values):
        return False
    return any(
        isinstance(v, int | float) and not isinstance(v, bool) and not math.isfinite(v)
        for v in values  # type: ignore[attr-defined]
    )


@_equation("EQ-IMPL-KKT-003")
def _primal_scale(row: Sequence[float], x_size: float) -> float:
    """Return the default scale of a constraint value ``max(1, |J_i|_1 max(|x|, 1))``.

    Args:
        row: Jacobian row of the constraint.
        x_size: ``|x|_inf``.

    Returns:
        A positive scale.

    References:
        [EQ-IMPL-KKT-003].

    """
    return max(1.0, math.fsum(abs(v) for v in row) * max(x_size, 1.0))


@_equation("EQ-IMPL-KKT-001")
@_equation("EQ-IMPL-KKT-003")
@_equation("EQ-IMPL-KKT-005")
@_scientific_method(
    "uncertis.kkt_solution_map", operation="numerics.implicit.kkt_solution_derivative"
)
def kkt_solution_map(
    problem: ParametricKKTProblem,
    point: KKTPoint,
    *,
    tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE,
    active_tolerance: float = ACTIVE_SET_TOLERANCE,
    kkt_tolerance: float = KKT_RECORD_TOLERANCE,
    require_second_order: bool = True,
    primal_scales: Sequence[float] | None = None,
    dual_scales: Sequence[float] | None = None,
    max_condition: float | None = None,
    solution_floor: float = KKT_SOLUTION_FLOOR,
) -> KKTSolutionMap:
    """Build the linearized KKT map of a solution record, or refuse.

    The record is first checked as a KKT point (scaled stationarity, equality
    violation, inequality violation, dual sign and complementarity all within
    ``kkt_tolerance``; the stationarity scale is the size of the constraint
    terms that cancel the gradient, with no unit floor, and without constraint
    terms the Newton correction below is the stationarity test), then the
    inequality rows are classified by
    :func:`classify_active_set`, and only for a strictly complementary active
    set is ``K = [[grad_xx L, Jc', JA'], [Jc, 0, 0], [JA, 0, 0]]`` assembled and
    factored (symmetric indefinite factorization, no regularization).

    Args:
        problem: The callables.
        point: The solution record.
        tolerance: Accepted scaled residual of every solve of the map.
        active_tolerance: Threshold of the active-set classification.
        kkt_tolerance: Accepted scaled residual of the record.
        require_second_order: Refuse (``"unsupported"``) a point whose ``K``
            has not the inertia ``(n, m + a, 0)`` of a strict local
            minimizer; set ``False`` to differentiate a saddle or maximizer
            of the same KKT map.
        primal_scales: Positive scales of the inequality values (default
            ``max(1, |J_i|_1 max(|x|_inf, 1))``, which assumes a primal point
            of unit scale).
        dual_scales: Positive scales of the inequality multipliers (default
            ``max(|grad f|, |Jc' lambda|, |Jg' nu|)_inf / |J_i|_inf``, the
            size of the stationarity terms per unit of the row gradient, with
            no unit floor, so that multiplying the objective by a constant
            changes neither the classification nor the derivative of ``x``;
            ``1`` if all those terms vanish).
        max_condition: If given, a condition estimate above it refuses the
            map as ``singular`` (default ``None``: no limit; the estimate is
            a lower bound, so the refusal is conservative only in one
            direction).
        solution_floor: Floor of ``max(|x|_inf, floor)`` in the Newton
            correction test ``|K^-1 R|_x <= kkt_tolerance max(|x|_inf, floor)``
            that refuses a record whose primal point is not close to a
            solution relative to its own size.

    Returns:
        A :class:`KKTSolutionMap`; check ``status`` before using it.

    Raises:
        SolutionDerivativeInputError: On a malformed record or tolerance.

    Equation:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-005].

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-003], [EQ-IMPL-KKT-005].

    """
    known_number(solution_floor, "solution_floor")
    if max_condition is not None:
        known_number(max_condition, "max_condition")
    tol = _positive("tolerance", tolerance)
    act_tol = _positive("active_tolerance", active_tolerance)
    kkt_tol = _positive("kkt_tolerance", kkt_tolerance)
    x = _input_vector("x", point.x)
    theta = _input_vector("theta", point.theta)
    lam = _input_vector("equality_multipliers", point.equality_multipliers)
    nu = _input_vector("inequality_multipliers", point.inequality_multipliers)
    n, p, m, q = len(x), len(theta), len(lam), len(nu)
    if n == 0 or p == 0:
        raise SolutionDerivativeInputError("x and theta must be non-empty")
    if m > 0 and (
        problem.equality is None
        or problem.equality_jacobian is None
        or problem.equality_theta is None
    ):
        raise SolutionDerivativeInputError("equality callables are required for lambda")
    if q > 0 and (
        problem.inequality is None
        or problem.inequality_jacobian is None
        or problem.inequality_theta is None
    ):
        raise SolutionDerivativeInputError("inequality callables are required for nu")

    def refuse(status: str, reason: str, **fields: Any) -> KKTSolutionMap:
        """Return a refused map with a certificate.

        Args:
            status: Refusal status.
            reason: Cause.
            **fields: Certificate fields known so far.

        Returns:
            The refused map.

        References:
            [EQ-IMPL-KKT-001].

        """
        cert = SolutionDerivativeCertificate(
            status=status, reason=reason, tolerance=tol, **fields
        )
        return KKTSolutionMap(status, reason, cert, None, None, (n, m, q, 0, p))

    try:
        grad = _callback_vector("gradient", problem.gradient(x, theta), n)
        c_val: Vector = ()
        jc: Matrix = ()
        c_theta: Matrix = ()
        if m:
            assert (
                problem.equality
                and problem.equality_jacobian
                and problem.equality_theta
            )
            c_val = _callback_vector("equality", problem.equality(x, theta), m)
            jc = _callback_matrix(
                "equality_jacobian", problem.equality_jacobian(x, theta), m, n
            )
            c_theta = _callback_matrix(
                "equality_theta", problem.equality_theta(x, theta), m, p
            )
        g_val: Vector = ()
        jg: Matrix = ()
        g_theta: Matrix = ()
        if q:
            assert (
                problem.inequality
                and problem.inequality_jacobian
                and problem.inequality_theta
            )
            g_val = _callback_vector("inequality", problem.inequality(x, theta), q)
            jg = _callback_matrix(
                "inequality_jacobian", problem.inequality_jacobian(x, theta), q, n
            )
            g_theta = _callback_matrix(
                "inequality_theta", problem.inequality_theta(x, theta), q, p
            )
    except _Refusal as refusal:
        return refuse(refusal.status, refusal.reason)

    x_size = _norm_inf(x)
    # --- KKT residuals of the record, scaled -------------------------------
    jc_t_lam = _rmatvec(jc, lam) if m else (0.0,) * n
    jg_t_nu = _rmatvec(jg, nu) if q else (0.0,) * n
    stationarity = [grad[i] + jc_t_lam[i] + jg_t_nu[i] for i in range(n)]
    # With constraint terms present the stationarity residual is compared with
    # the size of the terms that cancel. Without them the gradient is itself
    # the residual and has no scale of its own: the Newton correction below is
    # the test then, and the field is None.
    # The same holds when the terms are at the level of rounding noise (a
    # multiplier of 1e-12 against a gradient of 1e-12): a ratio of two noise
    # quantities is not a test, and the Newton correction decides.
    constraint_terms = max(_norm_inf(jc_t_lam), _norm_inf(jg_t_nu))
    stat_scale = max(constraint_terms, _norm_inf(grad))
    eq_scales = [_primal_scale(row, x_size) for row in jc]
    ineq_p = (
        _input_vector("primal_scales", primal_scales, q)
        if primal_scales is not None
        else tuple(_primal_scale(row, x_size) for row in jg)
    )
    terms = max(_norm_inf(grad), _norm_inf(jc_t_lam), _norm_inf(jg_t_nu))
    ineq_d = (
        _input_vector("dual_scales", dual_scales, q)
        if dual_scales is not None
        else tuple(
            terms / _norm_inf(row) if terms > 0.0 and _norm_inf(row) > 0.0 else 1.0
            for row in jg
        )
    )
    fields: dict[str, Any] = {
        "stationarity": (
            _norm_inf(stationarity) / stat_scale
            if constraint_terms > 0.0 and stat_scale > _STATIONARITY_NOISE_FLOOR
            else None
        ),
        "equality_violation": max(
            (abs(v) / s for v, s in zip(c_val, eq_scales, strict=True)), default=0.0
        ),
        "inequality_violation": max(
            (max(v, 0.0) / s for v, s in zip(g_val, ineq_p, strict=True)), default=0.0
        ),
        "dual_sign_violation": max(
            (max(-v, 0.0) / s for v, s in zip(nu, ineq_d, strict=True)), default=0.0
        ),
        "complementarity": max(
            (
                abs(v * w) / (s * t)
                for v, w, s, t in zip(nu, g_val, ineq_p, ineq_d, strict=True)
            ),
            default=0.0,
        ),
    }
    worst = max(
        fields["stationarity"] or 0.0,
        fields["equality_violation"],
        fields["inequality_violation"],
        fields["dual_sign_violation"],
        fields["complementarity"],
    )
    if not worst <= kkt_tol:
        return refuse(
            "unsupported",
            f"the record is not a KKT point to the tolerance {kkt_tol:.1e} "
            f"(scaled stationarity {_fmt(fields['stationarity'])}, equality "
            f"{fields['equality_violation']:.3e}, inequality "
            f"{fields['inequality_violation']:.3e}, dual sign "
            f"{fields['dual_sign_violation']:.3e}, complementarity "
            f"{fields['complementarity']:.3e}); the derivative of an "
            "unconverged iterate is not the derivative of the solution map",
            **fields,
        )
    # --- active set -------------------------------------------------------
    classification = classify_active_set(
        g_val, nu, ineq_p, ineq_d, active_tolerance=act_tol
    )
    active = classification.active
    margins: dict[str, Any] = {
        "active": active,
        "weakly_active": classification.weakly_active,
        "min_active_dual_margin": min(
            (classification.dual_margins[i] for i in active), default=None
        ),
        "min_inactive_primal_margin": min(
            (classification.primal_margins[i] for i in classification.inactive),
            default=None,
        ),
    }
    if classification.status != _CONVERGED:
        cert = SolutionDerivativeCertificate(
            status=classification.status,
            reason=classification.reason,
            tolerance=tol,
            **fields,
            **margins,
        )
        return KKTSolutionMap(
            classification.status,
            classification.reason,
            cert,
            None,
            classification,
            (n, m, q, len(active), p),
        )
    nu_eff = tuple(nu[i] if i in active else 0.0 for i in range(q))
    a = len(active)
    try:
        hess = _callback_matrix(
            "lagrangian_hessian",
            problem.lagrangian_hessian(x, lam, nu_eff, theta),
            n,
            n,
        )
        mixed = _callback_matrix(
            "lagrangian_mixed", problem.lagrangian_mixed(x, lam, nu_eff, theta), n, p
        )
    except _Refusal as refusal:
        return refuse(refusal.status, refusal.reason, **fields, **margins)
    asym = max(
        (abs(hess[i][j] - hess[j][i]) for i in range(n) for j in range(i)),
        default=0.0,
    )
    if asym > 1e-12 * max(1.0, _matrix_norm_inf(hess)):
        return refuse(
            "invalid_structure",
            f"lagrangian_hessian is not symmetric (asymmetry {asym:.3e})",
            **fields,
            **margins,
        )
    ja = tuple(jg[i] for i in active)
    stacked = (*jc, *ja)
    rows_total = n + m + a
    # Solved matrix: the library assembly. Check matrix: assembled here from
    # the blocks, a different code path, used for the residual tests.
    k_solved = assemble_kkt_matrix(hess, stacked if stacked else None)
    check = _block_kkt(hess, jc, ja)
    r_theta = (*mixed, *c_theta, *(g_theta[i] for i in active))
    inner = ImplicitSolutionMap(
        k_solved,
        r_theta,
        symmetric=True,
        check_jacobian_z=check,
        tolerance=tol,
        max_condition=max_condition,
    )
    status = inner.status
    reason = inner.reason
    second_order: bool | None = None
    if inner.inertia is not None and inner.inertia_reliable:
        second_order = inner.inertia == (n, m + a, 0)
    if status == _CONVERGED:
        if inner.inertia is not None and not inner.inertia_reliable:
            if require_second_order:
                status = "unsupported"
                reason = (
                    f"the inertia {inner.inertia} of K is not reliable (a pivot "
                    "is close to the zero threshold), so the second-order "
                    "condition cannot be confirmed; pass require_second_order="
                    "False to differentiate the stationary map anyway"
                )
        elif require_second_order and not second_order:
            status = "unsupported"
            reason = (
                f"K has inertia {inner.inertia}, not ({n}, {m + a}, 0): the point "
                "is not a strict local minimizer (the strong second-order "
                "condition fails); pass require_second_order=False to "
                "differentiate the stationary map"
            )
    if status == _CONVERGED:
        # Newton correction of the record with the factored K: R = (grad_x L,
        # c, g_A) at the record; a correction that is large against the size of
        # x means the record is not close to a solution of the KKT system.
        newton_rhs = (
            *(
                grad[i] + jc_t_lam[i] + math.fsum(nu[r] * jg[r][i] for r in active)
                for i in range(n)
            ),
            *c_val,
            *(g_val[r] for r in active),
        )
        try:
            delta = inner.newton_correction(newton_rhs)
        except (NumericallySingularError, ValueError) as error:
            status, reason = "singular", f"a solve with K failed: {error}"
        else:
            size = _norm_inf(delta[:n])
            limit = kkt_tol * max(x_size, solution_floor)
            if not size <= limit:
                status = "unsupported"
                reason = (
                    f"the Newton correction of the record has size {size:.3e}, "
                    f"above {limit:.3e} = kkt_tolerance times the size of x: the "
                    "record is not close to a solution of the KKT system, so its "
                    "derivative is not the derivative of the solution map"
                )
    cert = SolutionDerivativeCertificate(
        status=status,
        reason=reason,
        tolerance=tol,
        **fields,
        **margins,
        inertia=inner.inertia,
        inertia_reliable=inner.inertia_reliable,
        second_order_sufficient=second_order,
        condition_estimate=inner.condition_estimate,
        condition_method=CONDITION_METHOD
        if inner.condition_estimate is not None
        else "none",
        factorizations=inner.factorizations,
        solves=inner.solves,
        auxiliary_solves=inner.auxiliary_solves,
    )
    assert rows_total == inner.size
    return KKTSolutionMap(status, reason, cert, inner, classification, (n, m, q, a, p))


@_equation("EQ-IMPL-KKT-001")
def _block_kkt(hess: Matrix, jc: Matrix, ja: Matrix) -> Matrix:
    """Assemble ``[[H, Jc', JA'], [Jc, 0, 0], [JA, 0, 0]]`` from its blocks.

    Args:
        hess: ``grad_xx L`` (``n x n``).
        jc: Equality Jacobian (``m x n``, may be empty).
        ja: Active inequality Jacobian (``a x n``, may be empty).

    Returns:
        The assembled matrix, independent of the library assembly.

    References:
        [EQ-IMPL-KKT-001].

    """
    n = len(hess)
    jac = (*jc, *ja)
    total = n + len(jac)
    rows: list[Vector] = []
    for i in range(n):
        rows.append((*hess[i], *(jac[r][i] for r in range(len(jac)))))
    for r in range(len(jac)):
        rows.append((*jac[r], *((0.0,) * len(jac))))
    assert len(rows) == total
    return tuple(rows)


# ---------------------------------------------------------------------------
# Finite-difference re-solve validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FiniteDifferenceRow:
    """One step of a finite-difference study.

    Attributes:
        relative_step: The nominal step from the grid.
        step: ``h``: the relative step times ``max(1, |theta|_inf) / |d|_inf``.
        forward: ``(x(theta + h d) - x(theta)) / h``.
        backward: ``(x(theta) - x(theta - h d)) / h``.
        central: ``(x(theta + h d) - x(theta - h d)) / (2 h)``.
        one_sided_gap: ``|forward - backward|_inf``; large against ``h`` times
            the curvature means a kink or a switch of the active set.
        error: ``|central - reference|_inf`` or ``None`` without a reference.
        accepted: Whether both re-solves passed the ``accept`` and ``branch``
            checks; rejected rows are excluded from the plateau.

    References:
        [EQ-IMPL-KKT-006].

    """

    relative_step: float
    step: float
    forward: Vector
    backward: Vector
    central: Vector
    one_sided_gap: float
    error: float | None
    accepted: bool


@dataclass(frozen=True)
class FiniteDifferenceStudy:
    """Result of a step study of a solution derivative.

    Attributes:
        rows: One row per grid step.
        best_step: The accepted step with the smallest error (``None`` if no
            reference or no accepted row).
        best_error: Its error.
        plateau_steps: Relative steps of the contiguous run around the best
            step whose error is at most ``plateau_factor`` times the best.
        agrees: ``best_error <= tolerance max(1, |reference|_inf)``, or
            ``None`` without a reference.
        branch_consistent: ``False`` if some re-solve changed the branch.
        tolerance: The agreement tolerance.

    References:
        [EQ-IMPL-KKT-006].

    """

    rows: tuple[FiniteDifferenceRow, ...]
    best_step: float | None
    best_error: float | None
    plateau_steps: tuple[float, ...]
    agrees: bool | None
    branch_consistent: bool
    tolerance: float


@_equation("EQ-IMPL-KKT-006")
@_scientific_method(
    "uncertis.finite_difference_study",
    operation="numerics.implicit.derivative_resolve_check",
)
def finite_difference_study(
    solve: Callable[[Vector], Sequence[float]],
    theta: Sequence[float],
    direction: Sequence[float],
    *,
    reference: Sequence[float] | None = None,
    steps: Sequence[float] = FINITE_DIFFERENCE_STEPS,
    accept: Callable[[Vector, Vector], bool] | None = None,
    branch: Callable[[Vector, Vector], object] | None = None,
    tolerance: float = 1e-6,
    plateau_factor: float = 10.0,
) -> FiniteDifferenceStudy:
    """Compare an implicit derivative with re-solves on a step grid.

    The function ``solve`` must solve the perturbed problem from scratch (no
    warm start from the base solution unless the caller verifies the branch)
    to a residual several orders below the expected change ``h |dx|``. The
    helper does not call the implicit derivative; the caller supplies it as
    ``reference`` so that the comparison stays independent.

    Args:
        solve: ``theta -> x`` of the problem at ``theta``.
        theta: Base parameters.
        direction: Direction ``d``.
        reference: The implicit derivative ``dx`` along ``d`` to compare.
        steps: Relative step grid (default ``1e-1 ... 1e-7``).
        accept: Optional ``(theta, x) -> bool``; a re-solve for which it is
            false (not converged) excludes the row.
        branch: Optional ``(theta, x) -> hashable`` label such as the active
            set; a row whose perturbed solves have another label than the
            base solve is excluded and ``branch_consistent`` is ``False``.
        tolerance: Agreement tolerance relative to ``max(1, |reference|)``.
        plateau_factor: A step is on the plateau if its error is at most this
            multiple of the best error.

    Returns:
        A :class:`FiniteDifferenceStudy`.

    Raises:
        SolutionDerivativeInputError: On malformed arguments or a ``solve``
            that returns the wrong length or non-finite values.

    Equation:
        [EQ-IMPL-KKT-006].

    References:
        [EQ-IMPL-KKT-006].

    """
    base_theta = _input_vector("theta", theta)
    d = _input_vector("direction", direction, len(base_theta))
    grid = _input_vector("steps", steps)
    if not grid or any(s <= 0.0 for s in grid):
        raise SolutionDerivativeInputError("steps must be positive")
    tol = _positive("tolerance", tolerance)
    factor = _positive("plateau_factor", plateau_factor)
    d_size = _norm_inf(d)
    if d_size == 0.0:
        raise SolutionDerivativeInputError("direction must be nonzero")

    def run(point: Vector) -> Vector:
        """Re-solve at ``point`` and validate the result.

        Args:
            point: Parameters.

        Returns:
            The solution as floats.

        References:
            No mathematical equation is evaluated. [EQ-IMPL-KKT-006].

        """
        return _input_vector("solve result", solve(point))

    x0 = run(base_theta)
    ref = None if reference is None else _input_vector("reference", reference, len(x0))
    base_label = branch(base_theta, x0) if branch is not None else None
    base_ok = True if accept is None else bool(accept(base_theta, x0))
    scale_theta = max(1.0, _norm_inf(base_theta))
    rows: list[FiniteDifferenceRow] = []
    consistent = True
    for rel in grid:
        h = rel * scale_theta / d_size
        plus = tuple(t + h * v for t, v in zip(base_theta, d, strict=True))
        minus = tuple(t - h * v for t, v in zip(base_theta, d, strict=True))
        x_plus, x_minus = run(plus), run(minus)
        if len(x_plus) != len(x0) or len(x_minus) != len(x0):
            raise SolutionDerivativeInputError("solve must return a fixed length")
        ok = base_ok
        if accept is not None:
            ok = ok and bool(accept(plus, x_plus)) and bool(accept(minus, x_minus))
        if branch is not None and not (
            branch(plus, x_plus) == base_label and branch(minus, x_minus) == base_label
        ):
            ok = False
            consistent = False
        forward = tuple((a - b) / h for a, b in zip(x_plus, x0, strict=True))
        backward = tuple((b - a) / h for a, b in zip(x_minus, x0, strict=True))
        central = tuple(
            (a - b) / (2.0 * h) for a, b in zip(x_plus, x_minus, strict=True)
        )
        error = (
            None
            if ref is None
            else _norm_inf([c - r for c, r in zip(central, ref, strict=True)])
        )
        rows.append(
            FiniteDifferenceRow(
                rel,
                h,
                forward,
                backward,
                central,
                _norm_inf([f - b for f, b in zip(forward, backward, strict=True)]),
                error,
                ok,
            )
        )
    best_step: float | None = None
    best_error: float | None = None
    plateau: tuple[float, ...] = ()
    agrees: bool | None = None
    if ref is not None:
        usable = [i for i, r in enumerate(rows) if r.accepted and r.error is not None]
        if usable:
            best_i = min(usable, key=lambda i: rows[i].error or 0.0)
            best_error = rows[best_i].error
            best_step = rows[best_i].relative_step
            assert best_error is not None
            limit = factor * best_error
            lo = hi = best_i
            while lo - 1 in usable and (rows[lo - 1].error or 0.0) <= limit:
                lo -= 1
            while hi + 1 in usable and (rows[hi + 1].error or 0.0) <= limit:
                hi += 1
            plateau = tuple(rows[i].relative_step for i in range(lo, hi + 1))
            agrees = best_error <= tol * max(1.0, _norm_inf(ref))
    return FiniteDifferenceStudy(
        tuple(rows), best_step, best_error, plateau, agrees, consistent, tol
    )


# ---------------------------------------------------------------------------
# Bilevel wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InnerSolution:
    """Outcome of one inner solve, supplied by the caller's solver wrapper.

    Attributes:
        point: The solution record.
        converged: Whether the inner solver reports convergence.
        status: The inner solver's status (``"converged"`` only with
            ``converged`` true; anything else is propagated).
        evaluations: Objective evaluations the solve used (reported only).

    References:
        [EQ-IMPL-KKT-001].

    """

    point: KKTPoint
    converged: bool
    status: str
    evaluations: int = 0


@dataclass(frozen=True)
class BilevelResult:
    """Outer value and gradient of a bilevel evaluation.

    Attributes:
        status: ``"converged"``, or the refusal (the inner solver's status,
            ``"budget_exhausted"``, ``"nonfinite"``, or the map's refusal).
        reason: Empty or the cause.
        value: Outer value ``Q(x*, lambda*, nu*, theta)``.
        gradient: ``dQ/dtheta`` through the solution map.
        inner_status: Status reported by the inner solve.
        inner_solves: Inner solves done so far by the objective.
        adjoint_solves: Adjoint solves (linear systems) done so far.
        certificate: Certificate of the adjoint, if reached.

    References:
        [EQ-IMPL-KKT-002].

    """

    status: str
    reason: str
    value: float | None
    gradient: Vector | None
    inner_status: str
    inner_solves: int
    adjoint_solves: int
    certificate: SolutionDerivativeCertificate | None


class BilevelObjective:
    """Outer value and gradient through an inner constrained solve.

    The inner problem is solved afresh at every call, its record is turned
    into a :class:`KKTSolutionMap`, and the gradient is the adjoint formula
    of the converged solution; a solve that did not converge is never
    differentiated and its status is propagated. The outer value is
    evaluated at the converged inner point only. The inner solve must be
    accurate enough that the record passes ``kkt_tolerance``: the gradient is
    the derivative of the exact solution map, so its error is of the order of
    the inner accuracy times the sensitivity, and the outer finite-difference
    or optimizer tolerance must be looser than that.

    References:
        [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-005].

    """

    @_equation("EQ-IMPL-KKT-002")
    def __init__(
        self,
        inner_solve: Callable[[Vector], InnerSolution],
        problem: ParametricKKTProblem,
        outer_value: Callable[[KKTPoint], float],
        outer_gradient: Callable[
            [KKTPoint],
            tuple[Sequence[float], Sequence[float], Sequence[float], Sequence[float]],
        ],
        *,
        max_inner_solves: int | None = None,
        kkt_tolerance: float = KKT_RECORD_TOLERANCE,
        active_tolerance: float = ACTIVE_SET_TOLERANCE,
        require_second_order: bool = True,
        tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE,
        primal_scales: Sequence[float] | None = None,
        dual_scales: Sequence[float] | None = None,
        max_condition: float | None = None,
    ) -> None:
        """Store the pieces of the nested problem.

        Args:
            inner_solve: ``theta -> InnerSolution``.
            problem: Callables of the inner problem.
            outer_value: ``point -> Q``.
            outer_gradient: ``point -> (Q_x, Q_lambda, Q_nu, Q_theta)``.
            max_inner_solves: Budget of inner solves (``None`` for none).
            kkt_tolerance: Required accuracy of the inner record.
            active_tolerance: Active-set threshold.
            require_second_order: As in :func:`kkt_solution_map`.
            tolerance: Residual tolerance of the solves of the map.
            primal_scales: Passed to :func:`kkt_solution_map`.
            dual_scales: Passed to :func:`kkt_solution_map`.
            max_condition: Passed to :func:`kkt_solution_map`.

        Raises:
            SolutionDerivativeInputError: On a malformed budget.

        References:
            [EQ-IMPL-KKT-002].

        """
        if max_inner_solves is not None and (
            isinstance(max_inner_solves, bool)
            or not isinstance(max_inner_solves, int)
            or max_inner_solves < 0
        ):
            raise SolutionDerivativeInputError(
                "max_inner_solves must be a non-negative integer or None"
            )
        self._inner_solve = inner_solve
        self._problem = problem
        self._outer_value = outer_value
        self._outer_gradient = outer_gradient
        self._budget = max_inner_solves
        self._kkt_tolerance = kkt_tolerance
        self._active_tolerance = active_tolerance
        self._second_order = require_second_order
        self._map_options: dict[str, Any] = {
            "tolerance": tolerance,
            "primal_scales": primal_scales,
            "dual_scales": dual_scales,
            "max_condition": max_condition,
        }
        self.inner_solves = 0
        self.adjoint_solves = 0
        self.regularized_solves = 0

    @_equation("EQ-IMPL-KKT-002")
    def __call__(self, theta: Sequence[float]) -> BilevelResult:
        """Evaluate the outer value and gradient at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            A :class:`BilevelResult`.

        Raises:
            SolutionDerivativeInputError: On malformed ``theta``.

        Equation:
            [EQ-IMPL-KKT-002].

        References:
            [EQ-IMPL-KKT-002].

        """
        t = _input_vector("theta", theta)

        def result(
            status: str,
            reason: str,
            inner_status: str,
            value: float | None = None,
            gradient: Vector | None = None,
            certificate: SolutionDerivativeCertificate | None = None,
        ) -> BilevelResult:
            """Build a result with the current counts.

            Args:
                status: Result status.
                reason: Cause.
                inner_status: Inner status.
                value: Outer value.
                gradient: Outer gradient.
                certificate: Adjoint certificate.

            Returns:
                The result record.

            References:
                [EQ-IMPL-KKT-002].

            """
            return BilevelResult(
                status,
                reason,
                value,
                gradient,
                inner_status,
                self.inner_solves,
                self.adjoint_solves,
                certificate,
            )

        if self._budget is not None and self.inner_solves >= self._budget:
            return result(
                "budget_exhausted",
                f"the budget of {self._budget} inner solves is used up",
                "not run",
            )
        inner = self._inner_solve(t)
        self.inner_solves += 1
        if not inner.converged or inner.status != _CONVERGED:
            status = inner.status if inner.status != _CONVERGED else "invalid_structure"
            reason = (
                "the inner solve did not converge; an unconverged iterate is "
                "not differentiated"
                if inner.status != _CONVERGED
                else "the inner solve reports status converged with converged=False"
            )
            return result(status, reason, inner.status)
        if tuple(inner.point.theta) != t:
            return result(
                "invalid_structure",
                "the inner record is at theta "
                f"{tuple(inner.point.theta)}, not at the requested {t}",
                inner.status,
            )
        solution_map = kkt_solution_map(
            self._problem,
            inner.point,
            kkt_tolerance=self._kkt_tolerance,
            active_tolerance=self._active_tolerance,
            require_second_order=self._second_order,
            **self._map_options,
        )
        if solution_map.status != _CONVERGED:
            return result(
                solution_map.status,
                solution_map.reason,
                inner.status,
                certificate=solution_map.certificate,
            )
        value = self._outer_value(inner.point)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return result(
                "invalid_structure",
                "the outer value is not a real number",
                inner.status,
            )
        if not math.isfinite(value):
            return result("nonfinite", "the outer value is not finite", inner.status)
        try:
            qx, ql, qn, qt = self._outer_gradient(inner.point)
            parts = (*qx, *ql, *qn, *qt)
            if not all(
                isinstance(v, int | float)
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in parts
            ):
                return result(
                    "nonfinite", "the outer gradient is not finite", inner.status
                )
            adjoint = solution_map.vjp(qx, ql, qn, qt)
        except (SolutionDerivativeInputError, TypeError, ValueError) as error:
            return result(
                "invalid_structure",
                f"the outer gradient is malformed: {error}",
                inner.status,
            )
        self.adjoint_solves += 1
        return result(
            adjoint.status,
            adjoint.reason,
            inner.status,
            value=float(value) if adjoint.gradient is not None else None,
            gradient=adjoint.gradient,
            certificate=adjoint.certificate,
        )

    @_equation("EQ-IMPL-KKT-008")
    def approximate(
        self,
        theta: Sequence[float],
        *,
        regularization: float,
        weak_rows: str = "active",
    ) -> ApproximateBilevelResult:
        """Evaluate the outer value and a regularized gradient (opt-in, uncertified).

        The inner problem is solved afresh and an unconverged inner solve is never
        differentiated, exactly as in :meth:`BilevelObjective.__call__`; the call
        counts against the same budget. The record is then differentiated through
        :func:`regularized_kkt_solution_map`. The certified gradient of the same
        record is attached where it exists, so the difference is reported and not
        hidden. The ordinary call is unchanged and never regularizes.

        Where the certified route refuses, the gradient can be plainly wrong
        with nothing in the result showing it: on the quartic MI-34, whose
        parameter derivative of the residual vanishes at the solution, the
        regularized derivative is 0 against the true derivative 1, with
        ``solve_status="converged"``. ``solve_status`` reports only that the
        regularized linear system was solved.

        Args:
            theta: Parameters.
            regularization: Ridge parameter ``alpha > 0``.
            weak_rows: ``"active"`` or ``"inactive"``.

        Returns:
            An :class:`ApproximateBilevelResult`.

        Raises:
            SolutionDerivativeInputError: On malformed ``theta``,
                ``regularization`` or ``weak_rows``.

        Equation:
            [EQ-IMPL-KKT-008].

        References:
            [EQ-IMPL-KKT-008].

        """
        t = _input_vector("theta", theta)
        alpha = _positive("regularization", regularization)
        if weak_rows not in WEAK_ROW_POLICIES:
            raise SolutionDerivativeInputError(
                f"weak_rows must be one of {WEAK_ROW_POLICIES}"
            )

        def result(
            status: str,
            reason: str,
            inner_status: str,
            *,
            value: float | None = None,
            gradient: Vector | None = None,
            exact_status: str = "not run",
            exact_gradient: Vector | None = None,
            difference: float | None = None,
            certificate: RegularizedDerivativeCertificate | None = None,
        ) -> ApproximateBilevelResult:
            """Build a result with the current counts.

            Args:
                status: Solve status.
                reason: Cause.
                inner_status: Inner status.
                value: Outer value.
                gradient: Regularized gradient.
                exact_status: Status of the certified route.
                exact_gradient: Certified gradient.
                difference: Difference of the two gradients.
                certificate: Regularized certificate.

            Returns:
                The result record.

            References:
                [EQ-IMPL-KKT-008].

            """
            return ApproximateBilevelResult(
                status,
                reason,
                value,
                gradient,
                exact_status,
                exact_gradient,
                difference,
                alpha,
                weak_rows,
                inner_status,
                self.inner_solves,
                certificate,
            )

        budget = self._budget
        if budget is not None and self.inner_solves >= budget:
            return result(
                "budget_exhausted",
                f"the budget of {budget} inner solves is used up",
                "not run",
            )
        inner = self._inner_solve(t)
        self.inner_solves += 1
        if not inner.converged or inner.status != _CONVERGED:
            status = inner.status if inner.status != _CONVERGED else "invalid_structure"
            reason = (
                "the inner solve did not converge; an unconverged iterate is "
                "not differentiated"
                if inner.status != _CONVERGED
                else "the inner solve reports status converged with converged=False"
            )
            return result(status, reason, inner.status)
        if tuple(inner.point.theta) != t:
            return result(
                "invalid_structure",
                f"the inner record is at theta {tuple(inner.point.theta)}, not at "
                f"the requested {t}",
                inner.status,
            )
        rmap = regularized_kkt_solution_map(
            self._problem,
            inner.point,
            regularization=alpha,
            weak_rows=weak_rows,
            kkt_tolerance=self._kkt_tolerance,
            active_tolerance=self._active_tolerance,
            tolerance=self._map_options["tolerance"],
            primal_scales=self._map_options["primal_scales"],
            dual_scales=self._map_options["dual_scales"],
        )
        cert = rmap.certificate
        if rmap.solve_status != _CONVERGED:
            return result(
                rmap.solve_status,
                rmap.reason,
                inner.status,
                exact_status=cert.exact_status,
                certificate=cert,
            )
        value = self._outer_value(inner.point)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return result(
                "invalid_structure",
                "the outer value is not a real number",
                inner.status,
            )
        if not math.isfinite(value):
            return result("nonfinite", "the outer value is not finite", inner.status)
        try:
            qx, ql, qn, qt = self._outer_gradient(inner.point)
            parts = (*qx, *ql, *qn, *qt)
            if not all(
                isinstance(v, int | float)
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in parts
            ):
                return result(
                    "nonfinite", "the outer gradient is not finite", inner.status
                )
            adjoint = rmap.vjp(qx, ql, qn, qt)
        except (SolutionDerivativeInputError, TypeError, ValueError) as error:
            return result(
                "invalid_structure",
                f"the outer gradient is malformed: {error}",
                inner.status,
            )
        self.regularized_solves += 1
        return result(
            adjoint.solve_status,
            adjoint.reason,
            inner.status,
            value=float(value) if adjoint.gradient is not None else None,
            gradient=adjoint.gradient,
            exact_status=cert.exact_status,
            exact_gradient=adjoint.exact_gradient,
            difference=adjoint.exact_difference,
            certificate=adjoint.certificate,
        )


@dataclass(frozen=True)
class ApproximateBilevelResult:
    """Outer value and regularized (uncertified) gradient of a bilevel call.

    Returned by :meth:`BilevelObjective.approximate`. It has no ``status``
    that could read ``"converged"``: ``solve_status`` describes the inner solve
    and the regularized linear solve, ``certified`` is always ``False``.

    Attributes:
        solve_status: ``"converged"`` if a regularized gradient was computed,
            else the inner solver's status or the refusal.
        reason: Empty or the cause.
        value: Outer value at the converged inner point.
        gradient: Regularized outer gradient, or ``None``.
        exact_status: Status of the certified route on the same inner record.
        exact_gradient: Certified gradient if it exists, else ``None``.
        gradient_difference: ``|gradient - exact_gradient|_inf`` where both
            exist.
        regularization: The ridge parameter used.
        weak_rows: The policy for weakly active rows.
        inner_status: Status reported by the inner solve.
        inner_solves: Inner solves done so far by the objective.
        certificate: The :class:`RegularizedDerivativeCertificate`, if reached.

    References:
        [EQ-IMPL-KKT-008].

    """

    solve_status: str
    reason: str
    value: float | None
    gradient: Vector | None
    exact_status: str
    exact_gradient: Vector | None
    gradient_difference: float | None
    regularization: float
    weak_rows: str
    inner_status: str
    inner_solves: int
    certificate: RegularizedDerivativeCertificate | None

    @property
    @_equation("EQ-IMPL-KKT-008")
    def certified(self) -> bool:
        """Return ``False``: a regularized bilevel gradient is never certified.

        Returns:
            Always ``False``.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return False


# ---------------------------------------------------------------------------
# Opt-in Tikhonov-regularized approximation (never certified)
# ---------------------------------------------------------------------------

REGULARIZED_LABEL = "uncertified_regularized_approximation"
REGULARIZED_METHOD = (
    "Tikhonov-regularized KKT map: dz = -(K'K + alpha I)^-1 K' R_theta d, "
    "an approximation of the derivative of the solution map, not that derivative"
)
WEAK_ROW_POLICIES = ("active", "inactive")


@dataclass(frozen=True)
class RegularizedDerivativeCertificate:
    """Record of one regularized, uncertified derivative.

    This is deliberately not a :class:`SolutionDerivativeCertificate`: it has
    no ``status`` that could read ``"converged"``. ``certified`` is always
    ``False`` (a ``True`` is refused at construction) and ``label`` is
    :data:`REGULARIZED_LABEL`.

    Attributes:
        regularization: The ridge parameter ``alpha > 0`` of ``K'K + alpha I``.
        weak_rows: ``"active"`` or ``"inactive"``: how weakly active
            inequality rows were treated (a recorded choice of one side).
        active: Rows used as active constraints (strictly active rows, plus
            the weakly active ones under ``"active"``).
        weakly_active: Rows that are active in value and in multiplier.
        solve_status: ``"converged"`` if the regularized linear system was
            solved to its residual test (it says nothing about the
            derivative of the solution map), else the refusal status.
        reason: Empty or the cause of a refusal.
        exact_status: Status of the certified route on the same record
            (``"converged"`` if an exact derivative exists, else its
            refusal), or ``"not run"``.
        exact_reason: Reason of that refusal, if any.
        normal_residual: Scaled residual of the last regularized solve.
        solves: Regularized solves done so far.
        certified: Always ``False``.
        label: Always :data:`REGULARIZED_LABEL`.
        derivative_source: What was differentiated.
        assumptions: What the result does not assume or guarantee.

    References:
        [EQ-IMPL-KKT-008].

    """

    regularization: float
    weak_rows: str
    active: tuple[int, ...]
    weakly_active: tuple[int, ...]
    solve_status: str
    reason: str = ""
    exact_status: str = "not run"
    exact_reason: str = ""
    normal_residual: float | None = None
    solves: int = 0
    certified: bool = False
    label: str = REGULARIZED_LABEL
    derivative_source: str = REGULARIZED_METHOD
    assumptions: tuple[str, ...] = (
        "an approximation: the unregularized derivative may not exist",
        "weakly active rows are assigned to one side by the stated policy",
        "no second-order, rank or complementarity certificate is attached",
        "for a nonsingular K the error against the exact derivative is at most "
        "alpha |K^-1|_2^3 |R_theta d|_2, a bound that is not evaluated here "
        "(|K^-1| is not computed); where the exact derivative does not exist "
        "nothing bounds the error, and it can be O(1)",
    )

    @_equation("EQ-IMPL-KKT-008")
    def __post_init__(self) -> None:
        """Refuse a certificate that claims to be certified.

        Raises:
            ValueError: If ``certified`` is not ``False``.

        References:
            [EQ-IMPL-KKT-008].

        """
        if self.certified is not False:
            raise ValueError("a regularized derivative is never certified")


@dataclass(frozen=True)
class RegularizedTangent:
    """Regularized tangent along one direction (uncertified).

    Attributes:
        solve_status: ``"converged"`` for a solved regularized system (not a
            certification), else a refusal status.
        reason: Empty or the cause.
        dz: ``-(K'K + alpha I)^-1 K' R_theta d`` or ``None``.
        dx: Primal part, or ``None``.
        dlambda: Equality multiplier part, or ``None``.
        dnu: Inequality multiplier part for every row (zero for rows that are
            not used as active), or ``None``.
        exact_dz: The certified tangent along the same direction, if the
            certified route accepted the record, else ``None``.
        exact_difference: ``|dz - exact_dz|_inf`` where both exist.
        certificate: The :class:`RegularizedDerivativeCertificate`.

    References:
        [EQ-IMPL-KKT-008].

    """

    solve_status: str
    reason: str
    dz: Vector | None
    dx: Vector | None
    dlambda: Vector | None
    dnu: Vector | None
    exact_dz: Vector | None
    exact_difference: float | None
    certificate: RegularizedDerivativeCertificate

    @property
    @_equation("EQ-IMPL-KKT-008")
    def certified(self) -> bool:
        """Return ``False``: a regularized tangent is never certified.

        Returns:
            Always ``False``.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return False


@dataclass(frozen=True)
class RegularizedAdjoint:
    """Regularized gradient of an outer goal (uncertified).

    Attributes:
        solve_status: As in :class:`RegularizedTangent`.
        reason: Empty or the cause.
        gradient: ``Q_theta - R_theta' a`` with ``a = K (K'K + alpha I)^-1 Q_z``
            or ``None``.
        exact_gradient: The certified gradient, if it exists, else ``None``.
        exact_difference: ``|gradient - exact_gradient|_inf`` where both exist.
        certificate: The :class:`RegularizedDerivativeCertificate`.

    References:
        [EQ-IMPL-KKT-008].

    """

    solve_status: str
    reason: str
    gradient: Vector | None
    exact_gradient: Vector | None
    exact_difference: float | None
    certificate: RegularizedDerivativeCertificate

    @property
    @_equation("EQ-IMPL-KKT-008")
    def certified(self) -> bool:
        """Return ``False``: a regularized gradient is never certified.

        Returns:
            Always ``False``.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return False


@_equation("EQ-IMPL-KKT-008")
def _stacked_ridge(matrix: Matrix, alpha: float) -> Matrix:
    """Return ``[M; sqrt(alpha) I]``, the stacked matrix of the ridge problem.

    ``min |M y - b|^2 + alpha |y|^2`` is the least-squares problem of this
    ``2N x N`` matrix against ``(b, 0)``; its Householder QR solves it without
    forming ``M'M + alpha I``, whose condition number is the square of that of
    the stacked matrix.

    Args:
        matrix: Square matrix ``M`` as rows.
        alpha: Ridge parameter.

    Returns:
        The stacked matrix.

    References:
        [EQ-IMPL-KKT-008].

    """
    size = len(matrix)
    root = math.sqrt(alpha)
    ridge = tuple(
        tuple(root if i == j else 0.0 for j in range(size)) for i in range(size)
    )
    return (*(tuple(row) for row in matrix), *ridge)


class RegularizedKKTMap:
    """Tikhonov-regularized linearized KKT map of one record (uncertified).

    Build it with :func:`regularized_kkt_solution_map`. For a matrix ``K`` and
    a ridge parameter ``alpha > 0`` the regularized tangent is ``dz = -(K'K +
    alpha I)^-1 K' R_theta d`` and the regularized gradient of a goal is
    ``Q_theta - R_theta' a`` with ``a = K (K'K + alpha I)^-1 Q_z``; the two
    satisfy the dot-product identity exactly. The normal matrix is symmetric
    positive definite, so a regularized solve exists also where ``K`` is
    singular (dependent active rows, a zero reduced Hessian, a weakly active
    row treated as active), and as ``alpha -> 0`` on a nonsingular ``K`` the
    result tends to ``-K^-1 R_theta d`` with an error at most ``alpha
    |K^-1|_2^3 |R_theta d|_2`` [EQ-IMPL-KKT-008]. Both solves are least-squares
    problems on the stacked matrix ``[K; sqrt(alpha) I]`` (Householder QR); the
    normal matrix is not formed, so its squared condition number is not paid.
    Nothing here is certified, and where the certified route refuses the
    result can be wrong by O(1) with nothing in it showing so: on the quartic
    MI-34 it returns 0 against the true derivative 1.

    References:
        [EQ-IMPL-KKT-008].

    """

    @_equation("EQ-IMPL-KKT-008")
    def __init__(
        self,
        certificate: RegularizedDerivativeCertificate,
        sizes: tuple[int, int, int, int, int],
        active: tuple[int, ...],
        matrices: tuple[Matrix, Matrix] | None,
        exact: KKTSolutionMap | None,
        tolerance: float,
    ) -> None:
        """Store the pieces built by :func:`regularized_kkt_solution_map`.

        Args:
            certificate: Record-level certificate.
            sizes: ``(n, m, q, a, p)``.
            active: Rows used as active constraints.
            matrices: ``(K, R_theta)`` or ``None`` for a refused map.
            exact: The certified map of the same record, if it was built.
            tolerance: Accepted scaled residual of a regularized solve.

        References:
            [EQ-IMPL-KKT-008].

        """
        self._certificate = certificate
        self.n, self.m, self.q, self.a, self.p = sizes
        self.active = active
        self._matrices = matrices
        self._exact = exact
        self.tolerance = tolerance
        self.regularization = certificate.regularization
        self.solves = 0
        self._factors: dict[str, Any] = {}
        self._last_residual: float | None = None

    @property
    @_equation("EQ-IMPL-KKT-008")
    def solve_status(self) -> str:
        """Return the status of the map build (``"converged"`` if usable).

        Returns:
            The solve status of the certificate.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return self._certificate.solve_status

    @property
    @_equation("EQ-IMPL-KKT-008")
    def reason(self) -> str:
        """Return the cause of a refusal (empty if usable).

        Returns:
            The reason text.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return self._certificate.reason

    @property
    @_equation("EQ-IMPL-KKT-008")
    def certified(self) -> bool:
        """Return ``False``: a regularized map is never certified.

        Returns:
            Always ``False``.

        References:
            [EQ-IMPL-KKT-008]. No equation is evaluated.

        """
        return False

    @property
    @_equation("EQ-IMPL-KKT-008")
    def certificate(self) -> RegularizedDerivativeCertificate:
        """Return the certificate with the current solve count and residual.

        Returns:
            The record.

        References:
            [EQ-IMPL-KKT-008].

        """
        return replace(
            self._certificate, solves=self.solves, normal_residual=self._last_residual
        )

    @_equation("EQ-IMPL-KKT-008")
    def _refused(self, status: str, reason: str) -> RegularizedDerivativeCertificate:
        """Return the certificate of a refused solve.

        Args:
            status: Refusal status.
            reason: Cause.

        Returns:
            The certificate with that status.

        References:
            [EQ-IMPL-KKT-008].

        """
        return replace(self.certificate, solve_status=status, reason=reason)

    @_equation("EQ-IMPL-KKT-008")
    def _ridge_solve(self, side: str, rhs: Vector) -> tuple[Vector | None, str, str]:
        """Solve ``min |M y - rhs|^2 + alpha |y|^2`` by QR and test the residual.

        ``M`` is ``K`` for the tangent and ``K'`` for the adjoint: the
        tangent is ``-(K'K + alpha I)^-1 K' r``, the minimizer for ``M = K``
        and ``rhs = -r``; the adjoint ``K (K'K + alpha I)^-1 q`` equals
        ``(K K' + alpha I)^-1 K q``, the minimizer for ``M = K'`` and
        ``rhs = q``. The normal matrix ``M'M + alpha I`` is never formed.

        Args:
            side: ``"tangent"`` or ``"adjoint"``.
            rhs: Right-hand side.

        Returns:
            ``(y, status, reason)``; ``y`` is ``None`` unless the scaled
            normal-equation residual is within the tolerance.

        References:
            [EQ-IMPL-KKT-008].

        """
        assert self._matrices is not None
        k = self._matrices[0]
        matrix = k if side == "tangent" else _transpose(k)
        alpha = self.regularization
        self.solves += 1
        factor = self._factors.get(side)
        if factor is None:
            try:
                factor = householder_qr(
                    _stacked_ridge(matrix, alpha), rank_tolerance=1e-300
                )
            except ValueError as error:
                return None, "singular", f"the ridge factorization failed: {error}"
            self._factors[side] = factor
        if factor.rank_deficient:
            return None, "singular", "the stacked ridge matrix is rank deficient"
        try:
            y = tuple(factor.solve((*rhs, *((0.0,) * len(rhs)))))
        except ValueError as error:
            return None, "singular", f"the ridge solve failed: {error}"
        misfit = [u - v for u, v in zip(_matvec(matrix, y), rhs, strict=True)]
        normal = [
            u + alpha * v for u, v in zip(_rmatvec(matrix, misfit), y, strict=True)
        ]
        norm_m = _matrix_norm_inf(matrix)
        scale = norm_m * (norm_m * _norm_inf(y) + _norm_inf(rhs))
        scale += alpha * _norm_inf(y)
        self._last_residual = _scaled(_norm_inf(normal), scale)
        if not self._last_residual <= self.tolerance:
            return (
                None,
                "breakdown",
                f"regularized solve residual {self._last_residual:.3e} exceeds "
                f"the tolerance {self.tolerance:.3e}",
            )
        return y, _CONVERGED, ""

    @_equation("EQ-IMPL-KKT-008")
    def _tangent_z(self, d: Vector) -> tuple[Vector | None, str, str]:
        """Return the regularized ``dz`` along ``d``.

        Args:
            d: Parameter direction.

        Returns:
            ``(dz, status, reason)``.

        References:
            [EQ-IMPL-KKT-008].

        """
        assert self._matrices is not None
        r_theta = self._matrices[1]
        rhs = tuple(-v for v in _matvec(r_theta, d))
        y, status, reason = self._ridge_solve("tangent", rhs)
        if y is None:
            return None, status, reason
        return y, status, reason

    @_equation("EQ-IMPL-KKT-008")
    def _adjoint_gradient(
        self, qz: Vector, qt: Vector
    ) -> tuple[Vector | None, str, str]:
        """Return the regularized gradient ``Q_theta - R_theta' a``.

        Args:
            qz: ``Q_z``.
            qt: ``Q_theta``.

        Returns:
            ``(gradient, status, reason)``.

        References:
            [EQ-IMPL-KKT-008].

        """
        assert self._matrices is not None
        r_theta = self._matrices[1]
        a, status, reason = self._ridge_solve("adjoint", qz)
        if a is None:
            return None, status, reason
        rt_a = _rmatvec(r_theta, a)
        return tuple(q - r for q, r in zip(qt, rt_a, strict=True)), status, reason

    @_equation("EQ-IMPL-KKT-008")
    def jvp(self, direction: Sequence[float]) -> RegularizedTangent:
        """Return the regularized ``(dx, dlambda, dnu)`` along a direction.

        Args:
            direction: ``d`` of length ``p``.

        Returns:
            A :class:`RegularizedTangent`; ``exact_difference`` is set when
            the certified route accepted the same record.

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-KKT-008].

        References:
            [EQ-IMPL-KKT-008].

        """
        d = _input_vector("direction", direction, self.p)
        if self._matrices is None or self.solve_status != _CONVERGED:
            return RegularizedTangent(
                self.solve_status,
                self.reason,
                None,
                None,
                None,
                None,
                None,
                None,
                self.certificate,
            )
        dz, status, reason = self._tangent_z(d)
        if dz is None:
            return RegularizedTangent(
                status,
                reason,
                None,
                None,
                None,
                None,
                None,
                None,
                self._refused(status, reason),
            )
        dnu = [0.0] * self.q
        for slot, row in enumerate(self.active):
            dnu[row] = dz[self.n + self.m + slot]
        exact_dz: Vector | None = None
        difference: float | None = None
        if self._exact is not None and self._exact.status == _CONVERGED:
            exact_dz = self._exact.jvp(d).dz
            if exact_dz is not None and len(exact_dz) == len(dz):
                difference = _norm_inf(
                    [u - v for u, v in zip(dz, exact_dz, strict=True)]
                )
        return RegularizedTangent(
            _CONVERGED,
            "",
            dz,
            dz[: self.n],
            dz[self.n : self.n + self.m],
            tuple(dnu),
            exact_dz,
            difference,
            self.certificate,
        )

    @_equation("EQ-IMPL-KKT-008")
    def vjp(
        self,
        goal_x: Sequence[float],
        goal_lambda: Sequence[float] | None = None,
        goal_nu: Sequence[float] | None = None,
        goal_theta: Sequence[float] | None = None,
    ) -> RegularizedAdjoint:
        """Return the regularized gradient of an outer goal.

        Args:
            goal_x: ``Q_x`` (length ``n``).
            goal_lambda: ``Q_lambda`` (length ``m``; zeros if ``None``).
            goal_nu: ``Q_nu`` for every inequality row (length ``q``; zeros if
                ``None``); only the rows used as active contribute.
            goal_theta: Explicit ``Q_theta`` (length ``p``; zeros if ``None``).

        Returns:
            A :class:`RegularizedAdjoint`; a goal with a non-finite entry
            returns ``solve_status`` ``"nonfinite"``.

        Raises:
            SolutionDerivativeInputError: On a goal of the wrong length or
                type.

        Equation:
            [EQ-IMPL-KKT-008].

        References:
            [EQ-IMPL-KKT-008].

        """
        for name, goal in (
            ("goal_x", goal_x),
            ("goal_lambda", goal_lambda),
            ("goal_nu", goal_nu),
            ("goal_theta", goal_theta),
        ):
            if goal is not None and _has_nonfinite(goal):
                reason = f"{name} is not finite"
                return RegularizedAdjoint(
                    "nonfinite",
                    reason,
                    None,
                    None,
                    None,
                    self._refused("nonfinite", reason),
                )
        qx = _input_vector("goal_x", goal_x, self.n)
        ql = (
            (0.0,) * self.m
            if goal_lambda is None
            else _input_vector("goal_lambda", goal_lambda, self.m)
        )
        qn = (
            (0.0,) * self.q
            if goal_nu is None
            else _input_vector("goal_nu", goal_nu, self.q)
        )
        qt = (
            (0.0,) * self.p
            if goal_theta is None
            else _input_vector("goal_theta", goal_theta, self.p)
        )
        if self._matrices is None or self.solve_status != _CONVERGED:
            return RegularizedAdjoint(
                self.solve_status, self.reason, None, None, None, self.certificate
            )
        qz = (*qx, *ql, *(qn[row] for row in self.active))
        gradient, status, reason = self._adjoint_gradient(qz, qt)
        if gradient is None:
            return RegularizedAdjoint(
                status, reason, None, None, None, self._refused(status, reason)
            )
        exact_gradient: Vector | None = None
        difference: float | None = None
        if self._exact is not None and self._exact.status == _CONVERGED:
            exact_gradient = self._exact.vjp(qx, ql, qn, qt).gradient
            if exact_gradient is not None:
                difference = _norm_inf(
                    [u - v for u, v in zip(gradient, exact_gradient, strict=True)]
                )
        return RegularizedAdjoint(
            _CONVERGED,
            "",
            gradient,
            exact_gradient,
            difference,
            self.certificate,
        )

    @_equation("EQ-IMPL-KKT-008")
    def dot_test(self, *, tolerance: float = 1e-9) -> DotTestResult:
        """Check ``<w, J d> = <J' w, d>`` for the regularized map.

        The identity holds exactly for the regularized pair (``J = -(K'K +
        alpha I)^-1 K' R_theta``), so it tests the code, not the derivative.

        Args:
            tolerance: Accepted scaled difference.

        Returns:
            A :class:`DotTestResult`; a refused map returns its status.

        Equation:
            [EQ-IMPL-KKT-008].

        References:
            [EQ-IMPL-KKT-008].

        """
        tol = _positive("tolerance", tolerance)
        if self._matrices is None or self.solve_status != _CONVERGED:
            return DotTestResult(self.solve_status, None, None, None, tol)
        size = self.n + self.m + len(self.active)
        d = tuple((1.0 + 0.5 * j) * (-1.0) ** j for j in range(self.p))
        w = tuple((1.0 + 0.3 * i) * (-1.0) ** i for i in range(size))
        dz, status, _ = self._tangent_z(d)
        grad, status2, _ = self._adjoint_gradient(w, (0.0,) * self.p)
        if dz is None or grad is None:
            return DotTestResult(
                status if dz is None else status2, None, None, None, tol
            )
        left = _dot(w, dz)
        right = _dot(grad, d)
        scale = math.fsum(abs(a * b) for a, b in zip(w, dz, strict=True)) + math.fsum(
            abs(g * x) for g, x in zip(grad, d, strict=True)
        )
        diff = _scaled(abs(left - right), scale)
        return DotTestResult(
            _CONVERGED if diff <= tol else "breakdown", left, right, diff, tol
        )


@_equation("EQ-IMPL-KKT-007")
@_equation("EQ-IMPL-KKT-008")
def _regularized_record_test(
    problem: ParametricKKTProblem,
    x: Vector,
    theta: Vector,
    lam: Vector,
    nu_eff: Vector,
    active: tuple[int, ...],
    k: Matrix,
    hess: Matrix,
    jc: Matrix,
    jg: Matrix,
    alpha: float,
    options: dict[str, Any],
) -> str:
    """Test that a record the certified route did not test is close to a solution.

    The residual ``R = (grad_x L, c, g_A)`` of the record is corrected by the
    regularized Newton step ``delta = (K'K + alpha I)^-1 K' R`` (solved by the
    stacked least-squares problem, as in the map). For a KKT point ``R`` is at
    rounding level; for a record that is not stationary (a gradient that no
    multiplier cancels, also on a singular ``K``) ``delta`` is large. The
    primal part is compared with ``kkt_tolerance`` times the size of ``x`` and
    the multiplier part with ``kkt_tolerance`` times the size of the
    multipliers (both floored by ``solution_floor``).

    Args:
        problem: The callables.
        x: Primal point.
        theta: Parameters.
        lam: Equality multipliers.
        nu_eff: Inequality multipliers of the rows used (others zero).
        active: Rows used as active constraints.
        k: The KKT matrix of those rows.
        hess: The Lagrangian Hessian.
        jc: Equality Jacobian.
        jg: Inequality Jacobian.
        alpha: Ridge parameter.
        options: Tolerances of the call.

    Returns:
        Empty if the record passes, else the reason of the refusal.

    Raises:
        _Refusal: On malformed or non-finite callback output.

    References:
        [EQ-IMPL-KKT-007], [EQ-IMPL-KKT-008].

    """
    n, m, q = len(x), len(lam), len(nu_eff)
    grad = _callback_vector("gradient", problem.gradient(x, theta), n)
    c_val: Vector = ()
    g_val: Vector = ()
    if m:
        assert problem.equality
        c_val = _callback_vector("equality", problem.equality(x, theta), m)
    if q:
        assert problem.inequality
        g_val = _callback_vector("inequality", problem.inequality(x, theta), q)
    jc_t = _rmatvec(jc, lam) if m else (0.0,) * n
    jg_t = _rmatvec(jg, nu_eff) if q else (0.0,) * n
    rhs = (
        *(grad[i] + jc_t[i] + jg_t[i] for i in range(n)),
        *c_val,
        *(g_val[r] for r in active),
    )
    factor = householder_qr(_stacked_ridge(_transpose(k), alpha), rank_tolerance=1e-300)
    if factor.rank_deficient:
        return "the ridge factorization of the record test is rank deficient"
    # delta = argmin |K' delta - rhs|^2 + alpha |delta|^2 = (KK' + aI)^-1 K rhs,
    # the regularized Newton step of the (symmetric) KKT matrix.
    delta = factor.solve((*rhs, *((0.0,) * len(rhs))))
    floor = options["solution_floor"]
    kkt_tol = options["kkt_tolerance"]
    primal = _norm_inf(delta[:n])
    primal_limit = kkt_tol * max(_norm_inf(x), floor)
    if not primal <= primal_limit:
        return (
            f"the regularized Newton correction of the record has primal size "
            f"{primal:.3e}, above {primal_limit:.3e} = kkt_tolerance times the "
            "size of x: the record is not close to a solution of the KKT "
            "system, and regularization cannot repair that"
        )
    # Multiplier units, row by row and local to the support of the row. The
    # stationarity residual of a coordinate is judged against that
    # coordinate's own size |grad_i| + (|H| |x|)_i + (|J'| |mult|)_i, and a
    # constraint row inherits the largest such size over the coordinates it
    # touches, divided by its own infinity norm. A large Hessian entry in a
    # coordinate that no constraint row touches does not enlarge any limit.
    rows = (*jc, *(jg[r] for r in active))
    mults = (*lam, *(nu_eff[r] for r in active))
    size_i = [
        abs(grad[i])
        + math.fsum(abs(hess[i][c]) * abs(x[c]) for c in range(n))
        + math.fsum(abs(row[i]) * abs(mu) for row, mu in zip(rows, mults, strict=True))
        for i in range(n)
    ]
    for index, (row, mu) in enumerate(zip(rows, mults, strict=True)):
        norm = _norm_inf(row)
        local = (
            max((size_i[i] for i in range(n) if row[i] != 0.0), default=0.0) / norm
            if norm > 0.0
            else 0.0
        )
        limit = kkt_tol * max(abs(mu), local, floor)
        if not abs(delta[n + index]) <= limit:
            return (
                f"the regularized Newton correction of the record has multiplier "
                f"size {abs(delta[n + index]):.3e} for constraint row {index}, above "
                f"{limit:.3e} = kkt_tolerance times the local size of the "
                "multiplier: the record is not a KKT point"
            )
    return ""


@_equation("EQ-IMPL-KKT-008")
@_scientific_method(
    "uncertis.regularized_kkt_solution_map",
    operation="numerics.implicit.kkt_solution_derivative",
)
def regularized_kkt_solution_map(
    problem: ParametricKKTProblem,
    point: KKTPoint,
    *,
    regularization: float,
    weak_rows: str = "active",
    tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE,
    active_tolerance: float = ACTIVE_SET_TOLERANCE,
    kkt_tolerance: float = KKT_RECORD_TOLERANCE,
    primal_scales: Sequence[float] | None = None,
    dual_scales: Sequence[float] | None = None,
    solution_floor: float = KKT_SOLUTION_FLOOR,
) -> RegularizedKKTMap:
    """Build the opt-in regularized, uncertified KKT map of a record.

    The certified route :func:`kkt_solution_map` is run first on the same
    record (its status is kept in the certificate, and its derivative is the
    reference of the reported difference when it exists). The regularized map
    is then built whenever the record is a KKT point close to a solution and
    the rows could be classified: the certified route may have refused it as
    ``"singular"`` (``K`` singular), ``"nondifferentiable"`` (weakly active
    rows, assigned by ``weak_rows``) or ``"unsupported"`` for the second-order
    test only. Where the certified route stopped before its own
    Newton-correction test, this function runs a regularized one
    (``(K'K + alpha I)^-1 K' R`` for the residual ``R`` of the record) and
    refuses with ``"unsupported"`` a record that is not stationary or not close
    to a solution, also on a singular ``K`` or with no constraint term; a
    record with malformed or non-finite data is refused with the status of the
    certified route. The regularized system is solved by Householder QR of the
    stacked matrix ``[K; sqrt(alpha) I]``, never through ``K'K``.

    Where the certified route refuses, the result can be wrong by an amount of
    the order of the derivative itself with nothing in the result showing it:
    on the quartic MI-34, whose parameter derivative of the residual vanishes
    at the solution, it returns 0 against the true derivative 1, with
    ``solve_status="converged"``.

    Args:
        problem: The callables.
        point: The solution record.
        regularization: Ridge parameter ``alpha > 0`` of ``K'K + alpha I``.
        weak_rows: ``"active"`` (default) treats weakly active rows as active
            equality constraints, ``"inactive"`` drops them; either is one
            side of a possible kink and is recorded.
        tolerance: Accepted scaled residual of a regularized solve.
        active_tolerance: As in :func:`kkt_solution_map`.
        kkt_tolerance: As in :func:`kkt_solution_map`.
        primal_scales: As in :func:`kkt_solution_map`.
        dual_scales: As in :func:`kkt_solution_map`.
        solution_floor: As in :func:`kkt_solution_map`.

    Returns:
        A :class:`RegularizedKKTMap`; check ``solve_status`` before use. It is
        never certified.

    Raises:
        SolutionDerivativeInputError: On a malformed record, tolerance,
            ``regularization`` or ``weak_rows``.

    Equation:
        [EQ-IMPL-KKT-008].

    References:
        [EQ-IMPL-KKT-008].

    """
    known_number(solution_floor, "solution_floor")
    alpha = _positive("regularization", regularization)
    if weak_rows not in WEAK_ROW_POLICIES:
        raise SolutionDerivativeInputError(
            f"weak_rows must be one of {WEAK_ROW_POLICIES}"
        )
    tol = _positive("tolerance", tolerance)
    options: dict[str, Any] = {
        "tolerance": tol,
        "active_tolerance": active_tolerance,
        "kkt_tolerance": kkt_tolerance,
        "primal_scales": primal_scales,
        "dual_scales": dual_scales,
        "solution_floor": solution_floor,
    }
    exact = kkt_solution_map(problem, point, **options)
    probe = exact
    if exact.status != _CONVERGED:
        probe = kkt_solution_map(
            problem, point, require_second_order=False, max_condition=None, **options
        )
    n, p = len(point.x), len(point.theta)
    m, q = len(point.equality_multipliers), len(point.inequality_multipliers)
    sizes = (n, m, q, 0, p)
    base = RegularizedDerivativeCertificate(
        alpha,
        weak_rows,
        (),
        (),
        probe.status,
        probe.reason,
        exact_status=exact.status,
        exact_reason=exact.reason,
    )
    usable = probe.classification is not None and probe.status in (
        _CONVERGED,
        "singular",
        "nondifferentiable",
    )
    if not usable or probe.classification is None:
        return RegularizedKKTMap(base, sizes, (), None, None, tol)
    classification = probe.classification
    weak = classification.weakly_active
    rows = set(classification.active)
    if weak_rows == "active":
        rows |= set(weak)
    active = tuple(sorted(rows))
    x = tuple(float(v) for v in point.x)
    theta = tuple(float(v) for v in point.theta)
    lam = tuple(float(v) for v in point.equality_multipliers)
    nu = tuple(float(v) for v in point.inequality_multipliers)
    nu_eff = tuple(nu[i] if i in rows else 0.0 for i in range(q))
    try:
        hess = _callback_matrix(
            "lagrangian_hessian",
            problem.lagrangian_hessian(x, lam, nu_eff, theta),
            n,
            n,
        )
        mixed = _callback_matrix(
            "lagrangian_mixed", problem.lagrangian_mixed(x, lam, nu_eff, theta), n, p
        )
        jc: Matrix = ()
        c_theta: Matrix = ()
        if m:
            assert problem.equality_jacobian and problem.equality_theta
            jc = _callback_matrix(
                "equality_jacobian", problem.equality_jacobian(x, theta), m, n
            )
            c_theta = _callback_matrix(
                "equality_theta", problem.equality_theta(x, theta), m, p
            )
        jg: Matrix = ()
        g_theta: Matrix = ()
        if q:
            assert problem.inequality_jacobian and problem.inequality_theta
            jg = _callback_matrix(
                "inequality_jacobian", problem.inequality_jacobian(x, theta), q, n
            )
            g_theta = _callback_matrix(
                "inequality_theta", problem.inequality_theta(x, theta), q, p
            )
    except _Refusal as refusal:
        refused = replace(base, solve_status=refusal.status, reason=refusal.reason)
        return RegularizedKKTMap(refused, sizes, (), None, None, tol)
    ja = tuple(jg[i] for i in active)
    k = _block_kkt(hess, jc, ja)
    r_theta = (*mixed, *c_theta, *(g_theta[i] for i in active))
    if exact.status != _CONVERGED:
        # The certified route stopped before its Newton-correction test (it
        # runs only on a converged status), and the scaled stationarity test
        # is absent when no constraint term is nonzero. Run the closeness test
        # here, with the regularized correction.
        try:
            refusal_reason = _regularized_record_test(
                problem, x, theta, lam, nu_eff, active, k, hess, jc, jg, alpha, options
            )
        except _Refusal as refusal:
            refused = replace(base, solve_status=refusal.status, reason=refusal.reason)
            return RegularizedKKTMap(refused, sizes, (), None, None, tol)
        if refusal_reason:
            refused = replace(base, solve_status="unsupported", reason=refusal_reason)
            return RegularizedKKTMap(refused, sizes, (), None, None, tol)
    ready = replace(
        base,
        active=active,
        weakly_active=weak,
        solve_status=_CONVERGED,
        reason="",
    )
    return RegularizedKKTMap(
        ready,
        (n, m, q, len(active), p),
        active,
        (k, r_theta),
        exact if exact.status == _CONVERGED else None,
        tol,
    )


# ---------------------------------------------------------------------------
# Operator route: Krylov solves on a KKT operator, no dense matrix
# ---------------------------------------------------------------------------

OPERATOR_SOLUTION_TOLERANCE = 1e-8
OPERATOR_SINGULAR_TOLERANCE = 1e-10
OPERATOR_NOT_ESTABLISHED = "not established"
OPERATOR_SINGULAR_WITNESS = "witness of singularity"
OPERATOR_CONDITION_METHOD = (
    "2-norm lower bound in exact arithmetic: |K v|/|v| for the Lanczos Ritz "
    "vector of the largest eigenvalue of K^2 (a lower bound of sigma_max) over "
    "|K u|/|u| for that of the smallest (an upper bound of sigma_min); both "
    "are plain operator products, so the bound does not depend on the "
    "accuracy of the Lanczos run or of the Krylov solves"
)
OPERATOR_DERIVATIVE_SOURCE = (
    "implicit differentiation of the unregularized KKT map (matrix-free MINRES "
    "solves on the KKT operator)"
)
_OPERATOR_ASSUMPTIONS = (
    "KKT point to the stated tolerance",
    "K nonsingular (LICQ and nonsingular reduced Hessian): only a witness of "
    "singularity is searched for, nonsingularity is not proved",
    "second-order condition not checked (the inertia of an operator is not "
    "available matrix-free)",
    "strict complementarity with a locally constant active set",
    "callbacks are the exact derivatives of the problem that was solved",
)


@dataclass(frozen=True)
class OperatorKKTProblem:
    """Operator callables that describe a parametric constrained problem.

    The counterpart of :class:`ParametricKKTProblem` for large systems: the
    derivative blocks are linear operators (``matvec``, ``rmatvec``,
    ``shape``; a ``CSRMatrix`` qualifies, a dense row-sequence matrix is
    wrapped) and no ``n x n`` or ``m x n`` array is formed by the route. The
    sign convention is that of the dense problem: ``L = f + lambda' c + nu'
    g``, ``nu >= 0``.

    Attributes:
        gradient: ``grad_x f(x, theta)`` (length ``n``).
        lagrangian_hessian: ``(x, lambda, nu, theta) -> grad_xx L`` as a
            symmetric ``n x n`` operator (inactive ``nu`` passed as zero).
        lagrangian_mixed: ``(x, lambda, nu, theta) -> d grad_x L / d theta``
            as an ``n x p`` operator, including the constraint terms.
        equality: ``c(x, theta)`` (length ``m``).
        equality_jacobian: ``J_c`` as an ``m x n`` operator.
        equality_theta: ``c_theta`` as an ``m x p`` operator.
        inequality: ``g(x, theta)`` (length ``q``).
        inequality_jacobian: ``J_g`` as a ``q x n`` operator.
        inequality_theta: ``g_theta`` as a ``q x p`` operator.

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-009].

    """

    gradient: Callable[[Vector, Vector], Sequence[float]]
    lagrangian_hessian: Callable[[Vector, Vector, Vector, Vector], Any]
    lagrangian_mixed: Callable[[Vector, Vector, Vector, Vector], Any]
    equality: Callable[[Vector, Vector], Sequence[float]] | None = None
    equality_jacobian: Callable[[Vector, Vector], Any] | None = None
    equality_theta: Callable[[Vector, Vector], Any] | None = None
    inequality: Callable[[Vector, Vector], Sequence[float]] | None = None
    inequality_jacobian: Callable[[Vector, Vector], Any] | None = None
    inequality_theta: Callable[[Vector, Vector], Any] | None = None


@_equation("EQ-IMPL-KKT-009")
def operator_problem_from_dense(problem: ParametricKKTProblem) -> OperatorKKTProblem:
    """Wrap a dense problem as an operator problem (small cases, comparisons).

    Every dense block is wrapped in a ``DenseOperator`` when the callback is
    called, so the operator route and the dense route see the same data.

    Args:
        problem: A :class:`ParametricKKTProblem`.

    Returns:
        The same problem as an :class:`OperatorKKTProblem`.

    References:
        [EQ-IMPL-KKT-009]. No equation is evaluated.

    """

    def wrap(function: Callable[..., Any] | None) -> Callable[..., Any] | None:
        """Return ``function`` with its result wrapped as an operator.

        Args:
            function: A dense callback or ``None``.

        Returns:
            The wrapped callback or ``None``.

        References:
            [EQ-IMPL-KKT-009]. No equation is evaluated.

        """
        if function is None:
            return None
        return lambda *args: DenseOperator(function(*args))

    return OperatorKKTProblem(
        gradient=problem.gradient,
        lagrangian_hessian=wrap(problem.lagrangian_hessian),  # type: ignore[arg-type]
        lagrangian_mixed=wrap(problem.lagrangian_mixed),  # type: ignore[arg-type]
        equality=problem.equality,
        equality_jacobian=wrap(problem.equality_jacobian),
        equality_theta=wrap(problem.equality_theta),
        inequality=problem.inequality,
        inequality_jacobian=wrap(problem.inequality_jacobian),
        inequality_theta=wrap(problem.inequality_theta),
    )


@dataclass(frozen=True)
class OperatorDerivativeCertificate(SolutionDerivativeCertificate):
    """Certificate of the operator route, with the Krylov evidence.

    It extends :class:`SolutionDerivativeCertificate` but does NOT inherit the
    meaning of its ``status``. Here ``"converged"`` means only that the record
    passed its tests and that the solves passed their residual test, with the
    residual recomputed normwise from the unsolved operators; it does not mean
    a certified derivative. Nonsingularity of ``K`` and the second-order
    condition are assumed, not shown: ``nonsingularity`` is never
    ``"established"``, it is :data:`OPERATOR_NOT_ESTABLISHED` or, when a vector
    proves ``K`` singular, :data:`OPERATOR_SINGULAR_WITNESS`. In particular,
    ``"converged"`` with an exactly singular ``K`` is possible whenever the
    probe misses the null vector (the default depth misses it on a duplicated
    active row of a large system), and then the multiplier part of the
    derivative is one member of a family. ``inertia`` and
    ``second_order_sufficient`` are ``None``: the inertia of an operator is not
    available. ``condition_estimate`` is a lower bound of ``cond_2(K)`` from
    products only; see :data:`OPERATOR_CONDITION_METHOD`.

    Attributes:
        krylov_method: ``"minres"``.
        krylov_iterations: Krylov iterations of all solves so far.
        kkt_products: Applications of ``K`` so far (solves and the probes
            that go through the counted operator).
        check_products: Applications of the unsolved blocks in residual tests.
        preconditioned: Whether a preconditioner was used.
        sigma_max_lower: Lower bound of ``|K|_2``.
        sigma_min_upper: Upper bound of the smallest singular value of ``K``
            (``|K u|/|u|`` for the witness vector ``u``).
        singular_witness: ``True`` if ``sigma_min_upper <= singular_tolerance
            sigma_max_lower``: ``K`` is numerically singular, certified by a
            vector, whatever the solves did; ``None`` if the probe was skipped.
        nonsingularity: :data:`OPERATOR_SINGULAR_WITNESS` if a vector proves
            ``K`` singular, else :data:`OPERATOR_NOT_ESTABLISHED` (there is no
            value meaning "established").
        probe_steps_run: Lanczos steps of the probe actually run (``None`` if
            the probe was skipped).
        rank_upper_bound: ``N - 1`` if a singular witness was found, else
            ``None``: without a witness no bound on the rank is claimed.
        scale_source: Where the row scales of the record test came from.

    References:
        [EQ-IMPL-KKT-009].

    """

    krylov_method: str = "minres"
    krylov_iterations: int = 0
    kkt_products: int = 0
    check_products: int = 0
    preconditioned: bool = False
    sigma_max_lower: float | None = None
    sigma_min_upper: float | None = None
    singular_witness: bool | None = None
    nonsingularity: str = OPERATOR_NOT_ESTABLISHED
    probe_steps_run: int | None = None
    rank_upper_bound: int | None = None
    scale_source: str = ""


@_equation("EQ-IMPL-KKT-009")
def _callback_operator(name: str, value: object, rows: int, cols: int) -> Any:
    """Validate the output of a callback as a ``rows x cols`` operator.

    Args:
        name: Callback name for the reason text.
        value: Returned object (an operator or a dense row-sequence matrix).
        rows: Required row count.
        cols: Required column count.

    Returns:
        The operator.

    Raises:
        _Refusal: ``invalid_structure`` for a non-operator or a wrong shape.

    References:
        [EQ-IMPL-KKT-009].

    """
    try:
        operator = require_operator(value, name=name)
    except (TypeError, ValueError) as error:
        raise _Refusal(
            "invalid_structure", f"{name} must return a linear operator: {error}"
        ) from error
    if tuple(operator.shape) != (rows, cols):
        raise _Refusal(
            "invalid_structure",
            f"{name} must return a {rows} x {cols} operator, "
            f"got {tuple(operator.shape)}",
        )
    return operator


@_equation("EQ-IMPL-KKT-009")
def _call_operator(
    name: str,
    function: Callable[..., Any],
    args: tuple[Any, ...],
    rows: int,
    cols: int,
) -> Any:
    """Call an operator callback and validate what it returns.

    Args:
        name: Callback name.
        function: The callback.
        args: Its arguments.
        rows: Required row count.
        cols: Required column count.

    Returns:
        The operator.

    Raises:
        _Refusal: As in :func:`_callback_operator`; a ``TypeError`` or
            ``ValueError`` raised by the callback is an ``invalid_structure``.

    References:
        [EQ-IMPL-KKT-009].

    """
    try:
        value = function(*args)
    except (TypeError, ValueError) as error:
        raise _Refusal("invalid_structure", f"{name} failed: {error}") from error
    return _callback_operator(name, value, rows, cols)


@_equation("EQ-IMPL-KKT-003")
def _row_norms(operator: Any, order: float) -> tuple[float, ...] | None:
    """Return the row norms of an inspectable operator, else ``None``.

    Args:
        operator: A sparse matrix or a ``DenseOperator`` (inspectable), or
            any other operator (not inspectable without ``q`` transposed
            products).
        order: ``1`` or ``math.inf``.

    Returns:
        The norms, or ``None``.

    References:
        [EQ-IMPL-KKT-003].

    """
    if isinstance(operator, CSRMatrix | CSCMatrix):
        return tuple(operator.row_norms(order))
    if isinstance(operator, DenseOperator):
        if order == 1:
            return tuple(math.fsum(abs(v) for v in row) for row in operator.matrix)
        return tuple(max(abs(v) for v in row) for row in operator.matrix)
    return None


class _KKTOperator(OperatorBase):
    """The symmetric operator ``K = [[H, A'], [A, 0]]`` with ``A = [Jc; JA]``.

    ``A`` is the vertical stack of the equality and the active inequality
    Jacobians, either block may be absent. Nothing is materialized.

    References:
        [EQ-IMPL-KKT-001].

    """

    @_equation("EQ-IMPL-KKT-001")
    def __init__(self, hess: Any, jc: Any | None, ja: Any | None) -> None:
        """Store the blocks.

        Args:
            hess: ``n x n`` operator.
            jc: ``m x n`` operator or ``None``.
            ja: ``a x n`` operator or ``None``.

        References:
            [EQ-IMPL-KKT-001].

        """
        n = hess.shape[0]
        blocks = [b for b in (jc, ja) if b is not None]
        rows = sum(b.shape[0] for b in blocks)
        super().__init__(n + rows, n + rows, name="KKT")
        self._n = n
        self._stack = VStackOperator(blocks) if blocks else None
        self._h = hess

    @_equation("EQ-IMPL-KKT-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``K (x, y) = (H x + A'y, A x)``.

        References:
            [EQ-IMPL-KKT-001].

        """
        n = self._n
        hx = self._h.matvec(vector[:n])
        if self._stack is None:
            return list(hx)
        aty = self._stack.rmatvec(vector[n:])
        ax = self._stack.matvec(vector[:n])
        return [*(h + t for h, t in zip(hx, aty, strict=True)), *ax]

    @_equation("EQ-IMPL-KKT-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``K'(x, y) = K (x, y)`` (symmetric).

        References:
            [EQ-IMPL-KKT-001].

        """
        return self._forward(vector)


class OperatorSolutionMap:
    """Linearized KKT map of one record, solved by MINRES on an operator.

    Build it with :func:`operator_kkt_solution_map`. When ``status`` is not
    ``"converged"`` no derivative is available and every method returns the
    refusal. Otherwise :meth:`jvp` and :meth:`vjp` solve ``K dz = -R_theta d``
    and ``K a = Q_z`` (``K`` is symmetric) with MINRES on the KKT operator;
    every derivative is returned only if the residual recomputed blockwise
    from the unsolved operators (a code path different from the stacked
    operator that MINRES used) is within ``tolerance``. The Krylov method's
    own stop label is not trusted. No dense matrix is built.

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-009].

    """

    @_equation("EQ-IMPL-KKT-009")
    def __init__(
        self,
        status: str,
        reason: str,
        certificate: OperatorDerivativeCertificate,
        classification: ActiveSetClassification | None,
        sizes: tuple[int, int, int, int, int],
        parts: dict[str, Any] | None,
        settings: dict[str, Any],
    ) -> None:
        """Store the pieces built by :func:`operator_kkt_solution_map`.

        Args:
            status: Status of the map.
            reason: Cause of a refusal.
            certificate: Record-level certificate.
            classification: Active-set classification, if reached.
            sizes: ``(n, m, q, a, p)``.
            parts: The operators (``hess``, ``jc``, ``ja``, ``kkt``,
                ``rtheta``) or ``None``.
            settings: ``tolerance``, ``krylov_tolerance``, ``max_iterations``,
                ``preconditioner``.

        References:
            [EQ-IMPL-KKT-009].

        """
        self.status = status
        self.reason = reason
        self._certificate = certificate
        self.classification = classification
        self.n, self.m, self.q, self.a, self.p = sizes
        self._parts = parts
        self._settings = settings
        self.solves = 0
        self.auxiliary_solves = 0
        self.krylov_iterations = 0
        self.check_products = 0
        self._counted: CountingOperator | None = None
        if parts is not None:
            self._counted = CountingOperator(parts["kkt"])

    @property
    @_equation("EQ-IMPL-KKT-009")
    def certificate(self) -> OperatorDerivativeCertificate:
        """Return the certificate with the current counts.

        Returns:
            The record-level certificate.

        References:
            [EQ-IMPL-KKT-009].

        """
        products = 0 if self._counted is None else self._counted.counts.forward
        return replace(
            self._certificate,
            solves=self.solves,
            auxiliary_solves=self.auxiliary_solves,
            krylov_iterations=self.krylov_iterations,
            kkt_products=products,
            check_products=self.check_products,
        )

    @_equation("EQ-IMPL-KKT-009")
    def _krylov(
        self,
        rhs: Vector,
        *,
        auxiliary: bool = False,
    ) -> tuple[Any, str, str]:
        """Solve ``K z = rhs`` by MINRES and report the label of the outcome.

        Args:
            rhs: Right-hand side of length ``n + m + a``.
            auxiliary: Count the solve as auxiliary (the Newton test).

        Returns:
            ``(result, status, reason)``; ``result`` is the MINRES result
            (``None`` after a non-finite product); ``status`` is
            ``"converged"`` only if MINRES reports convergence.

        References:
            [EQ-IMPL-KKT-009].

        """
        assert self._counted is not None
        if auxiliary:
            self.auxiliary_solves += 1
        else:
            self.solves += 1
        try:
            res = minres(
                self._counted,
                rhs,
                tolerance=self._settings["krylov_tolerance"],
                max_iterations=self._settings["max_iterations"],
                preconditioner=self._settings["preconditioner"],
                symmetry_tolerance=None,
            )
        except ValueError as error:
            return None, "nonfinite", f"a Krylov product failed: {error}"
        self.krylov_iterations += res.iterations
        if res.converged:
            return res, _CONVERGED, ""
        label = "max_iterations" if res.stop_reason == "max_iterations" else "breakdown"
        return (
            res,
            label,
            f"MINRES stopped with {res.stop_reason!r} after {res.iterations} "
            "iterations without meeting its test",
        )

    @_equation("EQ-IMPL-KKT-003")
    @_equation("EQ-IMPL-KKT-009")
    def _blockwise_residual(self, z: Vector, rhs: Vector) -> float:
        """Return the scaled residual of ``K z = rhs`` from the unsolved blocks.

        The product is formed block by block (``H x``, ``Jc' lambda``, ``JA'
        nu``, ``Jc x``, ``JA x``), not through the stacked operator that
        MINRES used. The residual is blockwise: each block residual (infinity
        norm) is divided by its own scale, the sum of the infinity norms of its
        terms and of its right-hand side (for a constraint block plus
        ``|J|_inf |x|_inf``, the backward-error scale of ``J x``, when the row
        norms of ``J`` are known, else a power-iteration lower bound of
        ``|J|_2`` times ``|x|_2``, which can be up to ``sqrt(n)`` more lenient
        than ``|J|_inf |x|_inf`` and is still a valid backward-error scale),
        and the largest quotient is returned. A constraint block is therefore
        not hidden by a large stationarity block.

        Args:
            z: Candidate ``(x, lambda, nu_A)``.
            rhs: Right-hand side.

        Returns:
            The largest scaled block residual.

        References:
            [EQ-IMPL-KKT-003], [EQ-IMPL-KKT-009].

        """
        assert self._parts is not None
        n, m, a = self.n, self.m, self.a
        parts = self._parts
        x, lam, nu = z[:n], z[n : n + m], z[n + m :]
        terms = [parts["hess"].matvec(x)]
        self.check_products += 1
        if m:
            terms.append(parts["jc"].rmatvec(lam))
            self.check_products += 1
        if a:
            terms.append(parts["ja"].rmatvec(nu))
            self.check_products += 1
        top = [math.fsum(values) for values in zip(*terms, strict=True)]
        top_residual = _norm_inf([t - r for t, r in zip(top, rhs[:n], strict=True)])
        top_scale = math.fsum(_norm_inf(t) for t in terms) + _norm_inf(rhs[:n])
        worst = _scaled(top_residual, top_scale)
        for key, count, start, stop in (
            ("jc", m, n, n + m),
            ("ja", a, n + m, n + m + a),
        ):
            if not count:
                continue
            jx = parts[key].matvec(x)
            self.check_products += 1
            block = rhs[start:stop]
            residual = _norm_inf([u - v for u, v in zip(jx, block, strict=True)])
            norm, two = parts[key + "_norm"]
            scale = (
                _norm_inf(jx)
                + _norm_inf(block)
                + norm * (_two_norm(x) if two else _norm_inf(x))
            )
            worst = max(worst, _scaled(residual, scale))
        return worst

    @_equation("EQ-IMPL-KKT-009")
    def _checked_solve(
        self, rhs: Vector
    ) -> tuple[Vector | None, str, str, float | None]:
        """Solve and accept only a blockwise residual within the tolerance.

        Args:
            rhs: Right-hand side.

        Returns:
            ``(z, status, reason, scaled_residual)``; ``z`` is ``None`` unless
            the independent residual is within the tolerance.

        References:
            [EQ-IMPL-KKT-009].

        """
        res, status, reason = self._krylov(rhs)
        if res is None:
            return None, status, reason, None
        z = tuple(float(v) for v in res.solution)
        scaled = self._blockwise_residual(z, rhs)
        tol = self._settings["tolerance"]
        if not scaled <= tol:
            if status == _CONVERGED:
                status = "breakdown"
                reason = (
                    f"MINRES reports convergence but the blockwise residual "
                    f"{scaled:.3e} exceeds the tolerance {tol:.3e}"
                )
            return None, status, reason, scaled
        return z, _CONVERGED, "", scaled

    @_equation("EQ-IMPL-KKT-009")
    def _refusal(self, status: str, reason: str) -> OperatorDerivativeCertificate:
        """Return the current certificate with a refusal status.

        Args:
            status: Refusal status.
            reason: Cause.

        Returns:
            The certificate.

        References:
            [EQ-IMPL-KKT-009].

        """
        return replace(self.certificate, status=status, reason=reason)

    @_equation("EQ-IMPL-KKT-005")
    def _active(self) -> tuple[int, ...]:
        """Return the strictly active inequality indices.

        Returns:
            The indices in increasing order.

        References:
            [EQ-IMPL-KKT-005].

        """
        return self.classification.active if self.classification else ()

    @_equation("EQ-IMPL-KKT-001")
    @_equation("EQ-IMPL-KKT-009")
    def jvp(self, direction: Sequence[float]) -> SolutionTangent:
        """Return ``(dx, dlambda, dnu)`` along a parameter direction.

        Args:
            direction: ``d`` of length ``p``.

        Returns:
            A :class:`SolutionTangent` whose certificate is an
            :class:`OperatorDerivativeCertificate`; ``dnu`` has one entry per
            inequality row, zero for the inactive rows.

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-KKT-001].

        References:
            [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-009].

        """
        d = _input_vector("direction", direction, self.p)
        if self._parts is None or self.status != _CONVERGED:
            cert = self._refusal(self.status, self.reason)
            return SolutionTangent(
                self.status, self.reason, None, None, None, None, cert
            )
        forcing = tuple(-v for v in self._parts["rtheta"].matvec(d))
        z, status, reason, scaled = self._checked_solve(forcing)
        if z is None:
            cert = replace(self._refusal(status, reason), tangent_residual=scaled)
            return SolutionTangent(status, reason, None, None, None, None, cert)
        cert = replace(self.certificate, tangent_residual=scaled)
        dnu = [0.0] * self.q
        for slot, row in enumerate(self._active()):
            dnu[row] = z[self.n + self.m + slot]
        return SolutionTangent(
            _CONVERGED,
            "",
            z,
            z[: self.n],
            z[self.n : self.n + self.m],
            tuple(dnu),
            cert,
        )

    @_equation("EQ-IMPL-KKT-002")
    @_equation("EQ-IMPL-KKT-009")
    def vjp(
        self,
        goal_x: Sequence[float],
        goal_lambda: Sequence[float] | None = None,
        goal_nu: Sequence[float] | None = None,
        goal_theta: Sequence[float] | None = None,
    ) -> SolutionAdjoint:
        """Return the total gradient of an outer goal ``Q(x, lambda, nu, theta)``.

        Args:
            goal_x: ``Q_x`` (length ``n``).
            goal_lambda: ``Q_lambda`` (length ``m``; zeros if ``None``).
            goal_nu: ``Q_nu`` for every inequality row (length ``q``; zeros if
                ``None``).
            goal_theta: Explicit ``Q_theta`` (length ``p``; zeros if ``None``).

        Returns:
            A :class:`SolutionAdjoint` with ``gradient = Q_theta - R_theta'
            a``; a goal with a non-finite entry returns ``"nonfinite"``.

        Raises:
            SolutionDerivativeInputError: On a goal of the wrong length or
                type.

        Equation:
            [EQ-IMPL-KKT-002].

        References:
            [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-009].

        """
        for name, goal in (
            ("goal_x", goal_x),
            ("goal_lambda", goal_lambda),
            ("goal_nu", goal_nu),
            ("goal_theta", goal_theta),
        ):
            if goal is not None and _has_nonfinite(goal):
                reason = f"{name} is not finite"
                return SolutionAdjoint(
                    "nonfinite", reason, None, None, self._refusal("nonfinite", reason)
                )
        qx = _input_vector("goal_x", goal_x, self.n)
        ql = (
            (0.0,) * self.m
            if goal_lambda is None
            else _input_vector("goal_lambda", goal_lambda, self.m)
        )
        qn = (
            (0.0,) * self.q
            if goal_nu is None
            else _input_vector("goal_nu", goal_nu, self.q)
        )
        qt = (
            (0.0,) * self.p
            if goal_theta is None
            else _input_vector("goal_theta", goal_theta, self.p)
        )
        if self._parts is None or self.status != _CONVERGED:
            cert = self._refusal(self.status, self.reason)
            return SolutionAdjoint(self.status, self.reason, None, None, cert)
        qz = (*qx, *ql, *(qn[row] for row in self._active()))
        z, status, reason, scaled = self._checked_solve(qz)
        if z is None:
            cert = replace(self._refusal(status, reason), adjoint_residual=scaled)
            return SolutionAdjoint(status, reason, None, None, cert)
        rt_a = self._parts["rtheta"].rmatvec(z)
        gradient = tuple(q - r for q, r in zip(qt, rt_a, strict=True))
        cert = replace(self.certificate, adjoint_residual=scaled)
        return SolutionAdjoint(_CONVERGED, "", z, gradient, cert)

    @_equation("EQ-IMPL-KKT-004")
    @_equation("EQ-IMPL-KKT-009")
    def dot_test(self, *, tolerance: float = 1e-9) -> DotTestResult:
        """Check ``<w, J d> = <J' w, d>`` with one tangent and one adjoint solve.

        Args:
            tolerance: Accepted scaled difference.

        Returns:
            A :class:`DotTestResult`; a refused map returns its status.

        Equation:
            [EQ-IMPL-KKT-004].

        References:
            [EQ-IMPL-KKT-004], [EQ-IMPL-KKT-009].

        """
        tol = _positive("tolerance", tolerance)
        if self._parts is None or self.status != _CONVERGED:
            return DotTestResult(self.status, None, None, None, tol)
        size = self.n + self.m + self.a
        d = tuple((1.0 + 0.5 * j) * (-1.0) ** j for j in range(self.p))
        w = tuple((1.0 + 0.3 * i) * (-1.0) ** i for i in range(size))
        tangent = self.jvp(d)
        z, status, _, _ = self._checked_solve(w)
        if tangent.dz is None or z is None:
            return DotTestResult(
                tangent.status if tangent.dz is None else status, None, None, None, tol
            )
        grad = tuple(-v for v in self._parts["rtheta"].rmatvec(z))
        left = _dot(w, tangent.dz)
        right = _dot(grad, d)
        scale = math.fsum(
            abs(a * b) for a, b in zip(w, tangent.dz, strict=True)
        ) + math.fsum(abs(g * x) for g, x in zip(grad, d, strict=True))
        diff = _scaled(abs(left - right), scale)
        return DotTestResult(
            _CONVERGED if diff <= tol else "breakdown", left, right, diff, tol
        )

    @_equation("EQ-IMPL-KKT-007")
    @_equation("EQ-IMPL-KKT-009")
    def newton_correction(self, residual: Sequence[float]) -> Vector | None:
        """Return ``K^-1 residual`` by Krylov, counted as an auxiliary solve.

        Args:
            residual: ``R(z, theta)`` of the record (length ``n + m + a``).

        Returns:
            The correction, or ``None`` if the solve did not pass its
            blockwise residual test.

        References:
            [EQ-IMPL-KKT-007], [EQ-IMPL-KKT-009].

        """
        size = self.n + self.m + self.a
        rhs = _input_vector("residual", residual, size)
        res, _status, _reason = self._krylov(rhs, auxiliary=True)
        if res is None:
            return None
        z = tuple(float(v) for v in res.solution)
        if not self._blockwise_residual(z, rhs) <= self._settings["tolerance"]:
            return None
        return z

    @_equation("EQ-IMPL-KKT-009")
    def _refuse_with(self, status: str, reason: str) -> OperatorSolutionMap:
        """Turn this map into a refused one, keeping the evidence gathered.

        Args:
            status: Refusal status.
            reason: Cause.

        Returns:
            This map with ``status``, ``reason`` and the certificate updated.

        References:
            [EQ-IMPL-KKT-009].

        """
        self.status = status
        self.reason = reason
        self._certificate = replace(self._certificate, status=status, reason=reason)
        return self


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _unit_random(size: int, rng: random.Random) -> list[float]:
    """Return a random vector of 2-norm one.

    Args:
        size: Length.
        rng: Random generator.

    Returns:
        The vector.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    v = [rng.gauss(0.0, 1.0) for _ in range(size)]
    norm = _two_norm(v)
    return [t / norm for t in v]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _two_norm(values: Sequence[float]) -> float:
    """Return the Euclidean norm.

    Args:
        values: Vector.

    Returns:
        ``sqrt(sum v_i^2)`` (``math.hypot`` over the entries).

    References:
        No mathematical equation is evaluated. [REF-GOLUB-VANLOAN-2013].

    """
    return math.hypot(*values) if values else 0.0


@_equation("EQ-IMPL-KKT-009")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _two_norm_estimate(operator: Any, rng: random.Random, steps: int = 8) -> float:
    """Return a lower bound of ``|J|_2`` from power iteration on ``J'J``.

    ``|J v|`` for a unit ``v`` never exceeds ``|J|_2``; a few steps of the
    power method from a random unit vector make it close to it, from products
    only.

    A start vector with ``J v = 0`` (exact cancellation) carries no
    information; up to four fresh random starts are tried before returning 0
    for an operator that is zero on all of them.

    Args:
        operator: Operator with ``matvec`` and ``rmatvec``.
        rng: Random generator of the start vectors.
        steps: Power iterations per start.

    Returns:
        ``|J v|`` for the final unit vector ``v``.

    Raises:
        ValueError: If a product is not finite.

    References:
        [EQ-IMPL-KKT-009], [REF-GOLUB-VANLOAN-2013].

    """
    for _ in range(4):
        v = _unit_random(operator.shape[1], rng)
        for _ in range(steps):
            w = list(operator.rmatvec(list(operator.matvec(v))))
            norm = _two_norm(w)
            if not norm > 0.0:
                break
            v = [t / norm for t in w]
        estimate = _two_norm(list(operator.matvec(v)))
        if estimate > 0.0:
            return estimate
    return 0.0


@_equation("EQ-IMPL-KKT-009")
@_equation("EQ-LINALG-KRY-002")
def _extreme_singular_probe(
    kkt: Any, steps: int, seed: int
) -> tuple[float, float, int]:
    """Return ``(sigma_max_lower, sigma_min_upper, steps_run)`` of a symmetric ``K``.

    :func:`uncertis.numerics.linalg.lanczos_eigenpairs` runs on ``K^2`` (the null
    eigenvalue of a singular ``K`` is the smallest of ``K^2``, at the edge of
    its spectrum, where Lanczos converges first). Its largest and smallest Ritz
    vectors ``y`` give the bounds ``|K y| / |y|``, each by one fresh product,
    so they hold whatever the accuracy of the Lanczos run:
    ``|K y| / |y| <= |K|_2`` and ``|K y| / |y| >= sigma_min(K)`` for every
    vector ``y``.

    Args:
        kkt: Symmetric operator ``K``.
        steps: Number of Lanczos steps (at least one; capped at the order).
        seed: Seed of the start vector.

    Returns:
        The lower bound of ``|K|_2``, the upper bound of ``sigma_min(K)`` and
        the number of Lanczos steps actually run.

    Raises:
        ValueError: If a product is not finite.

    References:
        [EQ-IMPL-KKT-009], [EQ-LINALG-KRY-002].

    """
    size = kkt.shape[0]
    run = lanczos_eigenpairs(ComposedOperator([kkt, kkt]), min(steps, size), seed=seed)
    bounds = []
    for y in (run.eigenvectors[0], run.eigenvectors[-1]):
        ny = _two_norm(y)
        bounds.append(_two_norm(kkt.matvec(list(y))) / ny if ny > 0.0 else 0.0)
    return max(bounds), min(bounds), run.steps


@_equation("EQ-IMPL-KKT-001")
@_equation("EQ-IMPL-KKT-003")
@_equation("EQ-IMPL-KKT-005")
@_equation("EQ-IMPL-KKT-007")
@_equation("EQ-IMPL-KKT-009")
@_scientific_method(
    "uncertis.operator_kkt_solution_map",
    operation="numerics.implicit.kkt_solution_derivative",
)
def operator_kkt_solution_map(
    problem: OperatorKKTProblem,
    point: KKTPoint,
    *,
    tolerance: float = OPERATOR_SOLUTION_TOLERANCE,
    active_tolerance: float = ACTIVE_SET_TOLERANCE,
    kkt_tolerance: float = KKT_RECORD_TOLERANCE,
    primal_scales: Sequence[float] | None = None,
    dual_scales: Sequence[float] | None = None,
    krylov_tolerance: float | None = None,
    max_iterations: int | None = None,
    preconditioner: Any | None = None,
    max_condition: float | None = None,
    singular_tolerance: float = OPERATOR_SINGULAR_TOLERANCE,
    probe_steps: int = 30,
    seed: int = 0,
    solution_floor: float = KKT_SOLUTION_FLOOR,
) -> OperatorSolutionMap:
    """Build the linearized KKT map of a record on operators, or refuse.

    The record is checked as a KKT point by the same scaled tests as
    :func:`kkt_solution_map` (stationarity, equality and inequality violation,
    dual sign, complementarity) and the rows are classified by
    :func:`classify_active_set`; only for a strictly complementary active set
    is the KKT operator ``K = [[H, A'], [A, 0]]`` built (``A`` the stack of the
    equality and the active inequality Jacobians). Nothing is factored or
    materialized: the tangent and adjoint equations are solved by MINRES.

    What differs from the dense route, stated:

    * No inertia and no second-order test (``inertia`` and
      ``second_order_sufficient`` are ``None``): a saddle point or a maximizer
      of the same KKT map is differentiated as a stationary map.
    * No proof of nonsingularity. ``K`` is probed for a witness of
      singularity by ``probe_steps`` Lanczos steps on ``K^2`` from a random
      vector (the smallest eigenvalue of ``K^2`` sits at the edge of its
      spectrum, where Lanczos converges; ``K`` itself has it inside).
      The Ritz vectors for the largest and the smallest value give, by one
      fresh product each, ``sigma_max_lower = |K v| / |v| <= |K|_2`` and
      ``sigma_min_upper = |K u| / |u| >= sigma_min(K)``; both are plain
      products, so the bounds are valid whatever the quality of the Lanczos
      run. If ``sigma_min_upper <= singular_tolerance sigma_max_lower`` the
      map is refused as ``"singular"``. The ratio ``sigma_max_lower /
      sigma_min_upper`` is a lower bound of ``cond_2(K)`` in exact
      arithmetic; it is an estimate in floating point and never an upper
      bound. The depth the probe needs depends on the spectral gap above the
      null value of ``K^2`` (measured, ADR-0449: a duplicated row needed about
      100 steps at order 332 and about 200 to 250 up to order 3302), not on
      the order itself, and the default 30 steps misses it there. The certificate
      therefore never says that ``K`` is nonsingular: ``nonsingularity`` is
      ``"not established"`` unless a witness was found, ``rank_upper_bound`` is
      ``None`` without a witness, and ``status == "converged"`` means only that
      the record and the solves passed their tests (see
      :class:`OperatorDerivativeCertificate`). With an exactly singular ``K``
      that the probe missed, the derivative returned is the minimum-norm
      solution of a consistent system: the multiplier derivatives of dependent
      rows are then one member of a family. A condition lower bound above
      about ``1/sqrt(eps)`` is strong evidence of near singularity; pass
      ``max_condition`` to refuse on it.
    * Every solve is accepted only if its residual, recomputed from the unsolved
      operators block by block, each block against its own scale, is within
      ``tolerance``; MINRES's stop label alone is never trusted. It is a
      backward-error test: an absolute error that is small against ``|J| |x|``
      can pass.

    Args:
        problem: The operator callables.
        point: The solution record.
        tolerance: Accepted scaled residual of every solve.
        active_tolerance: Threshold of the active-set classification.
        kkt_tolerance: Accepted scaled residual of the record.
        primal_scales: Positive scales of the inequality values. Default: the
            rule of the dense route from the 1-norms of the rows, available
            for sparse matrices and dense operators; other operators use
            unit row norms (recorded in ``scale_source``).
        dual_scales: Positive scales of the inequality multipliers (default
            as in the dense route, from the infinity norms of the rows).
        krylov_tolerance: MINRES relative tolerance (default ``max(1e-2
            tolerance, 1e-13)``).
        max_iterations: MINRES iteration cap per solve (default ``2 (n + m +
            a)``).
        preconditioner: Optional symmetric positive definite operator of size
            ``n + m + a`` applying ``M^-1`` (see
            :func:`uncertis.numerics.linalg.minres`).
        max_condition: If given, a condition lower bound above it refuses the
            map as ``"singular"`` (conservative in one direction only).
        singular_tolerance: Relative threshold of the singularity witness.
        probe_steps: Lanczos steps of the singularity probe, each costing two
            products with ``K`` (``0`` skips the probe: then no singularity
            test is done and the certificate says so).
        seed: Seed of the deterministic start vectors.
        solution_floor: As in :func:`kkt_solution_map`.

    Returns:
        An :class:`OperatorSolutionMap`; check ``status`` before using it.

    Raises:
        SolutionDerivativeInputError: On a malformed record, tolerance or
            count.

    Equation:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-009].

    References:
        [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-003], [EQ-IMPL-KKT-005],
        [EQ-IMPL-KKT-007], [EQ-IMPL-KKT-009].

    """
    known_number(solution_floor, "solution_floor")
    tol = _positive("tolerance", tolerance)
    act_tol = _positive("active_tolerance", active_tolerance)
    kkt_tol = _positive("kkt_tolerance", kkt_tolerance)
    sing_tol = _positive("singular_tolerance", singular_tolerance)
    ktol = (
        max(1e-2 * tol, 1e-13)
        if krylov_tolerance is None
        else _positive("krylov_tolerance", krylov_tolerance)
    )
    if (
        isinstance(probe_steps, bool)
        or not isinstance(probe_steps, int)
        or probe_steps < 0
    ):
        raise SolutionDerivativeInputError("probe_steps must be a non-negative integer")
    if max_iterations is not None and (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise SolutionDerivativeInputError("max_iterations must be a positive integer")
    if max_condition is not None:
        max_condition = _positive("max_condition", max_condition)
    x = _input_vector("x", point.x)
    theta = _input_vector("theta", point.theta)
    lam = _input_vector("equality_multipliers", point.equality_multipliers)
    nu = _input_vector("inequality_multipliers", point.inequality_multipliers)
    n, p, m, q = len(x), len(theta), len(lam), len(nu)
    if n == 0 or p == 0:
        raise SolutionDerivativeInputError("x and theta must be non-empty")
    if m > 0 and (
        problem.equality is None
        or problem.equality_jacobian is None
        or problem.equality_theta is None
    ):
        raise SolutionDerivativeInputError("equality callables are required for lambda")
    if q > 0 and (
        problem.inequality is None
        or problem.inequality_jacobian is None
        or problem.inequality_theta is None
    ):
        raise SolutionDerivativeInputError("inequality callables are required for nu")

    def refuse(
        status: str,
        reason: str,
        classification: ActiveSetClassification | None = None,
        sizes: tuple[int, int, int, int, int] | None = None,
        **fields: Any,
    ) -> OperatorSolutionMap:
        """Return a refused map with a certificate.

        Args:
            status: Refusal status.
            reason: Cause.
            classification: Classification, if reached.
            sizes: ``(n, m, q, a, p)``.
            **fields: Certificate fields known so far.

        Returns:
            The refused map.

        References:
            [EQ-IMPL-KKT-009].

        """
        cert = OperatorDerivativeCertificate(
            status=status,
            reason=reason,
            tolerance=tol,
            derivative_source=OPERATOR_DERIVATIVE_SOURCE,
            assumptions=_OPERATOR_ASSUMPTIONS,
            **fields,
        )
        return OperatorSolutionMap(
            status, reason, cert, classification, sizes or (n, m, q, 0, p), None, {}
        )

    try:
        grad = _callback_vector("gradient", problem.gradient(x, theta), n)
        c_val: Vector = ()
        jc: Any = None
        c_theta: Any = None
        if m:
            assert (
                problem.equality
                and problem.equality_jacobian
                and problem.equality_theta
            )
            c_val = _callback_vector("equality", problem.equality(x, theta), m)
            jc = _call_operator(
                "equality_jacobian", problem.equality_jacobian, (x, theta), m, n
            )
            c_theta = _call_operator(
                "equality_theta", problem.equality_theta, (x, theta), m, p
            )
        g_val: Vector = ()
        jg: Any = None
        g_theta: Any = None
        if q:
            assert (
                problem.inequality
                and problem.inequality_jacobian
                and problem.inequality_theta
            )
            g_val = _callback_vector("inequality", problem.inequality(x, theta), q)
            jg = _call_operator(
                "inequality_jacobian", problem.inequality_jacobian, (x, theta), q, n
            )
            g_theta = _call_operator(
                "inequality_theta", problem.inequality_theta, (x, theta), q, p
            )
    except _Refusal as refusal:
        return refuse(refusal.status, refusal.reason)

    x_size = _norm_inf(x)
    try:
        jc_t_lam = jc.rmatvec(lam) if m else (0.0,) * n
        jg_t_nu = jg.rmatvec(nu) if q else (0.0,) * n
    except ValueError as error:
        return refuse("nonfinite", f"a Jacobian product failed: {error}")
    stationarity = [grad[i] + jc_t_lam[i] + jg_t_nu[i] for i in range(n)]
    constraint_terms = max(_norm_inf(jc_t_lam), _norm_inf(jg_t_nu))
    stat_scale = max(constraint_terms, _norm_inf(grad))
    eq_one = _row_norms(jc, 1) if m else ()
    ineq_one = _row_norms(jg, 1) if q else ()
    ineq_inf = _row_norms(jg, math.inf) if q else ()
    inspectable = eq_one is not None and ineq_one is not None and ineq_inf is not None
    scale_source = (
        "row norms of the Jacobians"
        if inspectable
        else "unit row norms (a Jacobian is not inspectable: pass "
        "primal_scales and dual_scales)"
    )
    eq_scales = [
        max(1.0, (eq_one[i] if eq_one is not None else 1.0) * max(x_size, 1.0))
        for i in range(m)
    ]
    ineq_p = (
        _input_vector("primal_scales", primal_scales, q)
        if primal_scales is not None
        else tuple(
            max(1.0, (ineq_one[i] if ineq_one is not None else 1.0) * max(x_size, 1.0))
            for i in range(q)
        )
    )
    terms = max(_norm_inf(grad), _norm_inf(jc_t_lam), _norm_inf(jg_t_nu))
    ineq_d = (
        _input_vector("dual_scales", dual_scales, q)
        if dual_scales is not None
        else tuple(
            terms / row if terms > 0.0 and row > 0.0 else 1.0
            for row in (ineq_inf if ineq_inf is not None else (1.0,) * q)
        )
    )
    fields: dict[str, Any] = {
        "stationarity": (
            _norm_inf(stationarity) / stat_scale
            if constraint_terms > 0.0 and stat_scale > _STATIONARITY_NOISE_FLOOR
            else None
        ),
        "equality_violation": max(
            (abs(v) / s for v, s in zip(c_val, eq_scales, strict=True)), default=0.0
        ),
        "inequality_violation": max(
            (max(v, 0.0) / s for v, s in zip(g_val, ineq_p, strict=True)), default=0.0
        ),
        "dual_sign_violation": max(
            (max(-v, 0.0) / s for v, s in zip(nu, ineq_d, strict=True)), default=0.0
        ),
        "complementarity": max(
            (
                abs(v * w) / (s * t)
                for v, w, s, t in zip(nu, g_val, ineq_p, ineq_d, strict=True)
            ),
            default=0.0,
        ),
        "scale_source": scale_source,
    }
    worst = max(
        fields["stationarity"] or 0.0,
        fields["equality_violation"],
        fields["inequality_violation"],
        fields["dual_sign_violation"],
        fields["complementarity"],
    )
    if not worst <= kkt_tol:
        return refuse(
            "unsupported",
            f"the record is not a KKT point to the tolerance {kkt_tol:.1e} "
            f"(scaled stationarity {_fmt(fields['stationarity'])}, equality "
            f"{fields['equality_violation']:.3e}, inequality "
            f"{fields['inequality_violation']:.3e}, dual sign "
            f"{fields['dual_sign_violation']:.3e}, complementarity "
            f"{fields['complementarity']:.3e}); the derivative of an "
            "unconverged iterate is not the derivative of the solution map",
            **fields,
        )
    classification = classify_active_set(
        g_val, nu, ineq_p, ineq_d, active_tolerance=act_tol
    )
    active = classification.active
    margins: dict[str, Any] = {
        "active": active,
        "weakly_active": classification.weakly_active,
        "min_active_dual_margin": min(
            (classification.dual_margins[i] for i in active), default=None
        ),
        "min_inactive_primal_margin": min(
            (classification.primal_margins[i] for i in classification.inactive),
            default=None,
        ),
    }
    a = len(active)
    sizes = (n, m, q, a, p)
    if classification.status != _CONVERGED:
        return refuse(
            classification.status,
            classification.reason,
            classification,
            sizes,
            **fields,
            **margins,
        )
    nu_eff = tuple(nu[i] if i in active else 0.0 for i in range(q))
    try:
        hess = _call_operator(
            "lagrangian_hessian",
            problem.lagrangian_hessian,
            (x, lam, nu_eff, theta),
            n,
            n,
        )
        mixed = _call_operator(
            "lagrangian_mixed", problem.lagrangian_mixed, (x, lam, nu_eff, theta), n, p
        )
    except _Refusal as refusal:
        return refuse(
            refusal.status, refusal.reason, classification, sizes, **fields, **margins
        )
    rng = seeded_generator(seed)
    try:
        for _ in range(2):
            u = _unit_random(n, rng)
            v = _unit_random(n, rng)
            hv, hu = hess.matvec(v), hess.matvec(u)
            asym = abs(_dot(u, hv) - _dot(hu, v))
            if asym > 1e-8 * (_two_norm(hv) + _two_norm(hu)):
                return refuse(
                    "invalid_structure",
                    f"lagrangian_hessian is not symmetric (probe asymmetry {asym:.3e})",
                    classification,
                    sizes,
                    **fields,
                    **margins,
                )
    except ValueError as error:
        return refuse(
            "nonfinite",
            f"a Hessian product failed: {error}",
            classification,
            sizes,
            **fields,
            **margins,
        )
    ja = ComposedOperator([SelectionOperator(q, active), jg]) if a else None
    r_blocks = [mixed]
    if m:
        r_blocks.append(c_theta)
    if a:
        r_blocks.append(ComposedOperator([SelectionOperator(q, active), g_theta]))
    parts: dict[str, Any] = {
        "hess": hess,
        "jc": jc if m else None,
        "ja": ja,
        "kkt": _KKTOperator(hess, jc if m else None, ja),
        "rtheta": VStackOperator(r_blocks),
    }
    # Scale of ``J x`` in the blockwise residual: ``|J|_inf`` from the row norms
    # when they can be read; otherwise a lower bound of ``|J|_2`` from power
    # iteration on ``J'J`` (products only), used with ``|x|_2``. ``|J|_2 |x|_2``
    # can exceed ``|J|_inf |x|_inf`` by up to ``sqrt(n)`` (a selection Jacobian
    # with ``x`` spread evenly), so this scale is more lenient than the one from
    # row norms; it is still a valid backward-error scale.
    for key, operator, one in (("jc", parts["jc"], eq_one), ("ja", ja, ineq_one)):
        if operator is None:
            parts[key + "_norm"] = (0.0, False)
        elif one is not None:
            parts[key + "_norm"] = (max(one, default=0.0), False)
        else:
            try:
                parts[key + "_norm"] = (_two_norm_estimate(operator, rng), True)
            except ValueError as error:
                return refuse(
                    "nonfinite",
                    f"a Jacobian product failed: {error}",
                    classification,
                    sizes,
                    **fields,
                    **margins,
                )
    size = n + m + a
    settings: dict[str, Any] = {
        "tolerance": tol,
        "krylov_tolerance": ktol,
        "max_iterations": max_iterations if max_iterations is not None else 2 * size,
        "preconditioner": preconditioner,
    }
    cert = OperatorDerivativeCertificate(
        status=_CONVERGED,
        tolerance=tol,
        **fields,
        **margins,
        derivative_source=OPERATOR_DERIVATIVE_SOURCE,
        assumptions=_OPERATOR_ASSUMPTIONS,
        preconditioned=preconditioner is not None,
        nonsingularity=OPERATOR_NOT_ESTABLISHED,
        rank_upper_bound=None,
    )
    solution_map = OperatorSolutionMap(
        _CONVERGED, "", cert, classification, sizes, parts, settings
    )
    # --- probe for a witness of singularity and a condition lower bound -----
    if probe_steps > 0:
        try:
            sigma_max, sigma_min, steps_run = _extreme_singular_probe(
                solution_map._counted or parts["kkt"], probe_steps, seed
            )
        except ValueError as error:
            return refuse(
                "nonfinite",
                f"a product of the KKT operator failed: {error}",
                classification,
                sizes,
                **fields,
                **margins,
            )
        witness = sigma_min <= sing_tol * sigma_max
        condition = sigma_max / sigma_min if sigma_min > 0.0 else math.inf
        solution_map._certificate = replace(
            solution_map._certificate,
            sigma_max_lower=sigma_max,
            sigma_min_upper=sigma_min,
            singular_witness=witness,
            nonsingularity=(
                OPERATOR_SINGULAR_WITNESS if witness else OPERATOR_NOT_ESTABLISHED
            ),
            probe_steps_run=steps_run,
            rank_upper_bound=size - 1 if witness else None,
            condition_estimate=condition,
            condition_method=OPERATOR_CONDITION_METHOD,
        )
        if witness:
            return solution_map._refuse_with(
                "singular",
                f"K has a singularity witness: |K u|/|u| = {sigma_min:.3e} for a "
                f"unit vector u, against |K|_2 >= {sigma_max:.3e}; dependent "
                "active constraint gradients or a singular reduced Hessian; the "
                "derivative is not certified, which does not show that the "
                "solution map is not smooth",
            )
        if max_condition is not None and condition > max_condition:
            return solution_map._refuse_with(
                "singular",
                f"the condition lower bound {condition:.3e} exceeds "
                f"max_condition {max_condition:.3e}; the derivative is not "
                "certified",
            )
    # --- Newton-correction test of the record (EQ-IMPL-KKT-007) -------------
    ja_t_nu = ja.rmatvec(tuple(nu[r] for r in active)) if ja is not None else (0.0,) * n
    newton_rhs = (
        *(grad[i] + jc_t_lam[i] + ja_t_nu[i] for i in range(n)),
        *c_val,
        *(g_val[r] for r in active),
    )
    delta = solution_map.newton_correction(newton_rhs)
    if delta is None:
        return solution_map._refuse_with(
            "breakdown",
            "the Krylov solve of the Newton correction of the record did not "
            "pass its residual test; the record cannot be confirmed to be close "
            "to a solution of the KKT system",
        )
    size_x = _norm_inf(delta[:n])
    limit = kkt_tol * max(x_size, solution_floor)
    if not size_x <= limit:
        return solution_map._refuse_with(
            "unsupported",
            f"the Newton correction of the record has size {size_x:.3e}, above "
            f"{limit:.3e} = kkt_tolerance times the size of x: the record is not "
            "close to a solution of the KKT system, so its derivative is not the "
            "derivative of the solution map",
        )
    return solution_map
