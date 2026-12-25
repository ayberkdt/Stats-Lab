"""Equality-constrained quadratic programs with checked KKT diagnostics.

:func:`solve_equality_qp` solves ``min 1/2 x'Hx + q'x`` subject to ``A x = b``
for small dense data, with the sign convention ``L = f + lambda'(A x - b)``
(so ``H x + q + A'lambda = 0`` and ``A x = b``) [EQ-OPT-QP-001]. Three routes
are available and always reported:

- ``"kkt"``: the symmetric indefinite system ``[H A'; A 0][x; lambda] =
  [-q; b]`` factored by
  :func:`uncertis.numerics.linalg.symmetric_indefinite_factorization` (1x1 and 2x2
  pivots), which also gives the inertia;
- ``"schur"``: for a positive definite ``H``, ``S = A H^-1 A'`` is formed by
  solves with the Cholesky factor of ``H`` (never an inverse), ``S lambda =
  -b - A H^-1 q`` and ``x = -H^-1 (q + A'lambda)``;
- ``"nullspace"``: ``x = x_p + Z w`` with ``Z`` an orthonormal basis of
  ``null(A)`` and ``(Z'HZ) w = -Z'(H x_p + q)``, valid when ``H`` is only
  positive definite on ``null(A)``.

The second-order condition is decided from the eigenvalues of the reduced
Hessian ``Z'HZ`` of the ORIGINAL ``H``: a negative one gives a checked
direction ``d`` with ``A d = 0`` and ``d'Hd < 0`` along which the objective is
unbounded below (status ``"unbounded_certified"``). Dependent constraint rows
are classified by :func:`uncertis.numerics.linalg.analyze_equality_constraints`:
inconsistent rows return the checked certificate ``y`` (``A'y = 0``,
``b'y != 0``, status ``"infeasible_certified"``), redundant consistent rows
are refused or dropped as asked (the multipliers are then not unique, and a
basis of the multiplier null space is returned).

Regularization is explicit: ``regularization`` adds ``delta I`` to ``H`` and
``dual_regularization`` puts ``-gamma I`` in the constraint block; the shifts
are returned, and the KKT residual is always that of the ORIGINAL problem.

Common pitfalls:
    - The multiplier sign follows ``L = f + lambda'(A x - b)``: for
      ``min 1/2 x'diag(2,4)x`` with ``x1 + x2 = 3`` it is ``-4``, not ``+4``.
    - ``converged`` needs both the second-order condition and the scaled KKT
      residuals within ``tolerance``; a stationary point with negative reduced
      curvature is returned (``x`` set, ``is_minimizer`` false) but never
      reported as a solution.
    - Scaling the constraint rows by ``T`` maps the multipliers by
      ``lambda = T lambda_hat``; with ``constraint_scaling`` this is done and
      both residual sets are reported.

Experimental: the module is a new one and is meant to be registered as
experimental in ``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-QP-001], [EQ-LINALG-KKT-001], [EQ-LINALG-KKT-002],
    [EQ-LINALG-KKT-003], [EQ-LINALG-KKT-004], [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _norm_inf
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    check_symmetric,
    cholesky,
    cholesky_solve,
    solve_spd,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.linalg.kkt import (
    ConstraintAnalysis,
    NumericallySingularError,
    SolutionOverflowError,
    _basic_solution,
    _echelon,
    _orthonormal_null_space,
    analyze_equality_constraints,
    assemble_kkt_matrix,
    dense_schur_complement,
    solve_symmetric_indefinite,
)

__all__ = ["EqualityQPResult", "KKTResidual", "kkt_residual", "solve_equality_qp"]

_EPS = 2.0**-52
_METHODS = ("auto", "kkt", "schur", "nullspace")


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matvec(matrix: Matrix, vector: Sequence[float]) -> Vector:
    """Return ``A x`` with compensated sums.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    return tuple(_dot(row, vector) for row in matrix)


@dataclass(frozen=True, slots=True)
class KKTResidual:
    """KKT residuals of an equality-constrained QP, unscaled and scaled.

    All norms are maximum norms. The scaled values divide by the stated scales
    (at least one), so a tolerance is meaningful across units
    [EQ-OPT-QP-001].

    Attributes:
        stationarity: ``||H x + q + A'lambda||``.
        equality_violation: ``||A x - b||``.
        stationarity_scale: ``max(||H|| ||x||, ||q||,
            ||A|| ||lambda||)`` in the infinity norm (max row sum).
        equality_scale: ``max(||A|| ||x||, ||b||)``.
        scaled_stationarity: ``stationarity / stationarity_scale``.
        scaled_equality: ``equality_violation / equality_scale``.
        objective: ``1/2 x'Hx + q'x``.
        lagrangian: ``objective + lambda'(A x - b)``.

    References:
        [EQ-OPT-QP-001].

    """

    stationarity: float
    equality_violation: float
    stationarity_scale: float
    equality_scale: float
    scaled_stationarity: float
    scaled_equality: float
    objective: float
    lagrangian: float


@_equation("EQ-OPT-QP-001")
@_scientific_method(
    "uncertis.kkt_residual", operation="numerics.optimize.equality_qp_kkt_residual"
)
def kkt_residual(
    hessian: Sequence[Sequence[float]],
    linear: Sequence[float],
    jacobian: Sequence[Sequence[float]] | None,
    rhs: Sequence[float] | None,
    x: Sequence[float],
    multipliers: Sequence[float],
) -> KKTResidual:
    """Return the KKT residuals of ``(x, lambda)`` for an equality QP.

    Args:
        hessian: ``H`` (``n x n``).
        linear: ``q`` (length ``n``).
        jacobian: ``A`` (``m x n``) or ``None`` for no constraints.
        rhs: ``b`` (length ``m``) or ``None``.
        x: Primal point.
        multipliers: ``lambda`` (length ``m``; empty without constraints).

    Returns:
        A :class:`KKTResidual`.

    Raises:
        ValueError: If a shape disagrees.

    Equation:
        [EQ-OPT-QP-001].

    References:
        [EQ-OPT-QP-001].

    """
    h = as_matrix(hessian, name="hessian", square=True)
    q = as_vector(linear, name="linear")
    point = as_vector(x, name="x")
    lam = as_vector(multipliers, name="multipliers")
    n = len(h)
    if len(q) != n or len(point) != n:
        raise ValueError("linear and x must match the hessian")
    hx = _matvec(h, point)
    if jacobian is None:
        if lam:
            raise ValueError("multipliers must be empty without constraints")
        at_lambda: Vector = (0.0,) * n
        violation: Vector = ()
        ax: Vector = ()
        b: Vector = ()
    else:
        a = as_matrix(jacobian, name="jacobian")
        b = as_vector(rhs if rhs is not None else (), name="rhs")
        if len(a[0]) != n or len(b) != len(a) or len(lam) != len(a):
            raise ValueError("jacobian, rhs and multipliers must match")
        at_lambda = _matvec(transpose(a), lam)
        ax = _matvec(a, point)
        violation = tuple(u - v for u, v in zip(ax, b, strict=True))
    stationarity_vector = tuple(
        math.fsum([g, c, t]) for g, c, t in zip(hx, q, at_lambda, strict=True)
    )
    s = _norm_inf(stationarity_vector)
    e = _norm_inf(violation)
    # Natural scales of the two residuals; no absolute floor (a floor would make
    # the test depend on the units), except that a zero scale is replaced by one.
    # Normwise backward-error scales: ||H|| ||x||, ||q||, ||A|| ||lambda|| and
    # ||A|| ||x||, ||b||, so a zero right-hand side does not make rounding noise
    # in A x look like a large relative violation.
    h_norm = max((sum(abs(v) for v in row) for row in h), default=0.0)
    a_norm = 0.0 if jacobian is None else max(sum(abs(v) for v in row) for row in a)
    s_scale = (
        max(
            h_norm * _norm_inf(point),
            _norm_inf(q),
            a_norm * _norm_inf(lam),
            _norm_inf(hx),
            _norm_inf(at_lambda),
        )
        or 1.0
    )
    # Reference length ``||q|| / ||H||`` (the size of the unconstrained
    # minimizer): when ``b = 0`` and ``x`` is rounding noise the other terms
    # are noise too, and a correct solution would look like a failure.
    x_ref = _norm_inf(q) / h_norm if h_norm > 0.0 else 0.0
    e_scale = (
        max(a_norm * _norm_inf(point), _norm_inf(ax), _norm_inf(b), a_norm * x_ref)
        or 1.0
    )
    objective = 0.5 * _dot(point, hx) + _dot(q, point)
    return KKTResidual(
        stationarity=s,
        equality_violation=e,
        stationarity_scale=s_scale,
        equality_scale=e_scale,
        scaled_stationarity=s / s_scale,
        scaled_equality=e / e_scale,
        objective=objective,
        lagrangian=objective + _dot(lam, violation),
    )


@dataclass(frozen=True, slots=True)
class EqualityQPResult:
    """Outcome of :func:`solve_equality_qp`.

    Attributes:
        x: The stationary point (``None`` if none was computed).
        multipliers: ``lambda`` for ALL given constraint rows (zero on
            dropped redundant rows), sign of ``L = f + lambda'(A x - b)``.
        objective: ``1/2 x'Hx + q'x`` at ``x`` (``nan`` without ``x``).
        status: ``"converged"``, ``"stagnation"`` (a stationary point whose
            original-problem residual exceeds the tolerance, for example
            because of a regularization shift), ``"singular"`` (reduced
            Hessian or KKT matrix singular, or redundant rows refused),
            ``"unbounded_certified"`` (a checked descent direction exists),
            ``"infeasible_certified"`` (a checked certificate of
            inconsistency exists), ``"suspected_infeasible"`` (inconsistency
            suspected but the certificate failed its check) or
            ``"unsupported"`` (the route does not apply, for example the
            Schur route for a ``H`` that is not positive definite) or
            ``"nonfinite"`` (the data are finite but the solution or a
            multiplier is not representable in double precision, as for
            ``H = 1e-250``, ``q = 1e200``; ``x`` is ``None`` and
            ``stop_reason`` is ``"solution_not_finite"``).
        converged: ``True`` only for ``"converged"``.
        stop_reason: Short reason string.
        method: The route actually used.
        is_minimizer: ``True`` when the reduced Hessian is positive definite
            and the point passed the residual test (then ``x`` is the unique
            global minimizer of the QP).
        kkt: Residuals of the ORIGINAL problem at ``(x, multipliers)``.
        scaled_kkt: Residuals of the row-scaled system actually solved (only
            with ``constraint_scaling``).
        inertia: ``(positive, negative, zero)`` of the KKT matrix actually
            solved (with the shifts): from the factorization on the ``"kkt"``
            route, ``(n, m, 0)`` from the successful Cholesky factors on the
            ``"schur"`` route and ``(m, m, 0)`` plus the inertia of the reduced
            Hessian on the ``"nullspace"`` route (EQ-LINALG-KKT-003). The
            counts of a numerically singular matrix are numerical.
        second_order: ``"positive_definite"``, ``"negative_curvature"`` or
            ``"semidefinite"``: the definiteness of ``Z'HZ`` for the original
            ``H``.
        reduced_hessian_min_eigenvalue: Smallest eigenvalue of ``Z'HZ`` (``nan``
            when ``null(A)`` is trivial).
        negative_curvature_direction: Unit ``d`` with ``A d = 0`` and
            ``d'Hd < 0`` when ``second_order`` is ``"negative_curvature"``.
        analysis: The constraint analysis (``None`` without constraints).
        multipliers_unique: Whether the constraint rows are independent.
        multiplier_null_space: Vectors ``y`` with ``A'y = 0``; ``lambda + t y``
            is a multiplier for every ``t``.
        dropped_rows: Redundant rows dropped (``redundant_constraints="drop"``).
        primal_regularization: The shift ``delta`` used.
        dual_regularization: The shift ``gamma`` used.
        constraint_scale: Row factors applied (``None`` without scaling).
        refinement_steps: Refinement steps of the ``"kkt"`` route.
        backward_error: Normwise backward error of the ``"kkt"`` solve.

    References:
        [EQ-OPT-QP-001].

    """

    x: Vector | None
    multipliers: Vector | None
    objective: float
    status: str
    converged: bool
    stop_reason: str
    method: str
    is_minimizer: bool
    kkt: KKTResidual | None
    scaled_kkt: KKTResidual | None
    inertia: tuple[int, int, int] | None
    second_order: Literal["positive_definite", "negative_curvature", "semidefinite"]
    reduced_hessian_min_eigenvalue: float
    negative_curvature_direction: Vector | None
    analysis: ConstraintAnalysis | None
    multipliers_unique: bool
    multiplier_null_space: tuple[Vector, ...]
    dropped_rows: tuple[int, ...]
    primal_regularization: float
    dual_regularization: float
    constraint_scale: Vector | None
    refinement_steps: int
    backward_error: float


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _nonneg(value: object, name: str) -> float:
    """Validate a finite non-negative real.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


@_equation("EQ-LINALG-KKT-003")
def _reduced_hessian(
    h: Matrix, basis: tuple[Vector, ...]
) -> tuple[Matrix, tuple[Vector, ...]]:
    """Return ``Z'HZ`` (symmetrized) and the products ``H z_j``.

    References:
        [EQ-LINALG-KKT-003].

    """
    hz = tuple(_matvec(h, z) for z in basis)
    p = len(basis)
    raw = [[_dot(basis[i], hz[j]) for j in range(p)] for i in range(p)]
    return (
        tuple(tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(p)) for i in range(p)),
        hz,
    )


@_equation("EQ-LINALG-KKT-001")
@_equation("EQ-LINALG-KKT-002")
@_equation("EQ-LINALG-KKT-003")
@_equation("EQ-LINALG-KKT-004")
@_equation("EQ-OPT-QP-001")
@_scientific_method(
    "uncertis.solve_equality_qp", operation="numerics.optimize.equality_constrained_qp"
)
def solve_equality_qp(
    hessian: Sequence[Sequence[float]],
    linear: Sequence[float],
    jacobian: Sequence[Sequence[float]] | None = None,
    rhs: Sequence[float] | None = None,
    *,
    method: Literal["auto", "kkt", "schur", "nullspace"] = "auto",
    regularization: float = 0.0,
    dual_regularization: float = 0.0,
    constraint_scaling: bool = False,
    redundant_constraints: Literal["refuse", "drop"] = "refuse",
    tolerance: float = 1e-8,
    rank_tolerance: float | None = None,
    consistency_tolerance: float = 1e-9,
    curvature_tolerance: float | None = None,
    symmetry_tolerance: float = 1e-10,
    refinement_steps: int = 2,
) -> EqualityQPResult:
    """Solve ``min 1/2 x'Hx + q'x`` subject to ``A x = b`` by a dense route.

    The routes, the second-order test and the constraint diagnostics are
    described in the module docstring. ``method="auto"`` takes ``"schur"`` when
    ``H + delta I`` has a Cholesky factor and ``"kkt"`` otherwise. Failure
    states are returned in ``status``, not hidden: a stationary point of a
    problem that is unbounded below is returned with ``is_minimizer = False``
    and status ``"unbounded_certified"``.

    Args:
        hessian: Symmetric ``n x n`` matrix ``H`` (symmetry is checked).
        linear: ``q``.
        jacobian: ``A`` (``m x n``) or ``None``.
        rhs: ``b`` (required with ``jacobian``).
        method: ``"auto"``, ``"kkt"``, ``"schur"`` or ``"nullspace"``.
        regularization: Explicit shift ``delta >= 0`` added to ``H`` in the
            solve (reported; the residual is of the original problem).
        dual_regularization: Explicit shift ``gamma >= 0`` of the constraint
            block (not available for ``"nullspace"``).
        constraint_scaling: Divide every constraint row by its largest entry
            before solving and map the multipliers back.
        redundant_constraints: ``"refuse"`` (status ``"singular"``) or
            ``"drop"`` the redundant rows of a consistent system.
        tolerance: Bound on the scaled KKT residuals for ``"converged"``.
        rank_tolerance: As in
            :func:`~uncertis.numerics.linalg.analyze_equality_constraints`.
        consistency_tolerance: As there.
        curvature_tolerance: Eigenvalues of ``Z'HZ`` within this absolute
            bound of zero count as zero (default ``1e-10 max|H|``).
        symmetry_tolerance: Allowed asymmetry of ``H`` relative to ``max|H|``.
        refinement_steps: Refinement steps of the ``"kkt"`` route.

    Returns:
        An :class:`EqualityQPResult`.

    Raises:
        TypeError: If an option has the wrong type.
        ValueError: If a shape or option is invalid, ``H`` is not symmetric,
            or ``dual_regularization`` is combined with ``"nullspace"``.

    Equation:
        [EQ-OPT-QP-001].

    References:
        [EQ-OPT-QP-001], [EQ-LINALG-KKT-001], [EQ-LINALG-KKT-002],
        [EQ-LINALG-KKT-003], [EQ-LINALG-KKT-004].

    """
    integer_at_least(refinement_steps, "refinement_steps", 0)
    if rank_tolerance is not None:
        known_number(rank_tolerance, "rank_tolerance")
    known_number(consistency_tolerance, "consistency_tolerance")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    if redundant_constraints not in ("refuse", "drop"):
        raise ValueError("redundant_constraints must be 'refuse' or 'drop'")
    if not isinstance(constraint_scaling, bool):
        raise TypeError("constraint_scaling must be bool")
    delta = _nonneg(regularization, "regularization")
    gamma = _nonneg(dual_regularization, "dual_regularization")
    tol = _nonneg(tolerance, "tolerance")
    if method == "nullspace" and gamma > 0.0:
        raise ValueError("dual_regularization is not available for 'nullspace'")
    h = as_matrix(hessian, name="hessian", square=True)
    check_symmetric(h, symmetry_tolerance)
    # One symmetric matrix on every route (the factorization of the KKT matrix
    # checks symmetry with its own tolerance).
    h = tuple(
        tuple(0.5 * (h[i][j] + h[j][i]) for j in range(len(h))) for i in range(len(h))
    )
    n = len(h)
    q = as_vector(linear, name="linear")
    if len(q) != n:
        raise ValueError("linear must match the hessian")
    h_scale = max(abs(v) for row in h for v in row)
    ctol = (
        1e-10 * h_scale
        if curvature_tolerance is None
        else _nonneg(curvature_tolerance, "curvature_tolerance")
    )
    a_full: Matrix | None = None
    b_full: Vector = ()
    analysis: ConstraintAnalysis | None = None
    if jacobian is not None:
        a_full = as_matrix(jacobian, name="jacobian")
        if rhs is None:
            raise ValueError("rhs is required with a jacobian")
        b_full = as_vector(rhs, name="rhs")
        if len(a_full[0]) != n or len(b_full) != len(a_full):
            raise ValueError("jacobian and rhs must match the hessian")
    m_full = 0 if a_full is None else len(a_full)

    def result(
        status: str,
        reason: str,
        *,
        used: str,
        x: Vector | None = None,
        lam: Vector | None = None,
        second: Literal[
            "positive_definite", "negative_curvature", "semidefinite"
        ] = "positive_definite",
        min_eig: float = math.nan,
        direction: Vector | None = None,
        dropped: tuple[int, ...] = (),
        scale: Vector | None = None,
        inertia: tuple[int, int, int] | None = None,
        scaled_kkt: KKTResidual | None = None,
        steps: int = 0,
        backward: float = math.nan,
    ) -> EqualityQPResult:
        """Assemble the result record, computing the original residual.

        References:
            [EQ-OPT-QP-001]. No further equation is evaluated.

        """
        residual = None
        if x is not None and lam is not None:
            residual = kkt_residual(h, q, a_full, b_full or None, x, lam)
        converged = status == "converged"
        multiplier_nullspace = analysis.left_null_space if analysis else ()
        return EqualityQPResult(
            x=x,
            multipliers=lam,
            objective=residual.objective if residual else math.nan,
            status=status,
            converged=converged,
            stop_reason=reason,
            method=used,
            is_minimizer=converged,
            kkt=residual,
            scaled_kkt=scaled_kkt,
            inertia=inertia,
            second_order=second,
            reduced_hessian_min_eigenvalue=min_eig,
            negative_curvature_direction=direction,
            analysis=analysis,
            multipliers_unique=analysis is None or analysis.rank == m_full,
            multiplier_null_space=multiplier_nullspace,
            dropped_rows=dropped,
            primal_regularization=delta,
            dual_regularization=gamma,
            constraint_scale=scale,
            refinement_steps=steps,
            backward_error=backward,
        )

    kept: tuple[int, ...] = ()
    if a_full is not None:
        analysis = analyze_equality_constraints(
            a_full,
            b_full,
            rank_tolerance=rank_tolerance,
            consistency_tolerance=consistency_tolerance,
        )
        if analysis.status == "inconsistent":
            return result(
                "infeasible_certified", "inconsistent_constraints", used="none"
            )
        if analysis.status == "ambiguous":
            return result(
                "suspected_infeasible", "certificate_not_verified", used="none"
            )
        if analysis.rank < m_full and redundant_constraints == "refuse":
            return result("singular", "redundant_constraints", used="none")
        kept = analysis.pivot_rows if analysis.rank < m_full else tuple(range(m_full))
    dropped = tuple(i for i in range(m_full) if i not in kept)
    rows: Matrix | None = None
    b_kept: Vector = ()
    row_scale: Vector | None = None
    if a_full is not None and kept:
        rows = tuple(a_full[i] for i in kept)
        b_kept = tuple(b_full[i] for i in kept)
        if constraint_scaling:
            factors = tuple(1.0 / max(abs(v) for v in row) for row in rows)
            rows = tuple(
                tuple(f * v for v in row) for f, row in zip(factors, rows, strict=True)
            )
            b_kept = tuple(f * v for f, v in zip(factors, b_kept, strict=True))
            row_scale = factors
    rank_tol = max(m_full, n) * _EPS if rank_tolerance is None else rank_tolerance

    # Second-order condition on null(A) for the ORIGINAL Hessian.
    if rows is None:
        basis: tuple[Vector, ...] = tuple(
            tuple(1.0 if i == j else 0.0 for i in range(n)) for j in range(n)
        )
    else:
        basis = _orthonormal_null_space(rows, rank_tolerance=rank_tol)
    second: Literal["positive_definite", "negative_curvature", "semidefinite"]
    min_eig = math.nan
    direction: Vector | None = None
    direction_verified = False
    if basis:
        reduced, _ = _reduced_hessian(h, basis)
        values, vectors = symmetric_eigen(reduced)
        min_eig = values[0]
        if min_eig < -ctol:
            second = "negative_curvature"
            coefficients = [vectors[i][0] for i in range(len(basis))]
            raw = [
                math.fsum(c * z[k] for c, z in zip(coefficients, basis, strict=True))
                for k in range(n)
            ]
            length = math.hypot(*raw)
            direction = tuple(v / length for v in raw)
            curvature = _dot(direction, _matvec(h, direction))
            along = _matvec(rows, direction) if rows is not None else ()
            a_size = (
                max((abs(v) for row in rows for v in row), default=0.0) if rows else 0.0
            )
            direction_verified = curvature < 0.0 and curvature <= 0.5 * min_eig
            if along:
                direction_verified = direction_verified and _norm_inf(along) <= (
                    1e-10 * a_size * math.fsum(abs(v) for v in direction)
                )
        elif min_eig <= ctol:
            second = "semidefinite"
        else:
            second = "positive_definite"
    else:
        second = "positive_definite"

    finish = partial(
        result,
        second=second,
        min_eig=min_eig,
        direction=direction,
        dropped=dropped,
        scale=row_scale,
    )
    if second == "semidefinite":
        return finish("singular", "reduced_hessian_singular", used="none")
    if second == "negative_curvature" and not direction_verified:
        unverified = partial(
            result,
            second=second,
            min_eig=min_eig,
            dropped=dropped,
            scale=row_scale,
        )
        return unverified("singular", "negative_curvature_unverified", used="none")

    shifted = tuple(
        tuple(v + (delta if i == j else 0.0) for j, v in enumerate(row))
        for i, row in enumerate(h)
    )
    lower: Matrix | None = None
    if method in ("auto", "schur"):
        try:
            lower = cholesky(shifted)
        except ValueError:
            lower = None
        if lower is not None and method == "auto":
            # A Cholesky factor of a numerically singular matrix can exist with
            # a pivot at rounding level; the Schur route then amplifies noise.
            # ``auto`` takes it only for well conditioned pivots.
            pivots = [lower[i][i] for i in range(len(lower))]
            if min(pivots) ** 2 < math.sqrt(_EPS) * max(pivots) ** 2:
                lower = None
    used = method
    if method == "auto":
        used = "schur" if lower is not None else "kkt"
    if used == "schur" and lower is None:
        status = (
            "unbounded_certified" if second == "negative_curvature" else "unsupported"
        )
        reason = (
            "negative_curvature_on_null_space"
            if second == "negative_curvature"
            else "hessian_not_positive_definite"
        )
        return finish(status, reason, used="schur")

    x: Vector
    lam_kept: Vector
    inertia: tuple[int, int, int] | None = None
    steps = 0
    backward = math.nan
    try:
        if used == "kkt":
            matrix = assemble_kkt_matrix(h, rows, primal_shift=delta, dual_shift=gamma)
            right = (*(-v for v in q), *b_kept)
            solved = solve_symmetric_indefinite(
                matrix, right, refinement_steps=refinement_steps
            )
            x, lam_kept = solved.solution[:n], solved.solution[n:]
            inertia, steps, backward = (
                solved.inertia,
                solved.refinement_steps,
                solved.backward_error,
            )
        elif used == "schur":
            assert lower is not None
            factor = lower

            def h_solve(vector: Vector) -> Vector:
                """Return ``(H + delta I)^-1 v`` from the Cholesky factor.

                References:
                    [EQ-LINALG-KKT-002].

                """
                return cholesky_solve(factor, tuple(vector))

            hinv_q = h_solve(q)
            if rows is None:
                x, lam_kept = tuple(-v for v in hinv_q), ()
                inertia = (n, 0, 0)
            else:
                schur, _ = dense_schur_complement(h_solve, rows, dual_shift=gamma)
                a_hinv_q = _matvec(rows, hinv_q)
                right = tuple(-bi - ai for bi, ai in zip(b_kept, a_hinv_q, strict=True))
                try:
                    lam_kept = solve_spd(schur, right)
                except ValueError as error:
                    raise NumericallySingularError(
                        "the Schur complement is not positive definite"
                    ) from error
                inertia = (n, len(rows), 0)
                at_lam = _matvec(transpose(rows), lam_kept)
                x = tuple(
                    -v
                    for v in h_solve(
                        tuple(qi + ti for qi, ti in zip(q, at_lam, strict=True))
                    )
                )
        else:
            x, lam_kept, reduced_inertia = _nullspace_route(
                shifted, q, rows, b_kept, basis, rank_tol
            )
            m_rows = 0 if rows is None else len(rows)
            r_pos, r_neg, r_zero = reduced_inertia or (0, 0, 0)
            inertia = (m_rows + r_pos, m_rows + r_neg, r_zero)
    except SolutionOverflowError:
        return finish("nonfinite", "solution_not_finite", used=used, inertia=inertia)
    except NumericallySingularError:
        if second == "negative_curvature":
            return finish(
                "unbounded_certified",
                "negative_curvature_on_null_space",
                used=used,
                inertia=inertia,
            )
        return finish("singular", "singular_system", used=used, inertia=inertia)

    if not all(math.isfinite(v) for v in (*x, *lam_kept)):
        return finish("nonfinite", "solution_not_finite", used=used, inertia=inertia)

    scaled_residual = None
    if row_scale is not None and rows is not None:
        scaled_residual = kkt_residual(h, q, rows, b_kept, x, lam_kept)
    full = [0.0] * m_full
    for index, value in zip(
        kept,
        lam_kept if row_scale is None else _unscale(lam_kept, row_scale),
        strict=True,
    ):
        full[index] = value
    multipliers: Vector = tuple(full)
    measured = kkt_residual(h, q, a_full, b_full or None, x, multipliers)
    if second == "negative_curvature":
        status, reason = "unbounded_certified", "negative_curvature_on_null_space"
    elif measured.scaled_stationarity <= tol and measured.scaled_equality <= tol:
        status, reason = "converged", "kkt_residual"
    else:
        status = "stagnation"
        reason = "regularized_residual" if delta > 0.0 or gamma > 0.0 else "residual"
    return finish(
        status,
        reason,
        used=used,
        x=x,
        lam=multipliers,
        inertia=inertia,
        scaled_kkt=scaled_residual,
        steps=steps,
        backward=backward,
    )


@_equation("EQ-OPT-QP-001")
def _unscale(multipliers: Vector, factors: Vector) -> Vector:
    """Map multipliers of the row-scaled system back: ``lambda = T lambda_hat``.

    References:
        [EQ-OPT-QP-001].

    """
    return tuple(f * m for f, m in zip(factors, multipliers, strict=True))


@_equation("EQ-LINALG-KKT-003")
@_equation("EQ-OPT-QP-001")
def _nullspace_route(
    shifted: Matrix,
    q: Vector,
    rows: Matrix | None,
    b: Vector,
    basis: tuple[Vector, ...],
    rank_tolerance: float,
) -> tuple[Vector, Vector, tuple[int, int, int] | None]:
    """Solve by ``x = x_p + Z w`` and recover the multipliers by elimination.

    ``x_p`` is a basic solution of ``A x = b``; the reduced system
    ``(Z'HZ) w = -Z'(H x_p + q)`` is symmetric and solved with the indefinite
    factorization (so an indefinite reduced Hessian is allowed); the
    multipliers solve ``A'lambda = -(H x + q)`` by elimination, a consistent
    system when ``x`` is stationary.

    References:
        [EQ-OPT-QP-001], [EQ-LINALG-KKT-003].

    """
    n = len(q)
    if rows is None:
        x_p: Vector = (0.0,) * n
    else:
        x_p, _ = _basic_solution(_echelon(rows, rank_tolerance=rank_tolerance), b)
    inertia: tuple[int, int, int] | None = None
    x = x_p
    if basis:
        reduced, hz = _reduced_hessian(shifted, basis)
        h_xp = _matvec(shifted, x_p)
        right = tuple(
            -_dot(z, tuple(u + v for u, v in zip(h_xp, q, strict=True))) for z in basis
        )
        solved = solve_symmetric_indefinite(reduced, right)
        inertia = solved.inertia
        del hz
        x = tuple(
            math.fsum(
                [
                    x_p[k],
                    *(w * z[k] for w, z in zip(solved.solution, basis, strict=True)),
                ]
            )
            for k in range(n)
        )
    if rows is None:
        return x, (), inertia
    gradient = tuple(u + v for u, v in zip(_matvec(shifted, x), q, strict=True))
    lam, _ = _basic_solution(
        _echelon(transpose(rows), rank_tolerance=rank_tolerance),
        tuple(-g for g in gradient),
    )
    return x, lam, inertia
