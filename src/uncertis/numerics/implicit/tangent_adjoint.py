"""Tangent and adjoint derivatives of an implicit solve, with a certificate.

A model output ``u`` is often defined only through a solve: either a linear
system ``A(theta) u = b(theta)`` or a nonlinear residual equation
``F(u, theta) = 0``. Differentiating the solve does not need the solver's
iterations; implicit differentiation of the defining equation gives two
products with one linear system each (classical, not read in this work; the
derivation is in ADR-0344):

* the tangent for a parameter direction ``d`` solves
  ``A du = db - dA u`` for the linear form and ``F_u du = -F_theta d`` for
  the residual form [EQ-IMPL-LIN-001], [EQ-IMPL-RES-001];
* the adjoint of a scalar goal ``q(u, theta)`` solves ``A' lambda = q_u``
  (``F_u' lambda = q_u``) once, and the whole gradient follows as
  ``q_theta + lambda' (b_theta - A_theta u)`` (``q_theta - F_theta' lambda``)
  [EQ-IMPL-LIN-002], [EQ-IMPL-RES-002].

The transpose solve uses the transposed matrix itself, so it is correct for
a nonsymmetric ``A``; replacing it by ``A`` returns a different vector,
which fails the defining identity ``<lambda, A v> = <q_u, v>`` (that is,
``A' lambda = q_u``) for some ``v``. The adjoint residual of the certificate
is computed from the columns of ``A`` itself, so it detects that error.

Certification
    Every result carries an :class:`ImplicitCertificate`. A derivative is
    returned only if (i) the matrix passes the pivot test of
    :func:`uncertis.numerics.linalg.lu_solve` (a pivot not above ``1e-14 *
    max(1, max|A|)`` is singular, so the scale of ``A`` should be near one),
    (ii) every linear solve has a scaled backward error
    ``|rhs - M x|_inf / (|M|_inf |x|_inf + |rhs|_inf)`` of at most the
    tolerance [EQ-IMPL-CERT-001], (iii) the tangent and adjoint equations,
    recomputed from the original ``A``, ``F_u`` and ``F_theta`` (not from the
    matrix that was solved), have a scaled residual of at most the
    tolerance, and (iv) for the residual form the primal point is converged:
    the Newton correction ``du = F_u^-1 F(u, theta)`` satisfies
    ``|du_i| <= tolerance * max(|u_i|, u_floor)`` for every component, so a
    small component is checked against its own size and not against the
    largest one. Where every ``|F_k|`` is within eight ulps of
    ``(|F_u| |u|)_k`` the residual is at its rounding level and the
    correction is compared with ``tolerance * max(|u|_inf, u_floor)``
    instead, so an exactly zero component of a converged root is accepted.
    That test does not change when ``F`` is multiplied by a
    constant or a row or column of the system is rescaled; ``u_floor``
    (default ``1e-12``) is the unit of ``u`` below which a root is treated
    as zero, so pass a value suited to your units when a root is near zero.
    For the linear form the primal solve is computed here, and its backward
    error is gated by (ii).
    A singular system raises :class:`SingularSystemError`; an unconverged
    residual-form point raises :class:`PrimalNotConvergedError` unless the
    caller passes ``allow_uncertified=True``, which returns the result with
    ``certificate.certified == False``. A callable ``A`` or ``b`` needs its
    derivative argument (a ``None`` would silently mean zero), and a goal
    value or goal gradient that is not finite, or has the wrong shape,
    raises :class:`ImplicitDerivativeError`. There is no silent fallback.

Assumptions:
    The residual is differentiable near the solution, the solution is
    locally unique and regular (``F_u`` nonsingular), and the supplied
    derivatives are those of the same discrete equation that was solved. The
    gradient of an inexact solution is the exact derivative of the nearby
    problem only to the accuracy of the scaled residuals in the certificate;
    no bound on the gradient error is computed. Each linear solve factorizes
    its matrix again (no factorization is reused), and the certificate counts
    them.

Common pitfalls:
    - ``u`` that is only close to a root is refused, not corrected: refine it
      first or pass ``solver`` and a looser ``tolerance`` you can defend. A
      root at (or within ``u_floor`` of) zero needs a suitable ``u_floor``.
    - The Newton-correction test refuses an accurate root when ``F_u`` is
      badly conditioned (condition about 4e9) or when ``F`` is written with
      cancellation (``exp(u) - 1 - theta`` at small ``theta``; use
      ``expm1``): the rounding in ``F`` is amplified by ``F_u^-1``. Rewrite
      ``F`` or loosen ``tolerance`` for such a problem.
    - A pole of a function in the goal or residual (``admath.sqrt`` at 0)
      raises the error of :mod:`uncertis.numerics.autodiff.forward` unchanged.
    - A scalar system ``theta u - 4 = 0`` at ``theta = 0`` has no regular
      solution; the pivot test refuses it.
    - Automatic differentiation of the residual or goal needs code written
      with operators and :class:`~uncertis.numerics.admath` functions; give
      ``jacobian_u`` and ``jacobian_theta`` otherwise.

References:
    [REF-GRIEWANK-WALTHER-2008] (implicit and adjoint differentiation,
    classical, not read in this work), [REF-GOLUB-VANLOAN-2013] (pivoted
    elimination).

"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import infinity_norm as _norm_vector
from uncertis.core.validation import require_finite_real
from uncertis.numerics.autodiff.forward import gradient as _ad_gradient
from uncertis.numerics.autodiff.forward import jacobian as _ad_jacobian
from uncertis.numerics.implicit._shared import scaled as _scaled
from uncertis.numerics.linalg.dense import lu_solve, matvec, transpose

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]

IMPLICIT_TOLERANCE = 1e-10
IMPLICIT_RESIDUAL_TOLERANCE = 1e-8
IMPLICIT_U_FLOOR = 1e-12
_EPS = sys.float_info.epsilon
_ROUNDING_ULPS = 8.0

__all__ = [
    "IMPLICIT_RESIDUAL_TOLERANCE",
    "IMPLICIT_U_FLOOR",
    "IMPLICIT_TOLERANCE",
    "ImplicitAdjoint",
    "ImplicitCertificate",
    "ImplicitDerivativeError",
    "ImplicitTangent",
    "PrimalNotConvergedError",
    "SingularSystemError",
    "linear_implicit_adjoint",
    "linear_implicit_tangent",
    "residual_implicit_adjoint",
    "residual_implicit_tangent",
]


class ImplicitDerivativeError(ValueError):
    """An implicit derivative was refused instead of returned.

    Base class of :class:`SingularSystemError` and
    :class:`PrimalNotConvergedError`. Shape and finiteness errors of the
    inputs raise it directly.

    References:
        [EQ-IMPL-CERT-001].

    """


class SingularSystemError(ImplicitDerivativeError):
    """The system matrix or ``F_u`` is singular or numerically singular.

    Raised when the pivot test of :func:`uncertis.numerics.linalg.lu_solve` fails or a
    linear solve has a scaled backward error above the tolerance.

    References:
        [EQ-IMPL-CERT-001].

    """


class PrimalNotConvergedError(ImplicitDerivativeError):
    """The primal point does not satisfy its equation to the tolerance.

    The derivative of an unconverged iterate is not the derivative of the
    solution, so it is not certified.

    References:
        [EQ-IMPL-CERT-001].

    """


@dataclass(frozen=True)
class ImplicitCertificate:
    """Residuals and counts that qualify one implicit derivative.

    Attributes:
        method: ``"linear"`` for ``A u = b`` or ``"residual"`` for
            ``F(u, theta) = 0``.
        primal_residual_norm: ``|b - A u|_inf`` or ``|F(u, theta)|_inf``.
        primal_residual: Primal measure compared with ``tolerance``: for the
            residual form ``max_i |(F_u^-1 F)_i| / max(|u_i|, u_floor)``
            (``|F_u^-1 F|_inf / max(|u|_inf, u_floor)`` when ``F`` is at
            its rounding level), for
            the linear form the scaled backward error of the primal solve.
        adjoint_residual: Scaled ``|M' lambda - q_u|_inf`` for an adjoint
            result, ``None`` for a tangent result.
        tangent_residual: Scaled residual of the tangent equation for a
            tangent result, ``None`` for an adjoint result.
        solve_residual: Largest scaled backward error over the linear solves.
        tolerance: Tolerance the three scaled residuals were compared with.
        solves: Number of linear solves (each one factorizes its matrix).
        certified: ``False`` only when the primal residual exceeded the
            tolerance and the caller allowed that.

    References:
        [EQ-IMPL-CERT-001].

    """

    method: str
    primal_residual_norm: float
    primal_residual: float
    adjoint_residual: float | None
    tangent_residual: float | None
    solve_residual: float
    tolerance: float
    solves: int
    certified: bool


@dataclass(frozen=True)
class ImplicitTangent:
    """Solution and tangent of an implicit solve for one direction.

    Attributes:
        u: The solution at ``theta``.
        tangent: ``du``, the derivative of ``u`` along the direction.
        certificate: Residuals and solve count.

    References:
        [EQ-IMPL-LIN-001], [EQ-IMPL-RES-001].

    """

    u: Vector
    tangent: Vector
    certificate: ImplicitCertificate


@dataclass(frozen=True)
class ImplicitAdjoint:
    """Solution, adjoint vector and gradient of a scalar goal.

    Attributes:
        u: The solution at ``theta``.
        goal: The goal value ``q(u, theta)``.
        adjoint: ``lambda`` from the transpose solve.
        gradient: ``dq/dtheta`` with one entry per parameter.
        certificate: Residuals and solve count.

    References:
        [EQ-IMPL-LIN-002], [EQ-IMPL-RES-002].

    """

    u: Vector
    goal: float
    adjoint: Vector
    gradient: Vector
    certificate: ImplicitCertificate


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _vector(name: str, values: Sequence[float], size: int | None = None) -> Vector:
    """Return finite floats of a sequence, optionally of a required length.

    Args:
        name: Argument name for messages.
        values: Candidate sequence.
        size: Required length, or ``None`` for any non-empty length.

    Returns:
        The values as a tuple of floats.

    Raises:
        ImplicitDerivativeError: If it is not a sequence, has the wrong
            length, is empty, or holds a non-finite number.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ImplicitDerivativeError(f"{name} must be a sequence of numbers")
    if not values or (size is not None and len(values) != size):
        expected = "non-empty" if size is None else f"of length {size}"
        raise ImplicitDerivativeError(f"{name} must be {expected}")
    try:
        return tuple(require_finite_real(v, name=name) for v in values)
    except (TypeError, ValueError) as error:
        raise ImplicitDerivativeError(str(error)) from error


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _matrix(
    name: str, values: Sequence[Sequence[float]], rows: int, cols: int
) -> Matrix:
    """Return a finite ``rows x cols`` matrix as a tuple of float tuples.

    Args:
        name: Argument name for messages.
        values: Candidate rows.
        rows: Required row count.
        cols: Required column count.

    Returns:
        The matrix as a tuple of rows.

    Raises:
        ImplicitDerivativeError: On a shape mismatch or non-finite entry.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ImplicitDerivativeError(f"{name} must be a sequence of rows")
    if len(values) != rows:
        raise ImplicitDerivativeError(f"{name} must have {rows} rows")
    return tuple(_vector(name, row, cols) for row in values)


@_equation("EQ-IMPL-CERT-001")
def _norm_matrix(matrix: Matrix) -> float:
    """Return the infinity norm, the largest absolute row sum.

    Args:
        matrix: Matrix rows.

    Returns:
        ``max_i sum_j |M_ij|``.

    References:
        [EQ-IMPL-CERT-001].

    """
    return max((math.fsum(abs(v) for v in row) for row in matrix), default=0.0)


@_equation("EQ-IMPL-CERT-001")
def _check_floor(u_floor: float) -> float:
    """Validate a positive finite reference magnitude for the primal test.

    Args:
        u_floor: Candidate floor.

    Returns:
        The floor as a float.

    Raises:
        ImplicitDerivativeError: If it is not positive and finite.

    References:
        [EQ-IMPL-CERT-001].

    """
    try:
        value = require_finite_real(u_floor, name="u_floor")
    except (TypeError, ValueError) as error:
        raise ImplicitDerivativeError(str(error)) from error
    if value <= 0.0:
        raise ImplicitDerivativeError("u_floor must be positive")
    return value


@_equation("EQ-IMPL-CERT-001")
def _check_tolerance(tolerance: float) -> float:
    """Validate a positive finite tolerance.

    Args:
        tolerance: Candidate tolerance.

    Returns:
        The tolerance as a float.

    Raises:
        ImplicitDerivativeError: If it is not positive and finite.

    References:
        [EQ-IMPL-CERT-001].

    """
    try:
        value = require_finite_real(tolerance, name="tolerance")
    except (TypeError, ValueError) as error:
        raise ImplicitDerivativeError(str(error)) from error
    if value <= 0.0:
        raise ImplicitDerivativeError("tolerance must be positive")
    return value


class _Solver:
    """Linear solves with a backward-error check and a solve counter."""

    @_equation("EQ-IMPL-CERT-001")
    def __init__(self, tolerance: float) -> None:
        """Start a solver with no solves recorded.

        Args:
            tolerance: Largest accepted scaled backward error.

        References:
            [EQ-IMPL-CERT-001].

        """
        self.tolerance = tolerance
        self.count = 0
        self.worst = 0.0

    @_equation("EQ-IMPL-CERT-001")
    @_equation("EQ-LINALG-004")
    def solve(self, matrix: Matrix, rhs: Vector) -> Vector:
        """Solve ``M x = rhs`` by pivoted elimination and check the residual.

        Args:
            matrix: Square matrix ``M``.
            rhs: Right-hand side of the same length.

        Returns:
            The solution ``x``.

        Raises:
            SingularSystemError: If the pivot test fails or the scaled
                backward error exceeds the tolerance.

        References:
            [EQ-IMPL-CERT-001], [EQ-LINALG-004].

        """
        self.count += 1
        try:
            x = lu_solve(matrix, rhs)
        except ValueError as error:
            raise SingularSystemError(
                f"the system is singular to working precision: {error}"
            ) from error
        residual = [r - m for r, m in zip(rhs, matvec(matrix, x), strict=True)]
        scale = _norm_matrix(matrix) * _norm_vector(x) + _norm_vector(rhs)
        backward = _scaled(_norm_vector(residual), scale)
        self.worst = max(self.worst, backward)
        if not backward <= self.tolerance:
            raise SingularSystemError(
                f"linear solve backward error {backward:.3e} exceeds the "
                f"tolerance {self.tolerance:.3e}; the matrix is numerically "
                "singular"
            )
        return x


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _resolve(spec: Any, theta: Vector) -> Any:
    """Return ``spec(theta)`` for a callable, else ``spec`` itself.

    Args:
        spec: A value or a callable of ``theta``.
        theta: Parameter vector.

    Returns:
        The resolved value.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    return spec(theta) if callable(spec) else spec


@_equation("EQ-IMPL-LIN-001")
@_equation("EQ-IMPL-LIN-002")
def _derivative_list(
    name: str,
    spec: Any,
    theta: Vector,
    shape: tuple[int, int] | int,
) -> tuple[Any, ...]:
    """Return the parameter derivatives of a matrix or right-hand side.

    Args:
        name: Argument name for messages.
        spec: ``None`` (all zero), a sequence of ``p`` derivatives, or a
            callable of ``theta`` returning such a sequence.
        theta: Parameter vector of length ``p``.
        shape: ``(n, n)`` for matrices or ``n`` for vectors.

    Returns:
        ``p`` validated derivatives, ``d object / d theta_j``.

    Raises:
        ImplicitDerivativeError: If the count or a shape is wrong.

    References:
        [EQ-IMPL-LIN-001], [EQ-IMPL-LIN-002].

    """
    p = len(theta)
    if spec is None:
        if isinstance(shape, tuple):
            return tuple(((0.0,) * shape[1],) * shape[0] for _ in range(p))
        return tuple((0.0,) * shape for _ in range(p))
    items = _resolve(spec, theta)
    if isinstance(items, str | bytes) or not isinstance(items, Sequence):
        raise ImplicitDerivativeError(f"{name} must be a sequence of derivatives")
    if len(items) != p:
        raise ImplicitDerivativeError(
            f"{name} must hold one derivative per parameter ({p})"
        )
    if isinstance(shape, tuple):
        return tuple(_matrix(name, item, shape[0], shape[1]) for item in items)
    return tuple(_vector(name, item, shape) for item in items)


@_equation("EQ-IMPL-LIN-001")
@_equation("EQ-IMPL-LIN-002")
def _linear_data(
    matrix: Any,
    rhs: Any,
    theta: Vector,
    matrix_derivatives: Any,
    rhs_derivatives: Any,
) -> tuple[Matrix, Vector, tuple[Any, ...], tuple[Any, ...]]:
    """Resolve and validate ``A``, ``b`` and their parameter derivatives.

    Args:
        matrix: Matrix or callable of ``theta``.
        rhs: Vector or callable of ``theta``.
        theta: Parameter vector.
        matrix_derivatives: ``dA/dtheta_j`` list, callable, or ``None``.
        rhs_derivatives: ``db/dtheta_j`` list, callable, or ``None``.

    Returns:
        ``(A, b, dA, db)`` validated to a common size ``n``.

    Raises:
        ImplicitDerivativeError: On any shape mismatch.

    References:
        [EQ-IMPL-LIN-001], [EQ-IMPL-LIN-002].

    """
    if callable(matrix) and matrix_derivatives is None:
        raise ImplicitDerivativeError(
            "a callable matrix needs matrix_derivatives (None would mean zero)"
        )
    if callable(rhs) and rhs_derivatives is None:
        raise ImplicitDerivativeError(
            "a callable rhs needs rhs_derivatives (None would mean zero)"
        )
    raw_matrix = _resolve(matrix, theta)
    if isinstance(raw_matrix, str | bytes) or not isinstance(raw_matrix, Sequence):
        raise ImplicitDerivativeError("matrix must be a sequence of rows")
    n = len(raw_matrix)
    if n == 0:
        raise ImplicitDerivativeError("matrix must be non-empty")
    a = _matrix("matrix", raw_matrix, n, n)
    b = _vector("rhs", _resolve(rhs, theta), n)
    d_a = _derivative_list("matrix_derivatives", matrix_derivatives, theta, (n, n))
    d_b = _derivative_list("rhs_derivatives", rhs_derivatives, theta, n)
    return a, b, d_a, d_b


@_equation("EQ-IMPL-CERT-001")
def _primal_gate(
    scaled: float, tolerance: float, allow_uncertified: bool, label: str
) -> bool:
    """Decide whether the primal residual certifies the derivative.

    Args:
        scaled: Scaled primal residual.
        tolerance: Accepted scaled residual.
        allow_uncertified: Return ``False`` instead of raising.
        label: Name of the equation for the message.

    Returns:
        ``True`` if the residual is within the tolerance.

    Raises:
        PrimalNotConvergedError: If it is not and ``allow_uncertified`` is
            false.

    References:
        [EQ-IMPL-CERT-001].

    """
    if scaled <= tolerance:
        return True
    if allow_uncertified:
        return False
    raise PrimalNotConvergedError(
        f"the Newton correction of the primal point for {label} is "
        f"{scaled:.3e} relative to max(|u_i|, u_floor), above the tolerance "
        f"{tolerance:.3e}; the derivative is not certified. For a root near "
        "zero pass a u_floor in the units of u"
    )


@_equation("EQ-IMPL-LIN-001")
def _combine(
    theta_count: int,
    weights: Vector,
    items: tuple[Any, ...],
) -> Any:
    """Return ``sum_j weights_j * items_j`` for matrices or vectors.

    Args:
        theta_count: Number of parameters ``p``.
        weights: Direction components.
        items: ``p`` matrices or vectors of one shape.

    Returns:
        The weighted sum, of the shape of the items.

    References:
        [EQ-IMPL-LIN-001].

    """
    first = items[0]
    if isinstance(first[0], tuple):
        rows = len(first)
        cols = len(first[0])
        return tuple(
            tuple(
                math.fsum(weights[k] * items[k][i][j] for k in range(theta_count))
                for j in range(cols)
            )
            for i in range(rows)
        )
    return tuple(
        math.fsum(weights[k] * items[k][i] for k in range(theta_count))
        for i in range(len(first))
    )


@_equation("EQ-IMPL-CERT-001")
@_equation("EQ-IMPL-LIN-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 15.1",
    review="locator_checked",
    relation="background",
    note=(
        "The chapter preview did not expose the tangent formula for a "
        "parameter-dependent coefficient matrix and right-hand side. Locator read in "
        "the archived copy saved by hand."
    ),
)
@_scientific_method(
    "uncertis.linear_implicit_tangent",
    operation="numerics.implicit.linear_implicit_derivative",
)
def linear_implicit_tangent(
    matrix: Any,
    rhs: Any,
    theta: Sequence[float],
    direction: Sequence[float],
    *,
    matrix_derivatives: Any = None,
    rhs_derivatives: Any = None,
    tolerance: float = IMPLICIT_TOLERANCE,
) -> ImplicitTangent:
    """Return ``u`` and ``du = A^-1 (db - dA u)`` for ``A(theta) u = b(theta)``.

    Args:
        matrix: Square ``A`` or a callable ``theta -> A``.
        rhs: Vector ``b`` or a callable ``theta -> b``.
        theta: Parameter point of length ``p``.
        direction: Parameter direction of length ``p``.
        matrix_derivatives: ``p`` matrices ``dA/dtheta_j`` (or a callable of
            ``theta`` returning them); ``None`` means ``A`` does not depend
            on ``theta`` and is refused when ``matrix`` is a callable.
        rhs_derivatives: ``p`` vectors ``db/dtheta_j`` (or a callable);
            ``None`` means ``b`` does not depend on ``theta`` and is refused
            when ``rhs`` is a callable.
        tolerance: Accepted scaled residual of the solves and of the
            tangent equation.

    Returns:
        The solution, the tangent and a certificate with two solves.

    Raises:
        SingularSystemError: If ``A`` is singular or numerically singular.
        ImplicitDerivativeError: On a shape mismatch or non-finite input, or
            a tangent residual above the tolerance.

    Equation:
        [EQ-IMPL-LIN-001], [EQ-IMPL-CERT-001].

    References:
        [EQ-IMPL-LIN-001], [REF-GRIEWANK-WALTHER-2008, Section 15.1].

    """
    tol = _check_tolerance(tolerance)
    point = _vector("theta", theta)
    step = _vector("direction", direction, len(point))
    a, b, d_a, d_b = _linear_data(
        matrix, rhs, point, matrix_derivatives, rhs_derivatives
    )
    solver = _Solver(tol)
    u = solver.solve(a, b)
    primal = [r - m for r, m in zip(b, matvec(a, u), strict=True)]
    primal_norm = _norm_vector(primal)
    primal_scaled = _scaled(
        primal_norm, _norm_matrix(a) * _norm_vector(u) + _norm_vector(b)
    )
    certified = True
    # Rhs of the tangent system: sum_j d_j (db_j - dA_j u).
    pieces = tuple(
        tuple(db - dau for db, dau in zip(d_b[j], matvec(d_a[j], u), strict=True))
        for j in range(len(point))
    )
    tangent_rhs = _combine(len(point), step, pieces)
    tangent = solver.solve(a, tangent_rhs)
    # Independent check from the original pieces: A du + dA u - db, where
    # dA u and db are weighted sums of the unsolved derivative inputs.
    da_u = _combine(
        len(point), step, tuple(matvec(d_a[j], u) for j in range(len(point)))
    )
    db_sum = _combine(len(point), step, d_b)
    check = [
        m + x - y for m, x, y in zip(matvec(a, tangent), da_u, db_sum, strict=True)
    ]
    tangent_scaled = _scaled(
        _norm_vector(check),
        _norm_matrix(a) * _norm_vector(tangent)
        + _norm_vector(da_u)
        + _norm_vector(db_sum),
    )
    if not tangent_scaled <= tol:
        raise ImplicitDerivativeError(
            f"tangent residual {tangent_scaled:.3e} exceeds the tolerance {tol:.3e}"
        )
    certificate = ImplicitCertificate(
        method="linear",
        primal_residual_norm=primal_norm,
        primal_residual=primal_scaled,
        adjoint_residual=None,
        tangent_residual=tangent_scaled,
        solve_residual=solver.worst,
        tolerance=tol,
        solves=solver.count,
        certified=certified,
    )
    return ImplicitTangent(u=u, tangent=tangent, certificate=certificate)


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-IMPL-LIN-002")
def _goal_gradients(
    goal: Callable[..., float],
    goal_gradient: Callable[[Vector, Vector], tuple[Sequence[float], Sequence[float]]]
    | None,
    u: Vector,
    theta: Vector,
) -> tuple[float, Vector, Vector]:
    """Return ``q``, ``q_u`` and ``q_theta`` at ``(u, theta)``.

    Args:
        goal: Scalar function ``q(u, theta)``.
        goal_gradient: Optional ``(u, theta) -> (q_u, q_theta)``; when
            ``None`` the gradient comes from forward-mode automatic
            differentiation of ``goal`` over the concatenated ``(u, theta)``.
        u: Solution.
        theta: Parameters.

    Returns:
        The value and the two partial gradients.

    Raises:
        ImplicitDerivativeError: On a shape mismatch.

    References:
        [EQ-AD-DUAL-001], [EQ-IMPL-LIN-002].

    """
    n = len(u)
    try:
        value = require_finite_real(goal(u, theta), name="goal value")
    except (TypeError, ValueError) as error:
        raise ImplicitDerivativeError(f"goal value is not usable: {error}") from error
    if goal_gradient is not None:
        raw = goal_gradient(u, theta)
        if (
            isinstance(raw, str | bytes)
            or not isinstance(raw, Sequence)
            or len(raw) != 2
        ):
            raise ImplicitDerivativeError(
                "goal_gradient must return the pair (q_u, q_theta)"
            )
        return (
            value,
            _vector("goal q_u", raw[0], n),
            _vector("goal q_theta", raw[1], len(theta)),
        )

    def joined(x: Any) -> Any:
        """Evaluate the goal on the concatenated unknown and parameters.

        Args:
            x: ``(u, theta)`` as one sequence, numbers or duals.

        Returns:
            The goal value.

        References:
            [EQ-AD-DUAL-001].

        """
        return goal(tuple(x[:n]), tuple(x[n:]))

    both = _vector("goal gradient", _ad_gradient(joined, u + theta), n + len(theta))
    return value, both[:n], both[n:]


@_equation("EQ-IMPL-CERT-001")
@_equation("EQ-IMPL-LIN-002")
def _adjoint_residual(
    matrix: Matrix, adjoint: Vector, q_u: Vector, tol: float
) -> float:
    """Return the scaled residual of ``M' lambda = q_u`` from the columns of ``M``.

    The residual is ``sum_i lambda_i M[i][j] - q_u[j]`` for each column ``j``
    of the untransposed matrix, so it checks the defining identity
    ``<lambda, M e_j> = <q_u, e_j>`` and fails for a vector obtained with the
    wrong transpose.

    Args:
        matrix: The untransposed matrix ``M`` (``A`` or ``F_u``).
        adjoint: Candidate ``lambda``.
        q_u: Goal gradient with respect to ``u``.
        tol: Accepted scaled residual.

    Returns:
        The scaled residual.

    Raises:
        ImplicitDerivativeError: If it exceeds ``tol``.

    References:
        [EQ-IMPL-CERT-001], [EQ-IMPL-LIN-002].

    """
    size = len(matrix)
    check = [
        math.fsum(adjoint[i] * matrix[i][j] for i in range(size)) - q_u[j]
        for j in range(size)
    ]
    scale = _norm_matrix(matrix) * _norm_vector(adjoint) + _norm_vector(q_u)
    scaled = _scaled(_norm_vector(check), scale)
    if not scaled <= tol:
        raise ImplicitDerivativeError(
            f"adjoint residual {scaled:.3e} exceeds the tolerance {tol:.3e}; "
            "the transpose solve does not satisfy <lambda, M e_j> = q_u[j]"
        )
    return scaled


@_equation("EQ-IMPL-CERT-001")
@_equation("EQ-IMPL-LIN-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 15.1",
    review="locator_checked",
    relation="background",
    note=(
        "The publisher confirms the implicit differentiation chapter, but tool access "
        "did not expose the linear-system adjoint formula in the cited edition. "
        "Locator read in the archived copy saved by hand."
    ),
)
@_scientific_method(
    "uncertis.linear_implicit_adjoint",
    operation="numerics.implicit.linear_implicit_derivative",
)
def linear_implicit_adjoint(
    matrix: Any,
    rhs: Any,
    theta: Sequence[float],
    goal: Callable[..., float],
    *,
    goal_gradient: Callable[[Vector, Vector], tuple[Sequence[float], Sequence[float]]]
    | None = None,
    matrix_derivatives: Any = None,
    rhs_derivatives: Any = None,
    tolerance: float = IMPLICIT_TOLERANCE,
) -> ImplicitAdjoint:
    """Return the gradient of ``q(u, theta)`` through ``A(theta) u = b(theta)``.

    One transpose solve ``A' lambda = q_u`` gives every component
    ``q_theta_j + lambda' (b_theta_j - A_theta_j u)``.

    Args:
        matrix: Square ``A`` or a callable ``theta -> A``.
        rhs: Vector ``b`` or a callable ``theta -> b``.
        theta: Parameter point of length ``p``.
        goal: Scalar ``q(u, theta)``; it receives two tuples.
        goal_gradient: Optional ``(u, theta) -> (q_u, q_theta)``. If
            omitted, forward-mode automatic differentiation of ``goal`` is
            used, so ``goal`` must be written with operators and
            :class:`~uncertis.numerics.admath`.
        matrix_derivatives: ``p`` matrices ``dA/dtheta_j``, a callable, or
            ``None`` for no dependence (refused when ``matrix`` is a
            callable).
        rhs_derivatives: ``p`` vectors ``db/dtheta_j``, a callable, or
            ``None`` for no dependence (refused when ``rhs`` is a callable).
        tolerance: Accepted scaled residual of the solves and the adjoint
            equation.

    Returns:
        Solution, goal value, adjoint, gradient and a certificate with two
        solves.

    Raises:
        SingularSystemError: If ``A`` is singular or numerically singular.
        ImplicitDerivativeError: On a shape mismatch, a non-finite input or
            an adjoint residual above the tolerance.

    Equation:
        [EQ-IMPL-LIN-002], [EQ-IMPL-CERT-001].

    References:
        [EQ-IMPL-LIN-002], [REF-GRIEWANK-WALTHER-2008, Section 15.1].

    """
    tol = _check_tolerance(tolerance)
    point = _vector("theta", theta)
    a, b, d_a, d_b = _linear_data(
        matrix, rhs, point, matrix_derivatives, rhs_derivatives
    )
    solver = _Solver(tol)
    u = solver.solve(a, b)
    primal = [r - m for r, m in zip(b, matvec(a, u), strict=True)]
    primal_norm = _norm_vector(primal)
    primal_scaled = _scaled(
        primal_norm, _norm_matrix(a) * _norm_vector(u) + _norm_vector(b)
    )
    value, q_u, q_theta = _goal_gradients(goal, goal_gradient, u, point)
    transposed = transpose(a)
    adjoint = solver.solve(transposed, q_u)
    adjoint_scaled = _adjoint_residual(a, adjoint, q_u, tol)
    grad = []
    for j in range(len(point)):
        correction = [
            db - dau for db, dau in zip(d_b[j], matvec(d_a[j], u), strict=True)
        ]
        grad.append(
            q_theta[j]
            + math.fsum(lam * c for lam, c in zip(adjoint, correction, strict=True))
        )
    certificate = ImplicitCertificate(
        method="linear",
        primal_residual_norm=primal_norm,
        primal_residual=primal_scaled,
        adjoint_residual=adjoint_scaled,
        tangent_residual=None,
        solve_residual=solver.worst,
        tolerance=tol,
        solves=solver.count,
        certified=True,
    )
    return ImplicitAdjoint(
        u=u, goal=value, adjoint=adjoint, gradient=tuple(grad), certificate=certificate
    )


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-IMPL-RES-001")
def _residual_state(
    residual: Callable[..., Sequence[float]],
    theta: Vector,
    u: Sequence[float] | None,
    solver: Callable[[Vector], Sequence[float]] | None,
    jacobian_u: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None,
    jacobian_theta: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None,
) -> tuple[Vector, Vector, Matrix, Matrix]:
    """Return ``u``, ``F(u, theta)``, ``F_u`` and ``F_theta``.

    Args:
        residual: ``F(u, theta)`` returning ``n`` numbers.
        theta: Parameter vector of length ``p``.
        u: Converged solution, or ``None`` to call ``solver``.
        solver: ``theta -> u``, used only when ``u`` is ``None``.
        jacobian_u: Optional ``(u, theta) -> F_u`` (``n x n``).
        jacobian_theta: Optional ``(u, theta) -> F_theta`` (``n x p``).

    Returns:
        ``(u, F, F_u, F_theta)`` as validated tuples. Missing Jacobians
        come from one forward-mode pass of ``residual`` over ``(u, theta)``.

    Raises:
        ImplicitDerivativeError: If neither or both of ``u`` and ``solver``
            are given, or on a shape mismatch.

    References:
        [EQ-IMPL-RES-001], [EQ-AD-DUAL-001].

    """
    if (u is None) == (solver is None):
        raise ImplicitDerivativeError("give exactly one of u and solver")
    if u is None:
        assert solver is not None
        solution = _vector("solver result", solver(theta))
    else:
        solution = _vector("u", u)
    n = len(solution)
    p = len(theta)
    value = _vector("residual", residual(solution, theta), n)
    if jacobian_u is not None:
        f_u = _matrix("jacobian_u", jacobian_u(solution, theta), n, n)
    if jacobian_theta is not None:
        f_theta = _matrix("jacobian_theta", jacobian_theta(solution, theta), n, p)
    if jacobian_u is None or jacobian_theta is None:

        def joined(x: Any) -> Any:
            """Evaluate the residual on the concatenated unknown and parameters.

            Args:
                x: ``(u, theta)`` as one sequence, numbers or duals.

            Returns:
                The residual entries.

            References:
                [EQ-AD-DUAL-001].

            """
            return residual(tuple(x[:n]), tuple(x[n:]))

        full = _matrix(
            "automatic Jacobian", _ad_jacobian(joined, solution + theta), n, n + p
        )
        if jacobian_u is None:
            f_u = tuple(row[:n] for row in full)
        if jacobian_theta is None:
            f_theta = tuple(row[n:] for row in full)
    return solution, value, f_u, f_theta


@_equation("EQ-IMPL-CERT-001")
def _residual_gate(
    value: Vector,
    f_u: Matrix,
    u: Vector,
    linear: _Solver,
    tol: float,
    u_floor: float,
    allow_uncertified: bool,
) -> tuple[float, float, bool]:
    """Measure the Newton correction of the primal point and decide.

    The correction ``delta = F_u^-1 F(u, theta)`` does not change when ``F``
    is multiplied by a constant. Each component is compared with its own
    reference, ``|delta_i| <= tol * max(|u_i|, u_floor)``, so a component
    far from its root is not hidden by a large one. The exception is a
    point where every ``|F_k|`` is at most eight ulps of ``(|F_u| |u|)_k``,
    the size of the terms of that row: ``F`` cannot be evaluated more
    accurately there, the correction is rounding, and it is compared with
    ``tol * max(|u|_inf, u_floor)``, so a root with a zero component is
    accepted.

    Args:
        value: ``F(u, theta)``.
        f_u: ``F_u``.
        u: Solution.
        linear: Solver that counts the extra solve.
        tol: Accepted relative correction.
        u_floor: Smallest magnitude of a component of ``u`` used as the
            reference.
        allow_uncertified: Return an uncertified flag instead of raising.

    Returns:
        ``(norm of F, relative correction, certified)``.

    Raises:
        PrimalNotConvergedError: If not within tolerance and not allowed.

    References:
        [EQ-IMPL-CERT-001].

    """
    delta = linear.solve(f_u, value)
    magnitudes = tuple(abs(a) for a in u)
    at_rounding_level = all(
        abs(f)
        <= _ROUNDING_ULPS
        * _EPS
        * math.fsum(abs(c) * a for c, a in zip(row, magnitudes, strict=True))
        for f, row in zip(value, f_u, strict=True)
    )
    if at_rounding_level:
        relative = _norm_vector(delta) / max(_norm_vector(u), u_floor)
    else:
        relative = max(
            (abs(d) / max(a, u_floor) for d, a in zip(delta, magnitudes, strict=True)),
            default=0.0,
        )
    return (
        _norm_vector(value),
        relative,
        _primal_gate(relative, tol, allow_uncertified, "F(u, theta) = 0"),
    )


@_equation("EQ-IMPL-CERT-001")
@_equation("EQ-IMPL-RES-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 15.1",
    review="locator_checked",
    relation="background",
    note=(
        "The chapter preview did not expose the derivative of the converged residual "
        "root or its invertibility assumptions. Locator read in the archived copy "
        "saved by hand."
    ),
)
@_scientific_method(
    "uncertis.residual_implicit_tangent",
    operation="numerics.implicit.implicit_derivative",
)
def residual_implicit_tangent(
    residual: Callable[..., Sequence[float]],
    theta: Sequence[float],
    direction: Sequence[float],
    *,
    u: Sequence[float] | None = None,
    solver: Callable[[Vector], Sequence[float]] | None = None,
    jacobian_u: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = None,
    jacobian_theta: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = None,
    tolerance: float = IMPLICIT_RESIDUAL_TOLERANCE,
    allow_uncertified: bool = False,
    u_floor: float = IMPLICIT_U_FLOOR,
) -> ImplicitTangent:
    """Return ``du = -F_u^-1 F_theta d`` at a converged root of ``F(u, theta)``.

    Args:
        residual: ``F(u, theta)`` returning ``n`` numbers; it receives two
            tuples (numbers or duals).
        theta: Parameter point of length ``p``.
        direction: Parameter direction of length ``p``.
        u: Converged solution; give exactly one of ``u`` and ``solver``.
        solver: ``theta -> u``, called once when ``u`` is not given.
        jacobian_u: Optional ``(u, theta) -> F_u`` (``n x n``). Missing
            Jacobians come from forward-mode automatic differentiation of
            ``residual``, which then must use operators and
            :class:`~uncertis.numerics.admath`.
        jacobian_theta: Optional ``(u, theta) -> F_theta`` (``n x p``).
        tolerance: Accepted relative Newton correction of the primal point
            and scaled backward error (see the module notes).
        allow_uncertified: If true, a primal point that fails the test
            returns the result with ``certificate.certified == False``
            instead of raising.
        u_floor: Smallest magnitude of a component of ``u`` used as the
            reference of the componentwise Newton-correction test
            ``|(F_u^-1 F)_i| <= tolerance * max(|u_i|, u_floor)``.

    Returns:
        Solution, tangent and certificate with two linear solves (the
        tangent and the Newton correction of the primal test).

    Raises:
        SingularSystemError: If ``F_u`` is singular or numerically singular.
        PrimalNotConvergedError: If the Newton correction of the primal
            point is above the tolerance and ``allow_uncertified`` is false.
        ImplicitDerivativeError: On a shape mismatch or non-finite input.

    Equation:
        [EQ-IMPL-RES-001], [EQ-IMPL-CERT-001].

    References:
        [EQ-IMPL-RES-001], [REF-GRIEWANK-WALTHER-2008, Section 15.1].

    """
    tol = _check_tolerance(tolerance)
    floor = _check_floor(u_floor)
    point = _vector("theta", theta)
    step = _vector("direction", direction, len(point))
    state = _residual_state(residual, point, u, solver, jacobian_u, jacobian_theta)
    root, value, f_u, f_theta = state
    linear = _Solver(tol)
    rhs = tuple(
        -math.fsum(row[k] * step[k] for k in range(len(step))) for row in f_theta
    )
    tangent = linear.solve(f_u, rhs)
    norm, scaled, certified = _residual_gate(
        value, f_u, root, linear, tol, floor, allow_uncertified
    )
    # Independent check of F_u du + F_theta d = 0 from the unsolved pieces.
    check = [
        m + x for m, x in zip(matvec(f_u, tangent), matvec(f_theta, step), strict=True)
    ]
    tangent_scaled = _scaled(
        _norm_vector(check),
        _norm_matrix(f_u) * _norm_vector(tangent)
        + _norm_matrix(f_theta) * _norm_vector(step),
    )
    if not tangent_scaled <= tol:
        raise ImplicitDerivativeError(
            f"tangent residual {tangent_scaled:.3e} exceeds the tolerance {tol:.3e}"
        )
    certificate = ImplicitCertificate(
        method="residual",
        primal_residual_norm=norm,
        primal_residual=scaled,
        adjoint_residual=None,
        tangent_residual=tangent_scaled,
        solve_residual=linear.worst,
        tolerance=tol,
        solves=linear.count,
        certified=certified,
    )
    return ImplicitTangent(u=root, tangent=tangent, certificate=certificate)


@_equation("EQ-IMPL-CERT-001")
@_equation("EQ-IMPL-RES-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 15.1",
    review="locator_checked",
    relation="background",
    note=(
        "The chapter preview did not expose the residual-adjoint formula to verify "
        "its sign convention and direct objective term. Locator read in the archived "
        "copy saved by hand."
    ),
)
@_scientific_method(
    "uncertis.residual_implicit_adjoint",
    operation="numerics.implicit.residual_adjoint_gradient",
)
def residual_implicit_adjoint(
    residual: Callable[..., Sequence[float]],
    theta: Sequence[float],
    goal: Callable[..., float],
    *,
    u: Sequence[float] | None = None,
    solver: Callable[[Vector], Sequence[float]] | None = None,
    goal_gradient: Callable[[Vector, Vector], tuple[Sequence[float], Sequence[float]]]
    | None = None,
    jacobian_u: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = None,
    jacobian_theta: Callable[[Vector, Vector], Sequence[Sequence[float]]] | None = None,
    tolerance: float = IMPLICIT_RESIDUAL_TOLERANCE,
    allow_uncertified: bool = False,
    u_floor: float = IMPLICIT_U_FLOOR,
) -> ImplicitAdjoint:
    """Return the gradient ``q_theta - F_theta' lambda`` with ``F_u' lambda = q_u``.

    Args:
        residual: ``F(u, theta)`` returning ``n`` numbers.
        theta: Parameter point of length ``p``.
        goal: Scalar ``q(u, theta)``; it receives two tuples.
        u: Converged solution; give exactly one of ``u`` and ``solver``.
        solver: ``theta -> u``, called once when ``u`` is not given.
        goal_gradient: Optional ``(u, theta) -> (q_u, q_theta)``; otherwise
            forward-mode automatic differentiation of ``goal``.
        jacobian_u: Optional ``(u, theta) -> F_u`` (``n x n``).
        jacobian_theta: Optional ``(u, theta) -> F_theta`` (``n x p``).
        tolerance: Accepted relative Newton correction of the primal point
            and scaled backward error.
        allow_uncertified: If true, a primal point that fails the test
            returns the result with ``certificate.certified == False``
            instead of raising.
        u_floor: Smallest magnitude of a component of ``u`` used as the
            reference of the componentwise Newton-correction test
            ``|(F_u^-1 F)_i| <= tolerance * max(|u_i|, u_floor)``.

    Returns:
        Solution, goal value, adjoint, gradient and certificate with two
        linear solves (the transpose solve and the Newton correction).

    Raises:
        SingularSystemError: If ``F_u`` is singular or numerically singular.
        PrimalNotConvergedError: If the Newton correction of the primal
            point is above the tolerance and ``allow_uncertified`` is false.
        ImplicitDerivativeError: On a shape mismatch, a non-finite input or
            an adjoint residual above the tolerance.

    Equation:
        [EQ-IMPL-RES-002], [EQ-IMPL-CERT-001].

    References:
        [EQ-IMPL-RES-002], [REF-GRIEWANK-WALTHER-2008, Section 15.1].

    """
    tol = _check_tolerance(tolerance)
    floor = _check_floor(u_floor)
    point = _vector("theta", theta)
    state = _residual_state(residual, point, u, solver, jacobian_u, jacobian_theta)
    root, value, f_u, f_theta = state
    goal_value, q_u, q_theta = _goal_gradients(goal, goal_gradient, root, point)
    linear = _Solver(tol)
    transposed = transpose(f_u)
    adjoint = linear.solve(transposed, q_u)
    norm, scaled, certified = _residual_gate(
        value, f_u, root, linear, tol, floor, allow_uncertified
    )
    adjoint_scaled = _adjoint_residual(f_u, adjoint, q_u, tol)
    grad = tuple(
        q_theta[j] - math.fsum(f_theta[i][j] * adjoint[i] for i in range(len(root)))
        for j in range(len(point))
    )
    certificate = ImplicitCertificate(
        method="residual",
        primal_residual_norm=norm,
        primal_residual=scaled,
        adjoint_residual=adjoint_scaled,
        tangent_residual=None,
        solve_residual=linear.worst,
        tolerance=tol,
        solves=linear.count,
        certified=certified,
    )
    return ImplicitAdjoint(
        u=root,
        goal=goal_value,
        adjoint=adjoint,
        gradient=grad,
        certificate=certificate,
    )
