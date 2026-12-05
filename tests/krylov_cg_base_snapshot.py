"""Frozen excerpt of ``uncertis.numerics.linalg.krylov`` at base commit fc630761.

The functions below are copied unchanged from the module as it was before the
preconditioner keyword of ``conjugate_gradient`` was added, so that a test can
compare the current default call with the earlier one bit for bit. Only the
imports were made absolute. The excerpt is a test fixture; it is never
imported by the library.

References:
    [EQ-LINALG-KRY-004], [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    OperatorCounts,
    _vector,
    require_operator,
)

IterationCallback = Callable[[int, Vector, float], bool]


def _norm(vector: Sequence[float]) -> float:
    """Return the Euclidean norm.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No named equation is needed.

    """
    return math.hypot(*vector) if vector else 0.0


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the compensated inner product.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(left) != len(right):
        # Raise the exact error of the strict zip this check replaces.
        list(zip(left, right, strict=True))
    return math.fsum(map(mul, left, right))


def _axpy(alpha: float, x: Sequence[float], y: Sequence[float]) -> list[float]:
    """Return ``alpha x + y``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(x) != len(y):
        # Raise the exact error of the strict zip this check replaces.
        list(zip(x, y, strict=True))
    return [alpha * a + b for a, b in zip(x, y, strict=False)]


def _scale(alpha: float, x: Sequence[float]) -> list[float]:
    """Return ``alpha x``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return [alpha * a for a in x]


def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """Return a stable plane rotation ``(c, s, r)`` with ``[c s; -s c][a; b] = [r; 0]``.

    References:
        [REF-PAIGE-SAUNDERS-1982, Section 4], [EQ-LINALG-KRY-007].

    """
    if b == 0.0:
        return (1.0 if a >= 0.0 else -1.0), 0.0, abs(a)
    if a == 0.0:
        return 0.0, (1.0 if b >= 0.0 else -1.0), abs(b)
    r = math.hypot(a, b)
    return a / r, b / r, r


def _require_positive_int(value: object, name: str) -> int:
    """Validate a positive integer.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _require_tolerance(value: object, name: str, *, allow_zero: bool = True) -> float:
    """Validate a finite non-negative tolerance.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or (result == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


@dataclass(frozen=True, slots=True)
class KrylovResult:
    """Result of a matrix-free least-squares or SPD solve.

    Attributes:
        solution: Final iterate ``x_k``.
        iterations: Number of completed iterations ``k``.
        stop_reason: ``"zero_rhs"``, ``"exact"`` (``b = A x_0`` or ``A'r_0 = 0``
            at the start), ``"residual_tolerance"``, ``"normal_tolerance"``,
            ``"condition_limit"``, ``"callback"``, ``"breakdown"``,
            ``"stagnation"`` (conjugate gradients with ``verify_residual``
            only) or ``"max_iterations"``.
        converged: ``True`` for the first five reasons (tolerance met or exact
            solution); ``False`` for ``"breakdown"``, ``"stagnation"`` and
            ``"max_iterations"``; ``True`` for ``"callback"`` (the caller's
            rule decided).
        residual_norm: Data residual ``||b - A x_k||`` (recursive estimate,
            except where ``true_residual_norm`` is reported).
        augmented_residual_norm: ``sqrt(||b - A x||^2 + damp^2 ||x||^2)``.
        normal_residual_norm: ``||A'(b - A x) - damp^2 x||`` (recursive
            estimate for LSQR/LSMR).
        solution_norm: ``||x_k||``.
        true_residual_norm: ``||b - A x_k||`` recomputed once at the end
            (one extra forward application, counted).
        operator_norm_estimate: Frobenius-type estimate of ``||[A; damp I]||``
            from the bidiagonalization (``nan`` for CG/CGLS).
        condition_estimate: Estimate of the condition number (``nan`` when
            not available); a lower bound, not a certificate.
        residual_history: Recursive data residual norms, starting at
            ``k = 0``.
        normal_residual_history: Recursive normal residual norms, starting at
            ``k = 0``.
        counts: Forward and transpose applications, including the final
            residual check.
        damping: The damping ``damp`` (``0`` for CG/CGLS without damping).
        method: ``"cg"``, ``"cgls"``, ``"lsqr"`` or ``"lsmr"``.

    References:
        [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011],
        [REF-HESTENES-STIEFEL-1952].

    """

    solution: Vector
    iterations: int
    stop_reason: str
    converged: bool
    residual_norm: float
    augmented_residual_norm: float
    normal_residual_norm: float
    solution_norm: float
    true_residual_norm: float
    operator_norm_estimate: float
    condition_estimate: float
    residual_history: Vector
    normal_residual_history: Vector
    counts: OperatorCounts
    damping: float
    method: str


_CONVERGED_REASONS = frozenset(
    {
        "zero_rhs",
        "exact",
        "residual_tolerance",
        "normal_tolerance",
        "condition_limit",
        "callback",
    }
)


def _setup(
    operator: LinearOperator,
    data: Sequence[float],
    initial: Sequence[float] | None,
) -> tuple[CountingOperator, Vector, list[float]]:
    """Wrap the operator, validate ``b`` and the start ``x_0``.

    References:
        [EQ-LINALG-OP-001].

    """
    counted = CountingOperator(require_operator(operator))
    rows, columns = counted.shape
    if rows == 0 or columns == 0:
        raise ValueError("operator must have non-empty dimensions")
    b = _vector(data, rows, "data")
    x0 = (
        [0.0] * columns
        if initial is None
        else list(_vector(initial, columns, "initial"))
    )
    return counted, b, x0


def _finish(
    counted: CountingOperator,
    b: Vector,
    x: Sequence[float],
    *,
    iterations: int,
    reason: str,
    residual: float,
    normal: float,
    damping: float,
    norm_estimate: float,
    condition: float,
    residuals: list[float],
    normals: list[float],
    method: str,
) -> KrylovResult:
    """Assemble a :class:`KrylovResult` with one counted true-residual check.

    References:
        [REF-PAIGE-SAUNDERS-1982, Section 6].

    """
    solution = tuple(x)
    ax = counted.matvec(solution)
    true_residual = _norm([bi - ai for bi, ai in zip(b, ax, strict=True)])
    xnorm = _norm(solution)
    return KrylovResult(
        solution=solution,
        iterations=iterations,
        stop_reason=reason,
        converged=reason in _CONVERGED_REASONS,
        residual_norm=residual,
        augmented_residual_norm=math.hypot(residual, damping * xnorm),
        normal_residual_norm=normal,
        solution_norm=xnorm,
        true_residual_norm=true_residual,
        operator_norm_estimate=norm_estimate,
        condition_estimate=condition,
        residual_history=tuple(residuals),
        normal_residual_history=tuple(normals),
        counts=counted.counts,
        damping=damping,
        method=method,
    )


def conjugate_gradient(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    verify_residual: bool = False,
    raise_on_breakdown: bool = False,
) -> KrylovResult:
    """Solve ``M x = b`` for a symmetric positive-definite operator ``M`` by CG.

    ``r = b - M x``, ``p = r``; ``alpha = r'r / p'M p``, ``x += alpha p``,
    ``r -= alpha M p``, ``beta = r_new'r_new / r'r``, ``p = r + beta p``
    [EQ-LINALG-KRY-004]. Only ``matvec`` is used; symmetry is assumed and
    not checked. A non-positive curvature ``p'M p <= 0`` stops with reason
    ``"breakdown"`` (the operator is not positive definite on the Krylov
    space); with ``raise_on_breakdown`` it raises instead.

    The stopping test uses the recursive residual ``r_k``, which can fall far
    below the true residual ``b - M x_k`` in rounding arithmetic when ``M`` is
    ill-conditioned. With ``verify_residual`` the test is confirmed against
    ``b - M x_k`` (one extra counted product) before convergence is declared;
    if it fails, ``r`` is replaced by the true residual, the search direction
    restarts from it and the iteration continues. If two successive checks
    show no decrease of the true residual, the run stops with reason
    ``"stagnation"`` and returns the iterate of the check with the smallest
    true residual. Stagnation is a heuristic signal: usually the tolerance is
    below the attainable accuracy, but it is not proof of that (a plain run
    restarted with a longer budget can reach a tolerance at which this rule
    stopped).
    Defaults reproduce the earlier results bit for bit.

    Args:
        operator: Square SPD operator ``M``.
        data: ``b``.
        initial: Start ``x_0``.
        tolerance: Relative tolerance ``||r|| <= tol ||b||``.
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)``.
        verify_residual: Confirm convergence against the true residual and
            replace the recursive one when it has drifted (default off).
        raise_on_breakdown: Raise instead of returning ``"breakdown"``.

    Returns:
        :class:`KrylovResult`; ``normal_residual_norm`` equals the residual
        norm. With ``verify_residual`` the reported residual norm after a
        successful or failed check is the true one, and a history entry at a
        replacement is overwritten by the true residual norm.

    Raises:
        TypeError: If ``verify_residual`` or ``raise_on_breakdown`` is not a
            bool.
        ValueError: If the operator is not square, an argument is invalid, or
            ``raise_on_breakdown`` is set and a non-positive curvature is met.

    References:
        [EQ-LINALG-KRY-004], [REF-HESTENES-STIEFEL-1952].

    """
    if not isinstance(verify_residual, bool) or not isinstance(
        raise_on_breakdown, bool
    ):
        raise TypeError("verify_residual and raise_on_breakdown must be bool")
    counted, b, x = _setup(operator, data, initial)
    if counted.shape[0] != counted.shape[1]:
        raise ValueError("conjugate_gradient needs a square operator")
    tol = _require_tolerance(tolerance, "tolerance")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    nan = math.nan
    bnorm = _norm(b)
    r = [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
    rnorm = _norm(r)
    residuals = [rnorm]
    if rnorm == 0.0:
        reason = "zero_rhs" if bnorm == 0.0 else "exact"
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason=reason,
            residual=0.0,
            normal=0.0,
            damping=0.0,
            norm_estimate=nan,
            condition=nan,
            residuals=residuals,
            normals=residuals,
            method="cg",
        )
    p = list(r)
    gamma = rnorm * rnorm
    reason = "max_iterations"
    iterations = 0
    previous_true = math.inf
    best_x: list[float] = list(x)
    for k in range(1, limit + 1):
        q = counted.matvec(p)
        curvature = _dot(p, q)
        if curvature <= 0.0 or not math.isfinite(curvature):
            if raise_on_breakdown:
                raise ValueError(
                    "operator is not positive definite: curvature "
                    f"p'Mp = {curvature!r} at iteration {k}"
                )
            reason = "breakdown"
            break
        alpha = gamma / curvature
        x = _axpy(alpha, p, x)
        r = _axpy(-alpha, q, r)
        rnorm = _norm(r)
        residuals.append(rnorm)
        iterations = k
        if callback is not None and callback(k, tuple(x), rnorm):
            reason = "callback"
            break
        if rnorm <= tol * bnorm:
            if not verify_residual:
                reason = "residual_tolerance"
                break
            true_r = [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
            true_norm = _norm(true_r)
            rnorm = true_norm
            residuals[-1] = true_norm
            if true_norm <= tol * bnorm:
                reason = "residual_tolerance"
                break
            if true_norm >= previous_true:
                reason = "stagnation"
                x = best_x
                rnorm = previous_true
                residuals[-1] = previous_true
                break
            previous_true = true_norm
            best_x = list(x)
            r = true_r
            p = list(r)
            gamma = true_norm * true_norm
            continue
        gamma_new = rnorm * rnorm
        p = _axpy(gamma_new / gamma, p, r)
        gamma = gamma_new
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=rnorm,
        normal=rnorm,
        damping=0.0,
        norm_estimate=nan,
        condition=nan,
        residuals=residuals,
        normals=residuals,
        method="cg",
    )
