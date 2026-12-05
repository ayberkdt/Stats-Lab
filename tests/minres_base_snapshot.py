"""Frozen excerpt of ``uncertis.numerics.linalg.minres`` at base commit 63c6e0a5.

The functions below are copied unchanged from the module as it was before the
``preconditioner`` keyword was added, so that a test can compare the current
default call with the earlier one bit for bit. Only the imports were made
absolute. The excerpt is a test fixture; it is never imported by the library.

References:
    [EQ-LINALG-KRY-012], [REF-LANCZOS-1950].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core._dense import hypot_norm as _norm
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg.krylov import (
    IterationCallback,
    KrylovResult,
    _axpy,
    _dot,
    _finish,
    _require_tolerance,
    _setup,
)
from uncertis.numerics.linalg.operators import LinearOperator, require_operator

_TRUE_SLACK = 10.0
"""Allowed ratio of the true to the tolerated residual when the recursive test fires."""

_SINGULAR = 8.0 * 2.220446049250313e-16
"""Relative size of the last rotation radius that counts as singular."""

__all__ = ["check_operator_symmetry", "minres"]


def check_operator_symmetry(
    operator: LinearOperator,
    *,
    tolerance: float = 1e-8,
    seed: int | RandomStream | None = 0,
) -> None:
    """Refuse an operator whose probes show ``u'Aw != w'Au``.

    Two pseudo-random vectors ``u`` and ``w`` (entries uniform on
    ``[-1, 1]``, drawn from the stream child ``("minres_symmetry",)``) give
    ``u'Aw`` and ``w'Au``; for a symmetric ``A`` they agree to rounding. Two
    products are made. The probe cannot certify symmetry: an operator that is
    symmetric on the span of the two probes passes.

    Args:
        operator: Square operator (two ``matvec`` calls are made, so a
            counting wrapper records them).
        tolerance: Finite ``tol >= 0``; the probe fails when
            ``|u'Aw - w'Au| > tol (||u|| ||Aw|| + ||w|| ||Au||)``.
        seed: Seed or stream of the probe vectors.

    Raises:
        ValueError: If the operator is not square, the tolerance is invalid
            or the probe fails.

    Equation:
        [EQ-LINALG-KRY-012].

    References:
        [EQ-LINALG-KRY-012].

    """
    checked = require_operator(operator)
    rows, columns = checked.shape
    if rows != columns:
        raise ValueError("a symmetry check needs a square operator")
    bound = _require_tolerance(tolerance, "tolerance")
    generator = resolve_stream(seed).child("minres_symmetry").generator()
    u = [2.0 * generator.random() - 1.0 for _ in range(columns)]
    w = [2.0 * generator.random() - 1.0 for _ in range(columns)]
    au = checked.matvec(u)
    aw = checked.matvec(w)
    gap = abs(_dot(u, aw) - _dot(w, au))
    scale = _norm(u) * _norm(aw) + _norm(w) * _norm(au)
    if gap > bound * scale:
        raise ValueError(
            "operator is not symmetric: |u'Aw - w'Au| = "
            f"{gap!r} exceeds {bound!r} times {scale!r}"
        )


def minres(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    raise_on_breakdown: bool = False,
    symmetry_tolerance: float | None = 1e-8,
    seed: int | RandomStream | None = 0,
) -> KrylovResult:
    """Solve ``A x = b`` for a symmetric operator ``A`` by MINRES.

    The Lanczos process from ``v_1 = r_0 / ||r_0||`` gives
    ``A V_k = V_(k+1) T_(k+1,k)`` with a tridiagonal ``T``; ``x_k = x_0 +
    V_k y_k`` minimizes ``||b - A x_k||``, equivalent to the least-squares
    problem ``min ||beta_1 e_1 - T_(k+1,k) y||`` solved by one new plane
    rotation per iteration [EQ-LINALG-KRY-012]. The recursive residual is
    ``|s_k| |phibar_(k-1)|`` and, as an estimate, never increases; the true
    residual ``||b - A x_k||`` is computed once more when the recursive test
    fires and once at the end (counted products).

    Stop reasons: ``"zero_rhs"`` and ``"exact"`` (``r_0 = 0``),
    ``"residual_tolerance"`` (the recursive ``||r_k|| <= tol ||b||`` AND the
    true residual is at most ``10 tol ||b||``), ``"true_residual_check"`` (the
    recursive test fired but the true residual is above that bound; not
    converged), ``"callback"``, ``"breakdown"`` (the radius of the last
    rotation is at most ``8 eps`` times the largest scale met so far; the
    iterate before that step is returned; it raises with
    ``raise_on_breakdown``; this catches only an almost exactly vanishing
    radius, see the pitfalls) and ``"max_iterations"`` (not converged).
    ``normal_residual_norm`` is ``nan`` (it is not tracked) and
    ``condition_estimate`` is the ratio of the largest to the smallest
    diagonal entry of the rotated triangle. In exact arithmetic it is a
    lower bound for the condition number of the tridiagonal matrix
    ``T_(k+1,k)``, whose singular values lie in the spectrum range of ``A``,
    so also for ``cond(A)``; in floating point it is an estimate.

    Args:
        operator: Square symmetric operator ``A`` (symmetry is probed, see
            ``symmetry_tolerance``).
        data: ``b``.
        initial: Start ``x_0``.
        tolerance: Relative tolerance ``||r|| <= tol ||b||``.
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)``; ``True`` stops.
        raise_on_breakdown: Raise instead of returning ``"breakdown"``.
        symmetry_tolerance: ``None`` to skip the probe, or a finite
            ``tol >= 0`` for the probe of the module docstring (two counted
            products, skipped for ``n = 1``).
        seed: Seed or stream of the two probe vectors.

    Returns:
        :class:`KrylovResult` with ``method = "minres"``.

    Raises:
        ValueError: If the operator is not square, an argument is invalid,
            the symmetry probe fails, or ``raise_on_breakdown`` is set and a
            breakdown occurs.
        TypeError: If ``raise_on_breakdown`` is not a bool.

    Equation:
        [EQ-LINALG-KRY-012].

    References:
        [REF-LANCZOS-1950].

    """
    if not isinstance(raise_on_breakdown, bool):
        raise TypeError("raise_on_breakdown must be bool")
    counted, b, x_start = _setup(operator, data, initial)
    if counted.shape[0] != counted.shape[1]:
        raise ValueError("minres needs a square operator")
    tol = _require_tolerance(tolerance, "tolerance")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    if symmetry_tolerance is not None:
        sym_tol = _require_tolerance(symmetry_tolerance, "symmetry_tolerance")
        if n > 1:
            check_operator_symmetry(counted, tolerance=sym_tol, seed=seed)
    x: Sequence[float] = list(x_start)
    nan = math.nan
    bnorm = _norm(b)
    r = [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
    beta1 = _norm(r)
    residuals = [beta1]
    if beta1 == 0.0:
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason="zero_rhs" if bnorm == 0.0 else "exact",
            residual=0.0,
            normal=nan,
            damping=0.0,
            norm_estimate=nan,
            condition=nan,
            residuals=residuals,
            normals=[nan],
            method="minres",
        )
    v = [value / beta1 for value in r]
    v_old = [0.0] * n
    w_1 = [0.0] * n
    w_2 = [0.0] * n
    beta = 0.0  # coupling beta_k between v_(k-1) and v_k (zero for k = 1)
    phibar = beta1
    cos_1, sin_1 = 1.0, 0.0  # rotation of step k-1
    cos_2, sin_2 = 1.0, 0.0  # rotation of step k-2
    largest = 0.0
    smallest = math.inf
    reason = "max_iterations"
    iterations = 0
    rnorm = beta1
    for k in range(1, limit + 1):
        y: Sequence[float] = counted.matvec(v)
        alpha = _dot(v, y)
        y = _axpy(-alpha, v, y)
        if k > 1:
            y = _axpy(-beta, v_old, y)
        beta_next = _norm(y)
        # Apply the two previous rotations to column k of T, then form the
        # new rotation that removes beta_(k+1).
        fill = sin_2 * beta
        carry = cos_2 * beta
        delta = cos_1 * carry + sin_1 * alpha
        gbar = -sin_1 * carry + cos_1 * alpha
        gamma = math.hypot(gbar, beta_next)
        scale = max(largest, abs(alpha), beta, beta_next)
        if gamma <= _SINGULAR * scale or not math.isfinite(gamma):
            if raise_on_breakdown:
                raise ValueError(
                    "MINRES breakdown: the operator is singular on the Krylov "
                    f"space at iteration {k}"
                )
            reason = "breakdown"
            break
        cos_new = gbar / gamma
        sin_new = beta_next / gamma
        phi = cos_new * phibar
        phibar = -sin_new * phibar
        direction = [
            (vi - delta * a - fill * c) / gamma
            for vi, a, c in zip(v, w_1, w_2, strict=True)
        ]
        x = _axpy(phi, direction, x)
        w_2, w_1 = w_1, direction
        cos_2, sin_2 = cos_1, sin_1
        cos_1, sin_1 = cos_new, sin_new
        largest = max(largest, gamma)
        smallest = min(smallest, gamma)
        rnorm = abs(phibar)
        residuals.append(rnorm)
        iterations = k
        if callback is not None and callback(k, tuple(x), rnorm):
            reason = "callback"
            break
        if rnorm <= tol * bnorm:
            reason = "residual_tolerance"
            true_gap = _norm(
                [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
            )
            if true_gap > _TRUE_SLACK * tol * bnorm:
                reason = "true_residual_check"
            break
        # ``beta_next == 0`` (an invariant Krylov space) gives ``sin_new = 0``
        # and ``rnorm = 0``, so the test above has already stopped the loop.
        v_old = v
        v = [value / beta_next for value in y]
        beta = beta_next
    condition = largest / smallest if smallest < math.inf and smallest > 0.0 else nan
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=rnorm,
        normal=nan,
        damping=0.0,
        norm_estimate=nan,
        condition=condition,
        residuals=residuals,
        normals=[nan] * len(residuals),
        method="minres",
    )
