"""MINRES for symmetric, possibly indefinite, linear systems.

:func:`minres` minimizes the residual ``||b - A x||`` over the Krylov space of
a symmetric ``A`` by the Lanczos tridiagonalization and a QR factorization of
the tridiagonal matrix by plane rotations [EQ-LINALG-KRY-012]. It needs only
``matvec`` and works when ``A`` is indefinite, where conjugate gradients may
break down. The recursive residual ESTIMATE decreases monotonically; the
true residual need not (see the pitfall below).

Provenance: the recurrences were derived here from the Lanczos relation and
the Givens algebra (the derivation is in ADR-0367), not copied from a listing,
and no published code is reproduced. The name follows the property computed,
the minimum-residual iterate over the Krylov space. The published method of
that name (Paige and Saunders) was NOT read, so no equivalence of its
numerical behaviour is claimed. The Lanczos recurrence is cited for the
tridiagonalization.

Common pitfalls:
    - The iterate is formed by a short recurrence of directions. On a badly
      conditioned indefinite operator it can drift far from the recursive
      residual (for example eigenvalues ``2, -1.5, 1, -0.5, 1e-13, -1e-13``:
      recursive residual 1.5e-3 ``||b||``, true residual 2.4e4 ``||b||``).
      When the recursive test fires, the true residual is therefore computed
      (one counted product) and compared with ``10 tol ||b||``; if it fails,
      the stop reason is ``"true_residual_check"`` and ``converged`` is
      false. The iterate is not repaired.
    - A singular operator with an inconsistent right-hand side has no
      reliable stopping signal: the breakdown test catches only a rotation
      radius that is almost exactly zero (an exactly diagonal singular
      operator); a rotated one (zero only to rounding) generally runs to the
      iteration cap with a growing iterate, and ``converged`` is false.

A symmetry probe refuses an operator that is visibly nonsymmetric: two
deterministic pseudo-random vectors ``u`` and ``w`` give ``u'Aw`` and
``w'Au``, which agree to rounding for a symmetric ``A`` and generally differ
otherwise. The probe costs two counted products. It cannot certify symmetry:
an operator that is symmetric on the probes' span only passes.

Experimental: the module is a new one and is meant to be registered as
experimental in ``probstat.foundations.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-KRY-012], [REF-LANCZOS-1950].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from probstat.foundations.random_streams import RandomStream, resolve_stream

from .krylov import (
    IterationCallback,
    KrylovResult,
    _axpy,
    _dot,
    _finish,
    _norm,
    _require_positive_int,
    _require_tolerance,
    _setup,
)
from .operators import LinearOperator, require_operator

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
