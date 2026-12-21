"""Stochastic Lanczos quadrature for the log-determinant of an SPD operator.

:func:`stochastic_lanczos_logdet` estimates ``log det(M) = tr(log M)`` from
Rademacher probes and the Lanczos recurrence of
:mod:`uncertis.numerics.linalg.krylov`: each probe gives the Gauss rule of
``z' log(M) z`` from a tridiagonal matrix, and the mean over probes is
unbiased up to the truncation of the rule. The probe sampling error
(``standard_error``) and the truncation (``truncation_indicator``, a
diagnostic and not a bound) are reported separately. The method is classical
and was not read; no published method is implemented under its name.

Experimental: the module is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-KRY-010], [REF-LANCZOS-1950], [REF-HUTCHINSON-1989].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg.krylov import _lanczos_recurrence, _require_tolerance
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    OperatorCounts,
    require_operator,
)

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class LogDetEstimate:
    """Stochastic Lanczos quadrature estimate of ``log det(M)``.

    Attributes:
        estimate: Mean over the probes of ``n sum_i w_i log(theta_i)``, where
            ``theta_i`` are the Ritz values of one probe and ``w_i`` the
            squared first components of the tridiagonal eigenvectors.
        standard_error: Sample standard deviation of the per-probe values
            divided by ``sqrt(s)`` (``nan`` for one probe). It measures the
            probe sampling only, not the quadrature truncation.
        probes: Number ``s`` of Rademacher probes.
        steps: Lanczos steps ``m`` requested per probe.
        samples: The per-probe values.
        truncation_indicator: ``|estimate(m) - estimate(m // 2)|`` on the same
            probes and the same Lanczos runs (``nan`` for ``m = 1``). It is a
            diagnostic of the quadrature truncation, NOT a bound: a flat
            sequence can precede a change.
        half_steps: The step count ``m // 2`` of the comparison.
        half_step_estimate: Estimate from ``m // 2`` steps on the same probes.
        min_ritz_value: Smallest Ritz value over all probes (positive).
        steps_used: Steps actually taken per probe; fewer than ``m`` after an
            invariant subspace (then that probe's quadrature is exact).
        counts: Operator applications (one forward product per step).

    References:
        [EQ-LINALG-KRY-010], [REF-LANCZOS-1950], [REF-HUTCHINSON-1989].

    """

    estimate: float
    standard_error: float
    probes: int
    steps: int
    samples: Vector
    truncation_indicator: float
    half_steps: int
    half_step_estimate: float
    min_ritz_value: float
    steps_used: tuple[int, ...]
    counts: OperatorCounts


@_equation("EQ-LINALG-KRY-010")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _tridiagonal_quadrature(
    diagonal: Sequence[float], off_diagonal: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Return the nodes and weights of the Gauss rule of a Jacobi matrix.

    Shifted QR iteration on the symmetric tridiagonal matrix ``T``, derived
    here from the Givens algebra and written without a template. One step
    with shift ``mu`` factors ``T - mu I = Q R`` by plane rotations, each
    ``G_k = [[c, s], [-s, c]]`` chosen to remove the subdiagonal entry
    ``(k + 1, k)``, and forms ``R Q + mu I = Q' T Q``, which is again
    tridiagonal. The first row of the product of the ``Q`` factors is
    updated with the same column rotations, so the eigenvalues end on the
    diagonal and the squared entries of that row are the squared first
    components of the unit eigenvectors, which sum to one. The shift is the
    eigenvalue of the trailing ``2 x 2`` block closer to its last entry
    (Wilkinson's choice, from the closed form of a ``2 x 2`` eigenvalue); a
    subdiagonal entry below ``2.2e-16`` times its two neighbouring diagonal
    entries is set to zero and the active block shrinks. The matrix is held
    densely and every rotation touches only the band, so a step costs
    ``O(k)`` and the whole iteration ``O(k^2)`` operations. The method is
    classical (shifted QR for a symmetric tridiagonal matrix) and was not
    read for this code.

    Args:
        diagonal: Diagonal ``alpha_1..alpha_k``.
        off_diagonal: Off-diagonal ``beta_1..beta_(k-1)``.

    Returns:
        ``(nodes, weights)`` in no particular order.

    Raises:
        ValueError: If an eigenvalue needs more than 60 steps.

    References:
        [EQ-LINALG-KRY-010]; the shifted QR iteration is classical and was
        not read ([REF-GOLUB-VANLOAN-2013] is the general reference for
        symmetric eigenproblems).

    """
    size = len(diagonal)
    a = [[0.0] * size for _ in range(size)]
    for i in range(size):
        a[i][i] = diagonal[i]
    for i in range(size - 1):
        a[i][i + 1] = a[i + 1][i] = off_diagonal[i]
    z = [1.0] + [0.0] * (size - 1)
    epsilon = 2.220446049250313e-16
    top = size - 1
    steps_left = 60 * max(size, 1)
    while top > 0:
        # Deflate: zero negligible subdiagonal entries at the bottom.
        if abs(a[top][top - 1]) <= epsilon * (
            abs(a[top][top]) + abs(a[top - 1][top - 1])
        ):
            a[top][top - 1] = a[top - 1][top] = 0.0
            top -= 1
            continue
        low = top - 1
        while low > 0 and abs(a[low][low - 1]) > epsilon * (
            abs(a[low][low]) + abs(a[low - 1][low - 1])
        ):
            low -= 1
        if low > 0:
            a[low][low - 1] = a[low - 1][low] = 0.0
        steps_left -= 1
        if steps_left < 0:
            raise ValueError("tridiagonal eigenvalue iteration did not converge")
        p, q, r = a[top - 1][top - 1], a[top][top], a[top][top - 1]
        half = 0.5 * (p - q)
        sign = -1.0 if half < 0.0 else 1.0
        mu = q - sign * r * r / (abs(half) + math.hypot(half, r))
        for i in range(low, top + 1):
            a[i][i] -= mu
        rotations: list[tuple[float, float]] = []
        for k in range(low, top):
            length = math.hypot(a[k][k], a[k + 1][k])
            c, s = (
                (1.0, 0.0)
                if length == 0.0
                else (a[k][k] / length, a[k + 1][k] / length)
            )
            rotations.append((c, s))
            for col in range(k, min(k + 3, top + 1)):
                upper, lower = a[k][col], a[k + 1][col]
                a[k][col] = c * upper + s * lower
                a[k + 1][col] = c * lower - s * upper
            a[k + 1][k] = 0.0
        for k, (c, s) in zip(range(low, top), rotations, strict=True):
            for row in range(max(low, k - 2), min(k + 2, top) + 1):
                left, right = a[row][k], a[row][k + 1]
                a[row][k] = c * left + s * right
                a[row][k + 1] = c * right - s * left
            left, right = z[k], z[k + 1]
            z[k] = c * left + s * right
            z[k + 1] = c * right - s * left
        for i in range(low, top + 1):
            a[i][i] += mu
        # Restore exact symmetry of the band from the upper triangle.
        for i in range(low, top):
            a[i + 1][i] = a[i][i + 1] = 0.5 * (a[i][i + 1] + a[i + 1][i])
    return [a[i][i] for i in range(size)], [value * value for value in z]


@_equation("EQ-LINALG-KRY-002")
@_equation("EQ-LINALG-KRY-003")
@_equation("EQ-LINALG-KRY-010")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_source("REF-LANCZOS-1950", where=None, relation="background")
@_scientific_method(
    "uncertis.stochastic_lanczos_logdet",
    operation="numerics.linalg.log_determinant_estimate",
)
def stochastic_lanczos_logdet(
    operator: LinearOperator,
    *,
    probes: int = 30,
    steps: int | None = None,
    seed: int | RandomStream | None = 0,
    reorthogonalize: bool = True,
    breakdown_tolerance: float = 1e-12,
) -> LogDetEstimate:
    """Estimate ``log det(M)`` of an SPD operator by Lanczos quadrature.

    ``log det(M) = tr(log M) = E[z' log(M) z]`` for Rademacher ``z``. For
    each probe, ``m`` Lanczos steps from ``z / sqrt(n)`` give a tridiagonal
    ``T_m`` and the Gauss rule ``z' log(M) z ~ n e_1' log(T_m) e_1 = n sum_i
    w_i log(theta_i)`` with the eigenpairs ``(theta_i, s_i)`` of ``T_m`` and
    ``w_i = (e_1's_i)^2`` [EQ-LINALG-KRY-010]. The estimator is unbiased up to
    the quadrature truncation; the standard error covers the probe sampling
    only. The truncation is reported separately as the change between ``m``
    and ``m // 2`` steps on the same Lanczos runs (``truncation_indicator``);
    it is a diagnostic, not a bound, and it is large when ``M`` is
    ill-conditioned and ``m`` is small. Probe ``k`` is drawn from the stream
    child ``("slq", k)``, so a run with ``s`` probes is the prefix of a run
    with more probes for the same seed.

    Non-SPD input is refused: a Ritz value that is not positive, or below
    ``n * 2.2e-16`` times the largest Ritz value (numerically singular), or a
    non-finite recurrence coefficient, raises. The check can only see the
    Krylov space of the probes, so it is a detection and not a certificate of
    positive definiteness. A Lanczos breakdown (invariant subspace) is not an
    error: the quadrature of that probe is then exact.

    Args:
        operator: Square symmetric positive-definite operator ``M`` (symmetry
            is assumed, not checked).
        probes: Positive number of probes ``s``.
        steps: Lanczos steps ``m`` per probe, at most ``n`` (default
            ``min(30, n)``).
        seed: Seed or stream fixing the probes.
        reorthogonalize: Full reorthogonalization against the stored basis
            (``O(m n)`` memory, ``O(m^2 n)`` time per probe).
        breakdown_tolerance: Relative threshold on ``beta`` for an invariant
            subspace.

    Returns:
        :class:`LogDetEstimate`.

    Raises:
        TypeError: If ``probes`` or ``steps`` is not an integer.
        ValueError: If the operator is not square, ``steps`` exceeds the
            dimension, or the operator is detected as not positive definite.

    References:
        [EQ-LINALG-KRY-010], [EQ-LINALG-KRY-002], [EQ-LINALG-KRY-003],
        [REF-LANCZOS-1950], [REF-HUTCHINSON-1989].

    """
    counted = CountingOperator(require_operator(operator))
    n = counted.shape[0]
    if counted.shape[1] != n:
        raise ValueError("stochastic_lanczos_logdet needs a square operator")
    count = _require_positive_int(probes, "probes")
    m = min(30, n) if steps is None else _require_positive_int(steps, "steps")
    if m > n:
        raise ValueError("steps must not exceed the dimension")
    tol = _require_tolerance(breakdown_tolerance, "breakdown_tolerance")
    half = m // 2
    stream = resolve_stream(seed)
    full: list[float] = []
    reduced: list[float] = []
    used: list[int] = []
    smallest = math.inf
    inverse_root = 1.0 / math.sqrt(n)
    for k in range(count):
        generator = stream.child("slq", k).generator()
        start = [
            inverse_root if generator.random() < 0.5 else -inverse_root
            for _ in range(n)
        ]
        _, alphas, betas, _ = _lanczos_recurrence(
            counted, start, m, reorthogonalize, tol
        )
        size = len(alphas)
        if not all(math.isfinite(value) for value in (*alphas, *betas)):
            raise ValueError(
                f"non-finite Lanczos coefficient in probe {k}: operator is not usable"
            )
        nodes, weights = _tridiagonal_quadrature(alphas, betas[: size - 1])
        low = min(nodes)
        floor = n * 2.220446049250313e-16 * max(nodes)
        if low <= 0.0 or low < floor:
            raise ValueError(
                "operator is not positive definite: smallest Ritz value "
                f"{low!r} in probe {k} after {size} steps"
            )
        smallest = min(smallest, low)
        full.append(
            n * math.fsum(w * math.log(t) for t, w in zip(nodes, weights, strict=True))
        )
        if half >= 1:
            if size <= half:
                reduced.append(full[-1])
            else:
                nodes_h, weights_h = _tridiagonal_quadrature(
                    alphas[:half], betas[: half - 1]
                )
                reduced.append(
                    n
                    * math.fsum(
                        w * math.log(t) for t, w in zip(nodes_h, weights_h, strict=True)
                    )
                )
        used.append(size)
    mean = math.fsum(full) / count
    if count > 1:
        variance = math.fsum((value - mean) ** 2 for value in full) / (count - 1)
        error = math.sqrt(variance / count)
    else:
        error = math.nan
    if half >= 1:
        half_mean = math.fsum(reduced) / count
        indicator = abs(mean - half_mean)
    else:
        half_mean = math.nan
        indicator = math.nan
    return LogDetEstimate(
        estimate=mean,
        standard_error=error,
        probes=count,
        steps=m,
        samples=tuple(full),
        truncation_indicator=indicator,
        half_steps=half,
        half_step_estimate=half_mean,
        min_ritz_value=smallest,
        steps_used=tuple(used),
        counts=counted.counts,
    )
