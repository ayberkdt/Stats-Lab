"""Trace estimation with a deflated subspace and Hutchinson on the rest.

:func:`deflated_hutchinson_trace` splits a budget of operator applications in
three parts. A randomized range finder spends ``k`` applications on a sketch
``Y = A S`` of a Gaussian test matrix ``S`` and orthonormalizes it to a basis
``Q`` of ``k`` columns; ``k`` more applications give the exact trace on that
subspace, ``tr(Q'AQ)``; the remaining applications are Rademacher probes of
the deflated operator ``(I - QQ') A (I - QQ')`` [EQ-LINALG-KRY-013]. The sum of
the exact part and the probe mean is unbiased for ``tr(A)`` and, when the
spectrum decays fast, has a much smaller variance than the plain Hutchinson
estimator [EQ-LINALG-KRY-003] at the same number of applications, because
the probes see only what the subspace missed.

Provenance: the decomposition, its unbiasedness and its variance are derived
here (EQ-LINALG-KRY-013 and ADR-0377). The deflation idea is that of Hutch++
[REF-MEYER-MUSCO-MUSCO-WOODRUFF-2021]; only the abstract page of that paper
was read, not its body, so its budget split, constants and guarantees are not
claimed here: the split used here (``k = budget // 3`` by default) is this
module's own choice. The function is named for what it computes, a Hutchinson
estimate of a deflated operator.

Everything is matrix-free: only products ``A v`` are used (never ``A'v``).
Probes are drawn from stream children, so a seed fixes the result.

Assumptions:
    ``A`` is square; it need not be symmetric or definite (the trace identity
    is algebraic); for a nonsymmetric ``A`` the conditional variance formula
    uses the symmetric part of the deflated operator, and the reported
    variance still estimates the variance of the estimator actually computed.
    The probes are independent of the sketch. ``stochastic_variance`` is
    unbiased for the TOTAL variance of the estimate (not only the variance
    given the subspace) because the estimate is unbiased for every subspace;
    its square root, ``standard_error``, is not an unbiased standard error
    (Jensen's inequality).

Common pitfalls:
    - Any ``c I + (low-rank or decaying part)`` is a bad case. Plain
      Hutchinson is exact on a diagonal matrix (every probe has
      ``z_i^2 = 1``) and its variance does not depend on the shift ``c``; the
      projected probe ``(I - QQ') g`` is not a sign vector, so the deflated
      estimator pays for ``c |Q'g|^2`` (``3 I`` gives ``3 (n - |Q'g|^2)``).
      In a test with eigenvalues linearly spaced in ``[1, 2]`` the deflated
      variance was 3.45 against 0.196 for the same matrix minus ``1.5 I``;
      the ``2k`` applications that go to the subspace instead of probes are
      a minor part of the loss. Subtract a known shift before estimating, and
      compare ``standard_error`` of both estimators at the same budget.
    - The reported standard error is an estimate with ``probes - 1`` degrees
      of freedom; with few probes it is itself noisy and is ``nan`` for one.
    - The budget counts forward applications of ``A``: ``2k`` for the
      subspace and one per probe. It does not count the dense
      orthonormalization (``O(n k^2)`` flops) or the probe projection.

Layer: ``linalg`` (2); uses :mod:`uncertis.numerics.linalg.krylov` helpers and the
random streams of :mod:`uncertis.core`.

Experimental: the module is a new one and is meant to be registered as
experimental in ``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-KRY-013], [EQ-LINALG-KRY-003], [EQ-LINALG-KRY-009],
    [REF-HUTCHINSON-1989], [REF-HALKO-MARTINSSON-TROPP-2011],
    [REF-MEYER-MUSCO-MUSCO-WOODRUFF-2021].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core.random_streams import RandomStream, check_seed, resolve_stream
from uncertis.numerics.linalg.krylov import _dot, _gaussian_vector, _orthonormal_columns
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    OperatorCounts,
    require_operator,
)

__all__ = ["DeflatedTraceEstimate", "deflated_hutchinson_trace"]


@dataclass(frozen=True, slots=True)
class DeflatedTraceEstimate:
    """Result of :func:`deflated_hutchinson_trace`.

    ``estimate = exact_part + stochastic_part``. The first term is the trace
    of ``A`` on the deflation subspace (exact up to rounding), the second the
    mean of the probes of the deflated operator.

    Attributes:
        estimate: Estimate of ``tr(A)``.
        exact_part: ``tr(Q'AQ)``, or the full trace when ``mode`` is
            ``"basis"``.
        stochastic_part: Mean of the probe values (``0.0`` with no probes).
        deflation_rank: Number ``k`` of columns of ``Q`` (``0`` in the
            ``"basis"`` mode).
        probes: Number of Rademacher probes of the deflated operator.
        budget: Requested number of forward applications of ``A``.
        mode: ``"deflated"`` (subspace plus probes) or ``"basis"`` (the ``n``
            unit vectors, exact, used when the budget covers the dimension).
        standard_error: ``sqrt(stochastic_variance)``; ``nan`` for one probe;
            ``0.0`` when there is nothing stochastic.
        stochastic_variance: Sample variance of the probe values over
            ``probes``: unbiased for the variance of ``stochastic_part`` given
            the subspace, and hence for the variance of ``estimate`` (not of
            ``stochastic_part`` alone, whose variance also contains that of
            ``exact_part``). Assumes independent probes; see the module
            assumptions.
        samples: The probe values ``z'Az`` with ``z = (I - QQ') g``.
        sketch_applications: Applications spent on the sketch ``A S``.
        subspace_applications: Applications spent on ``A Q``.
        probe_applications: Applications spent on the probes.
        counts: Counted operator applications; authoritative (in the
            ``"basis"`` mode the three fields above are zero and the
            counts hold the ``n`` unit-vector products).

    References:
        [EQ-LINALG-KRY-013].

    """

    estimate: float
    exact_part: float
    stochastic_part: float
    deflation_rank: int
    probes: int
    budget: int
    mode: str
    standard_error: float
    stochastic_variance: float
    samples: tuple[float, ...]
    sketch_applications: int
    subspace_applications: int
    probe_applications: int
    counts: OperatorCounts


@_equation("EQ-LINALG-KRY-013")
def _project_out(basis: list[list[float]], vector: list[float]) -> list[float]:
    """Return ``(I - QQ') vector`` for orthonormal columns ``basis``.

    Two Gram-Schmidt passes keep the result orthogonal to the basis to
    rounding even when ``vector`` is nearly in the span.

    References:
        [EQ-LINALG-KRY-013].

    """
    result = list(vector)
    for _ in range(2):
        for column in basis:
            coefficient = _dot(column, result)
            result = [r - coefficient * c for r, c in zip(result, column, strict=True)]
    return result


@_equation("EQ-LINALG-KRY-003")
@_equation("EQ-LINALG-KRY-013")
@_source("REF-HALKO-MARTINSSON-TROPP-2011", where=None, relation="background")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.deflated_hutchinson_trace", operation="numerics.trace.estimate_trace"
)
def deflated_hutchinson_trace(
    operator: LinearOperator,
    *,
    budget: int,
    deflation_rank: int | None = None,
    exact_when_covered: bool = True,
    seed: int | RandomStream | None = 0,
) -> DeflatedTraceEstimate:
    """Estimate ``tr(A)`` by a deflated subspace plus Hutchinson probes.

    With ``Q`` (``n x k``, orthonormal columns) the basis of ``A S`` for a
    Gaussian ``S``, ``tr(A) = tr(Q'AQ) + tr((I - QQ') A (I - QQ'))`` for any
    square ``A``; the second term is estimated by ``p`` Rademacher probes
    ``z'Az`` with ``z = (I - QQ') g`` [EQ-LINALG-KRY-013]. The default split
    puts ``k = budget // 3`` columns in the subspace, so that ``2k + p =
    budget`` with ``p = budget - 2k`` probes. Given the subspace, the probe
    mean has variance ``2 (||B||_F^2 - sum_i B_ii^2) / p`` for the symmetric
    part ``B`` of the deflated operator; the estimator is unbiased, and
    ``stochastic_variance`` is an unbiased estimate of its total variance
    (``standard_error`` is the square root, which is biased low). With ``k = n`` the
    deflated operator is zero and no probe is drawn.

    When ``deflation_rank`` is not given, ``exact_when_covered`` is true and
    ``budget >= n``, the diagonal is read exactly from the ``n`` unit vectors
    (``mode == "basis"``) instead.

    Probe ``i`` and sketch column ``j`` come from the stream children
    ``("deflated_trace", "probe", i)`` and ``("deflated_trace", "sketch", j)``.

    Args:
        operator: Square operator (only ``matvec`` is used).
        budget: Total forward applications of ``A`` allowed (at least 3 in
            the default split).
        deflation_rank: Columns ``k`` of the subspace, ``0 <= k <= n``;
            ``k = 0`` has the distribution of plain Hutchinson with
            Rademacher probes, but not its draws (the stream children differ
            from those of ``hutchinson_trace``). ``None`` chooses ``budget // 3``.
        exact_when_covered: Allow the exact unit-vector route when the
            budget covers the dimension and ``deflation_rank`` is ``None``.
        seed: Seed or stream.

    Returns:
        :class:`DeflatedTraceEstimate`.

    Raises:
        TypeError: If an integer argument is not an ``int``.
        ValueError: If the operator is not square, the budget is too small
            for the split (fewer than one probe unless the subspace is the
            whole space), or ``deflation_rank`` exceeds the dimension.

    References:
        [EQ-LINALG-KRY-013], [EQ-LINALG-KRY-003], [REF-HUTCHINSON-1989],
        [REF-HALKO-MARTINSSON-TROPP-2011].

    """
    check_seed(seed)
    counted = CountingOperator(require_operator(operator))
    n = counted.shape[0]
    if counted.shape[1] != n:
        raise ValueError("deflated_hutchinson_trace needs a square operator")
    total = _require_positive_int(budget, "budget")
    if deflation_rank is None:
        if exact_when_covered and total >= n:
            diagonal = []
            for index in range(n):
                unit = [0.0] * n
                unit[index] = 1.0
                diagonal.append(counted.matvec(unit)[index])
            return DeflatedTraceEstimate(
                estimate=math.fsum(diagonal),
                exact_part=math.fsum(diagonal),
                stochastic_part=0.0,
                deflation_rank=0,
                probes=0,
                budget=total,
                mode="basis",
                standard_error=0.0,
                stochastic_variance=0.0,
                samples=(),
                sketch_applications=0,
                subspace_applications=0,
                probe_applications=0,
                counts=counted.counts,
            )
        if total < 3:
            raise ValueError(
                "budget too small: the default split needs at least 3 "
                "applications (one sketch vector, its product and one probe)"
            )
        rank = min(total // 3, n)
    else:
        if isinstance(deflation_rank, bool) or not isinstance(deflation_rank, int):
            raise TypeError("deflation_rank must be an integer")
        if deflation_rank < 0:
            raise ValueError("deflation_rank must be non-negative")
        if deflation_rank > n:
            raise ValueError("deflation_rank must not exceed the dimension")
        rank = deflation_rank
    probes = total - 2 * rank
    if probes < 0 or (probes == 0 and rank < n):
        raise ValueError(
            "budget too small for the deflation rank: need 2 * rank + 1 "
            f"applications, got budget {total} with rank {rank}"
        )
    if rank == n:
        probes = 0
    stream = resolve_stream(seed)
    basis: list[list[float]] = []
    exact_part = 0.0
    if rank > 0:
        sketch = [
            list(
                counted.matvec(
                    _gaussian_vector(stream.child("deflated_trace", "sketch", j), n)
                )
            )
            for j in range(rank)
        ]
        basis = _orthonormal_columns(sketch)
        exact_part = math.fsum(_dot(column, counted.matvec(column)) for column in basis)
    samples: list[float] = []
    for index in range(probes):
        generator = stream.child("deflated_trace", "probe", index).generator()
        g = [1.0 if generator.random() < 0.5 else -1.0 for _ in range(n)]
        z = _project_out(basis, g) if basis else g
        samples.append(_dot(z, counted.matvec(z)))
    if samples:
        stochastic = math.fsum(samples) / len(samples)
    else:
        stochastic = 0.0
    if len(samples) > 1:
        spread = math.fsum((value - stochastic) ** 2 for value in samples)
        variance = spread / (len(samples) - 1) / len(samples)
        error = math.sqrt(variance)
    elif samples:
        variance = math.nan
        error = math.nan
    else:
        variance = 0.0
        error = 0.0
    return DeflatedTraceEstimate(
        estimate=exact_part + stochastic,
        exact_part=exact_part,
        stochastic_part=stochastic,
        deflation_rank=rank,
        probes=len(samples),
        budget=total,
        mode="deflated",
        standard_error=error,
        stochastic_variance=variance,
        samples=tuple(samples),
        sketch_applications=rank,
        subspace_applications=rank,
        probe_applications=len(samples),
        counts=counted.counts,
    )
