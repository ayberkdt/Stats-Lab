"""Fisher information of a linear Gaussian model with AR(1) readings in time.

Experimental.

For the linear model ``y = F theta + e`` with a stationary Gaussian AR(1)
error ``e`` of marginal variance ``sigma^2`` and correlation ``rho^|t_i -
t_j|`` between the readings at times ``t_i`` and ``t_j``, the information of
``theta`` is ``F' Sigma^-1 F``. The inverse of the AR(1) covariance is known
exactly and is tridiagonal, so the information needs no matrix inversion.
Every formula is derived here and checked in the tests against a dense
inverse of the covariance; no source was read for it. The Markov structure
of the AR(1) process and the Gaussian information identity are classical and
were not read.

Information (EQ-MEAS-DES-135). With ``r_i = rho^(t_{i+1} - t_i)`` and the
rows ``f_i`` of ``F``,

``F' Sigma^-1 F = [ f_1 f_1' + sum_i (f_{i+1} - r_i f_i)(f_{i+1} - r_i f_i)'
/ (1 - r_i^2) ] / sigma^2``,

the prewhitened form: the first reading is unconditioned and each later one
is read after removing the part predicted by its predecessor. The precision
matrix has the diagonal ``1 / (1 - r_1^2)`` at the first position,
``1 / (1 - r_{n-1}^2)`` at the last, ``1 / (1 - r_{i-1}^2) + r_i^2 / (1 -
r_i^2)`` between, and the off-diagonal ``-r_i / (1 - r_i^2)``, all divided by
``sigma^2``.

Independent limit (EQ-MEAS-DES-136). For ``rho = 0`` every ``r_i`` is zero and
the result is ``F' F / sigma^2``, the independent information, at rounding
level. :func:`best_ar1_ordering` tries every distinct ordering of a set of
design rows in time (unit spacing) and :func:`best_ar1_spacing` every subset
of ``n`` candidate times (the readings in time order); both maximise ``ln
det I`` (D) or minimise ``tr I^-1`` (A) by exhaustive search.

Main entry points:
    ``ar1_covariance``: dense covariance.
    ``ar1_precision``: tridiagonal inverse as a dense matrix.
    ``ar1_information``: ``F' Sigma^-1 F`` in prewhitened form.
    ``best_ar1_ordering``: exhaustive D or A ordering of the rows.
    ``best_ar1_spacing``: exhaustive D or A choice of reading times.

Assumptions:
    Unit-spaced readings allow ``rho`` in ``(-1, 1)``; readings at general
    times need ``0 <= rho < 1`` so that ``rho^dt`` is real. Known ``rho`` and
    ``sigma``; the information of the parameters of the noise itself is not
    computed here.

Common pitfalls:
    - Positive correlation lowers the information of a constant (level)
      column and can raise that of a trend column when the readings are
      spread in time; the best ordering or spacing is not the one that is
      best for independent readings.
    - ``rho`` is the correlation per unit time, so a different time unit
      changes it to a power.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-CHALONER-VERDINELLI-1995]. This general reference was not read for
    this module; every formula above is derived here and checked by an
    independent route in the tests.

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.validation import require_finite_real
from uncertis.measurement.design.information.heteroscedastic import _criterion_value
from uncertis.numerics.linalg import Matrix, as_vector

__all__ = [
    "Ar1Design",
    "ar1_covariance",
    "ar1_information",
    "ar1_precision",
    "best_ar1_ordering",
    "best_ar1_spacing",
]

_MAX_DESIGNS = 400_000


@dataclass(frozen=True, slots=True)
class Ar1Design:
    """The best ordering or spacing of an exhaustive search.

    Attributes:
        order: Indices of the rows used, in time order.
        times: Reading times (``0, 1, ...`` for an ordering).
        criterion: ``"D"`` or ``"A"``.
        value: ``ln det I`` for D or ``tr I^-1`` for A.
        information: Information of the chosen design.
        evaluated: Number of orderings or subsets enumerated.

    References:
        [EQ-MEAS-DES-136]. No mathematical equation is evaluated.

    """

    order: tuple[int, ...]
    times: tuple[float, ...]
    criterion: str
    value: float
    information: Matrix
    evaluated: int


@_equation("EQ-MEAS-DES-135")
def _times(n: int, rho: float, times: Sequence[float] | None) -> tuple[float, ...]:
    """Validate the reading times and the coefficient.

    Args:
        n: Number of readings.
        rho: AR(1) coefficient.
        times: Reading times, or ``None`` for ``0, 1, ..., n - 1``.

    Returns:
        The times as a tuple.

    Raises:
        ValueError: For ``|rho| >= 1``, a negative ``rho`` with explicit
            times, a wrong length or times that are not strictly increasing.

    References:
        [EQ-MEAS-DES-135].

    """
    r = require_finite_real(rho, name="rho")
    if abs(r) >= 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    if times is None:
        return tuple(float(i) for i in range(n))
    out = as_vector(times, name="times")
    if len(out) != n:
        raise ValueError("times must have one entry per reading")
    if r < 0.0:
        raise ValueError("explicit times need rho >= 0")
    if any(b <= a for a, b in zip(out, out[1:], strict=False)):
        raise ValueError("times must be strictly increasing")
    return out


@_equation("EQ-MEAS-DES-135")
def _steps(
    n: int, rho: float, times: Sequence[float] | None
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the times and the lag-one correlations ``r_i``.

    Args:
        n: Number of readings.
        rho: AR(1) coefficient.
        times: Reading times or ``None``.

    Returns:
        ``(times, (rho^(t_{i+1} - t_i)))``.

    References:
        [EQ-MEAS-DES-135].

    """
    t = _times(n, rho, times)
    if times is None:
        return t, tuple(float(rho) for _ in range(n - 1))
    return t, tuple(float(rho) ** (b - a) for a, b in zip(t, t[1:], strict=False))


@_equation("EQ-MEAS-DES-135")
@_scientific_method(
    "uncertis.ar1.ar1_covariance",
    operation="measurement.design.serially_correlated_covariance",
)
def ar1_covariance(
    n: int, rho: float, sigma: float, times: Sequence[float] | None = None
) -> Matrix:
    """Return the AR(1) covariance matrix of ``n`` readings.

    Args:
        n: Number of readings (at least 1).
        rho: Coefficient per unit time.
        sigma: Marginal standard deviation ``sigma > 0``.
        times: Reading times (default ``0, 1, ...``).

    Returns:
        The matrix ``sigma^2 rho^|t_i - t_j|``.

    Raises:
        ValueError: For ``n < 1``, a non-positive ``sigma`` or invalid ``rho``
            or ``times``.

    References:
        [EQ-MEAS-DES-135].

    """
    if n < 1:
        raise ValueError("n must be at least 1")
    s = require_finite_real(sigma, name="sigma")
    if s <= 0.0:
        raise ValueError("sigma must be positive")
    t = _times(n, rho, times)
    return tuple(
        tuple(
            s * s * (1.0 if i == j else float(rho) ** abs(t[i] - t[j]))
            for j in range(n)
        )
        for i in range(n)
    )


@_equation("EQ-MEAS-DES-135")
@_scientific_method(
    "uncertis.ar1_precision", operation="measurement.design.ar1_information"
)
def ar1_precision(
    n: int, rho: float, sigma: float, times: Sequence[float] | None = None
) -> Matrix:
    """Return the exact inverse of the AR(1) covariance (tridiagonal).

    Args:
        n: Number of readings.
        rho: Coefficient per unit time.
        sigma: Marginal standard deviation.
        times: Reading times (default ``0, 1, ...``).

    Returns:
        The dense ``n x n`` precision matrix with the diagonal and the
        off-diagonal of the module description, divided by ``sigma^2``.

    Raises:
        ValueError: As :func:`ar1_covariance`.

    References:
        [EQ-MEAS-DES-135].

    """
    if n < 1:
        raise ValueError("n must be at least 1")
    s = require_finite_real(sigma, name="sigma")
    if s <= 0.0:
        raise ValueError("sigma must be positive")
    _, r = _steps(n, rho, times)
    out = [[0.0] * n for _ in range(n)]
    out[0][0] = 1.0
    for i, ri in enumerate(r):
        c = 1.0 / (1.0 - ri * ri)
        out[i][i] += ri * ri * c
        out[i + 1][i + 1] += c
        out[i][i + 1] = -ri * c
        out[i + 1][i] = -ri * c
    return tuple(tuple(v / (s * s) for v in row) for row in out)


@_equation("EQ-MEAS-DES-135")
@_equation("EQ-MEAS-DES-136")
@_scientific_method(
    "uncertis.ar1_information",
    operation="measurement.design.serially_correlated_information",
)
def ar1_information(
    rows: Sequence[Sequence[float]],
    rho: float,
    sigma: float,
    times: Sequence[float] | None = None,
) -> Matrix:
    """Return ``F' Sigma^-1 F`` for AR(1) readings, without an inversion.

    Args:
        rows: Design matrix rows ``f_i`` (``n`` rows of length ``p``).
        rho: Coefficient per unit time.
        sigma: Marginal standard deviation.
        times: Reading times (default ``0, 1, ...``).

    Returns:
        The ``p x p`` information, equal to ``F' F / sigma^2`` for
        ``rho = 0``.

    Raises:
        ValueError: For empty or ragged rows, or invalid ``rho``, ``sigma``
            or ``times``.

    References:
        [EQ-MEAS-DES-135], [EQ-MEAS-DES-136].

    """
    matrix = tuple(as_vector(r, name="row") for r in rows)
    n = len(matrix)
    if n < 1 or len(matrix[0]) < 1 or any(len(r) != len(matrix[0]) for r in matrix):
        raise ValueError("rows must be a non-empty rectangular array")
    s = require_finite_real(sigma, name="sigma")
    if s <= 0.0:
        raise ValueError("sigma must be positive")
    p = len(matrix[0])
    _, r = _steps(n, rho, times)
    acc = [[matrix[0][i] * matrix[0][j] for j in range(p)] for i in range(p)]
    for k, rk in enumerate(r):
        white = [matrix[k + 1][i] - rk * matrix[k][i] for i in range(p)]
        scale = 1.0 / (1.0 - rk * rk)
        for i in range(p):
            for j in range(p):
                acc[i][j] += scale * white[i] * white[j]
    return tuple(tuple(v / (s * s) for v in row) for row in acc)


@_equation("EQ-MEAS-DES-136")
@_scientific_method(
    "uncertis.best_ar1_ordering", operation="measurement.design.ar1_ordering"
)
def best_ar1_ordering(
    rows: Sequence[Sequence[float]],
    rho: float,
    sigma: float,
    *,
    criterion: str = "D",
) -> Ar1Design:
    """Return the best time ordering of a set of design rows.

    Args:
        rows: The ``n`` design rows to place at times ``0, 1, ..., n - 1``.
        rho: AR(1) coefficient, ``|rho| < 1``.
        sigma: Marginal standard deviation.
        criterion: ``"D"`` or ``"A"``.

    Returns:
        An :class:`Ar1Design`; identical rows give identical orderings, which
        are counted once. The first ordering in index order wins a tie.

    Raises:
        ValueError: For an unknown criterion or more than 400000 orderings.

    References:
        [EQ-MEAS-DES-136].

    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    matrix = tuple(as_vector(r, name="row") for r in rows)
    n = len(matrix)
    if math.factorial(n) > _MAX_DESIGNS:
        raise ValueError("too many orderings to enumerate")
    seen: set[tuple[tuple[float, ...], ...]] = set()
    best: tuple[float, tuple[int, ...], Matrix] | None = None
    count = 0
    for perm in itertools.permutations(range(n)):
        key = tuple(matrix[i] for i in perm)
        if key in seen:
            continue
        seen.add(key)
        info = ar1_information(key, rho, sigma)
        value = _criterion_value(info, criterion)
        count += 1
        if best is None or (value > best[0] if criterion == "D" else value < best[0]):
            best = (value, perm, info)
    assert best is not None
    return Ar1Design(
        best[1], tuple(float(i) for i in range(n)), criterion, best[0], best[2], count
    )


@_equation("EQ-MEAS-DES-136")
@_scientific_method(
    "uncertis.best_ar1_spacing", operation="measurement.design.optimal_design_selection"
)
def best_ar1_spacing(
    candidates: Sequence[tuple[float, Sequence[float]]],
    runs: int,
    rho: float,
    sigma: float,
    *,
    criterion: str = "D",
) -> Ar1Design:
    """Return the best subset of candidate reading times.

    Args:
        candidates: Pairs ``(time, row)`` with strictly increasing times; the
            row is the design row of a reading at that time.
        runs: Number ``n`` of readings to take.
        rho: Coefficient per unit time, ``0 <= rho < 1``.
        sigma: Marginal standard deviation.
        criterion: ``"D"`` or ``"A"``.

    Returns:
        An :class:`Ar1Design` over all ``comb(C, n)`` subsets, the readings in
        time order; the first subset in index order wins a tie.

    Raises:
        ValueError: For an unknown criterion, ``runs`` outside ``1..C``,
            unordered times or more than 400000 subsets.

    References:
        [EQ-MEAS-DES-136].

    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    pool = tuple(
        (require_finite_real(t, name="time"), as_vector(r, name="row"))
        for t, r in candidates
    )
    if not 1 <= runs <= len(pool):
        raise ValueError("runs must be between 1 and the number of candidates")
    if any(b[0] <= a[0] for a, b in zip(pool, pool[1:], strict=False)):
        raise ValueError("candidate times must be strictly increasing")
    if math.comb(len(pool), runs) > _MAX_DESIGNS:
        raise ValueError("too many subsets to enumerate")
    best: tuple[float, tuple[int, ...], Matrix] | None = None
    count = 0
    for subset in itertools.combinations(range(len(pool)), runs):
        info = ar1_information(
            [pool[i][1] for i in subset], rho, sigma, [pool[i][0] for i in subset]
        )
        value = _criterion_value(info, criterion)
        count += 1
        if best is None or (value > best[0] if criterion == "D" else value < best[0]):
            best = (value, subset, info)
    assert best is not None
    return Ar1Design(
        best[1],
        tuple(pool[i][0] for i in best[1]),
        criterion,
        best[0],
        best[2],
        count,
    )
