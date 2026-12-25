"""Operations with lists of columns that several modules of this package share.

References:
    [EQ-OPER-GAL-001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation

Columns = list[list[Any]]


@_equation("EQ-OPER-GAL-001")
def inner(a: Sequence[Any], b: Sequence[Any]) -> Any:
    """Return the sum of the products of the entries, without conjugation.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return sum(map(mul, a, b))


@_equation("EQ-OPER-GAL-001")
def length(v: Sequence[Any]) -> float:
    """Return the Euclidean length of a real or complex vector.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return math.sqrt(sum(abs(x) ** 2 for x in v))


@_equation("EQ-OPER-GAL-001")
def less(v: Sequence[Any], share: Any, u: Sequence[Any]) -> list[Any]:
    """Return ``v - s u``.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return [x - share * y for x, y in zip(v, u, strict=True)]


@_equation("EQ-OPER-GAL-001")
def transposed(rows: Sequence[Sequence[Any]]) -> Columns:
    """Return the rows as columns.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return [list(row) for row in zip(*rows, strict=True)]


@_equation("EQ-OPER-GAL-001")
def image(rows: Sequence[Sequence[Any]], v: Sequence[Any]) -> list[Any]:
    """Return a matrix, given by its rows, times a vector.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return [inner(row, v) for row in rows]


@_equation("EQ-OPER-GAL-001")
def triangular_factor(columns: Sequence[Sequence[Any]]) -> Columns:
    """Return the rows of ``R`` in ``A = Q R`` for a tall matrix.

    A column that depends on the earlier ones gives a zero on the diagonal.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    left = [list(c) for c in columns]
    n = len(left)
    rows = [[0.0 * left[0][0]] * n for _ in range(n)]
    for k in range(n):
        size = length(left[k])
        rows[k][k] = size
        if size == 0.0:
            continue
        unit = [x / size for x in left[k]]
        dual = [x.conjugate() for x in unit]
        for j in range(k + 1, n):
            share = inner(dual, left[j])
            rows[k][j] = share
            left[j] = less(left[j], share, unit)
    return rows


@_equation("EQ-OPER-GAL-001")
def smallest_stretch(columns: Sequence[Sequence[Any]]) -> tuple[float, list[complex]]:
    """Return the smallest singular value of a tall matrix and its direction.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    n = len(columns)
    r = triangular_factor(columns)
    scale = max(abs(v) for row in r for v in row)
    if scale == 0.0:
        return 0.0, [1.0 + 0.0j] + [0.0j] * (n - 1)
    tiny = scale * 1e-200
    for i in range(n):
        if abs(r[i][i]) < tiny:
            r[i][i] = tiny
    down = [[r[i][j].conjugate() for i in range(j)] for j in range(n)]
    v: list[complex] = [
        complex(1.0 + 0.37 * (i * 7 % 5), 0.2 * (i % 3)) for i in range(n)
    ]
    best, value = math.inf, [0.0j]
    for step in range(200):
        size = length(v)
        v = [x / size for x in v]
        stretch = length(
            [
                sum(c[i] * x for c, x in zip(columns, v, strict=True))
                for i in range(len(columns[0]))
            ]
        )
        if stretch < best:
            gain, best, value = best - stretch, stretch, v
        else:
            gain = 0.0
        if step > 2 and gain <= 1e-9 * best:
            break
        y: list[complex] = []
        for j in range(n):
            y.append((v[j] - inner(down[j], y)) / r[j][j])
        for i in reversed(range(n)):
            y[i] = (y[i] - inner(r[i][i + 1 :], y[i + 1 :])) / r[i][i]
        # The size of the solution may be out of range for a singular matrix.
        top = max(map(abs, y))
        v = [x / top for x in y]
    return best, value


@_equation("EQ-OPER-GAL-001")
def stretch_floor(columns: Sequence[Sequence[Any]]) -> float:
    """Return a number that no stretch of a tall matrix is below.

    With ``H = (A* A)^(-1)`` the largest eigenvalue of ``H`` is at most the root of
    order ``k`` of the trace of ``H^k``.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    n = len(columns)
    r = triangular_factor(columns)
    if any(abs(r[i][i]) == 0.0 for i in range(n)):
        return 0.0
    inverse = [[0.0j] * n for _ in range(n)]
    for j in range(n):
        for i in reversed(range(j + 1)):
            total = complex(i == j) - inner(
                r[i][i + 1 : j + 1], [inverse[k][j] for k in range(i + 1, j + 1)]
            )
            inverse[i][j] = total / r[i][i]
    power = [[inner(a, [x.conjugate() for x in b]) for b in inverse] for a in inverse]
    logarithm, order = 0.0, 1
    for _ in range(6):
        trace = sum(power[i][i].real for i in range(n))
        if not 0.0 < trace < math.inf:
            return 0.0
        logarithm += math.log(trace) / order
        power = [[x / trace for x in row] for row in power]
        down = transposed(power)
        power = [[inner(row, c) for c in down] for row in power]
        order *= 2
    trace = sum(power[i][i].real for i in range(n))
    logarithm += math.log(trace) / order
    return math.exp(-0.5 * logarithm) * (1.0 - 1e-9)
