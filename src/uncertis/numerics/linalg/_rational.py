"""Linear algebra in exact rational arithmetic for small dense data.

Solvers use these functions to settle a question that rounding leaves open:
which rows are independent, whether a point satisfies stored constraints, or
whether a certificate of infeasibility holds. The cost grows with the length
of the numbers, so the module is meant for tens of rows and not for thousands.

References:
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from uncertis._scimeta import source as _source

Row = list[Fraction]
_ZERO = Fraction(0)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def rational_rows(rows: Sequence[Sequence[float | Fraction]]) -> list[Row]:
    """Return the exact rational copy of a float (or rational) matrix.

    References:
        [REF-GOLUB-VANLOAN-2013]. No mathematical equation is evaluated.

    """
    return [[Fraction(v) for v in row] for row in rows]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def product(row: Sequence[Fraction], vector: Sequence[Fraction]) -> Fraction:
    """Return the exact inner product.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    return sum((u * w for u, w in zip(row, vector, strict=True) if u and w), _ZERO)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def independent_rows(rows: list[Row]) -> list[int]:
    """Return the indices of a maximal linearly independent subset of rows.

    Exact Gaussian elimination in rational arithmetic, rows taken in order.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    basis: list[tuple[int, Row]] = []  # (pivot column, reduced row)
    chosen: list[int] = []
    for index, row in enumerate(rows):
        work = list(row)
        for pivot, base in basis:
            if work[pivot] != 0:
                factor = work[pivot] / base[pivot]
                work = [w - factor * b for w, b in zip(work, base, strict=True)]
        pivot_col = next((j for j, w in enumerate(work) if w != 0), None)
        if pivot_col is not None:
            basis.append((pivot_col, work))
            chosen.append(index)
    return chosen


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def solve_exact(a: list[Row], b: Row) -> Row | None:
    """Solve ``a x = b`` exactly by fraction-free Gauss-Jordan elimination.

    Every row is multiplied by its common denominator. The elimination then
    works on integers: after each pivot all entries are divisible by the
    previous pivot, so no greatest common divisor is taken on the way.

    Args:
        a: A matrix of any shape and rank.
        b: The right-hand side.

    Returns:
        A solution, with zero for the unknowns that are not determined, or
        ``None`` when the system has none.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    width = len(a[0]) if a else 0
    table: list[list[int]] = []
    for row, value in zip(a, b, strict=True):
        entries = [*row, value]
        common = math.lcm(*(v.denominator for v in entries))
        table.append([v.numerator * (common // v.denominator) for v in entries])
    pivots: list[int] = []
    previous = 1
    for col in range(width):
        top = len(pivots)
        found = next((r for r in range(top, len(table)) if table[r][col]), None)
        if found is None:
            continue
        table[top], table[found] = table[found], table[top]
        lead = table[top]
        pivot = lead[col]
        for r, current in enumerate(table):
            if r != top:
                factor = current[col]
                table[r] = [
                    (pivot * u - factor * w) // previous
                    for u, w in zip(current, lead, strict=True)
                ]
        previous = pivot
        pivots.append(col)
    if any(row[width] for row in table[len(pivots) :]):
        return None
    x = [_ZERO] * width
    for r, col in enumerate(pivots):
        x[col] = Fraction(table[r][width], table[r][col])
    return x


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def project_on_null_space(rows: list[Row], vector: Row) -> Row:
    """Return the exact orthogonal projection of ``v`` on ``{y : rows y = 0}``.

    The projection is ``v - M'(M M')^-1 M v`` for an independent subset ``M``
    of the rows, evaluated in rational arithmetic, so ``M y = 0`` holds
    exactly for the result.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    m = [rows[i] for i in independent_rows(rows)]
    if not m:
        return list(vector)
    gram = [[product(ri, rj) for rj in m] for ri in m]
    weights = solve_exact(gram, [product(ri, vector) for ri in m])
    assert weights is not None  # the rows of m are independent
    return [
        v - sum((c * ri[j] for c, ri in zip(weights, m, strict=True)), _ZERO)
        for j, v in enumerate(vector)
    ]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def project_on_rows(rows: list[Row], rhs: Row, point: Row) -> Row:
    """Return the nearest point to ``point`` with ``M x = b`` for independent rows.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    keep = independent_rows(rows)
    if not keep:
        return list(point)
    m = [rows[i] for i in keep]
    gram = [[product(a, b) for b in m] for a in m]
    weights = solve_exact(
        gram, [product(m[k], point) - rhs[i] for k, i in enumerate(keep)]
    )
    assert weights is not None  # the rows of m are independent
    return [
        v - sum((w * ri[j] for w, ri in zip(weights, m, strict=True)), _ZERO)
        for j, v in enumerate(point)
    ]
