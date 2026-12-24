"""Tall matrices as lists of columns.

References:
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg import lu_solve, symmetric_eigen

Column = list[float]
Columns = list[Column]

UNIT = 2.0**-53


@_equation("EQ-MATEQ-ADI-001")
def inner(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the sum of products.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    return float(sum(map(mul, a, b)))


@_equation("EQ-MATEQ-ADI-001")
def gram(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> Columns:
    """Return the rows of ``A' B``.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    return [[inner(a, b) for b in right] for a in left]


@_equation("EQ-MATEQ-ADI-001")
def small_solution(
    rows: Sequence[Sequence[float]], right: Sequence[float]
) -> list[float]:
    """Return the solution of a small linear system.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    return list(lu_solve(tuple(map(tuple, rows)), tuple(right)))


@_equation("EQ-MATEQ-ADI-001")
def size(columns: Sequence[Sequence[float]]) -> float:
    """Return the norm of Frobenius.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    return math.hypot(*(math.hypot(*c) for c in columns)) if columns else 0.0


@_equation("EQ-MATEQ-ADI-001")
def combined(
    base: Sequence[Sequence[float]] | None,
    columns: Sequence[Sequence[float]],
    weights: Sequence[Sequence[float]],
) -> Columns:
    """Return ``A + V S`` for the rows ``weights`` of ``S``.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    found: Columns = []
    for j in range(len(weights[0]) if weights else 0):
        total = list(base[j]) if base is not None else [0.0] * len(columns[0])
        for column, row in zip(columns, weights, strict=True):
            share = row[j]
            if share:
                total = [x + share * y for x, y in zip(total, column, strict=True)]
        found.append(total)
    return found


@_equation("EQ-MATEQ-ADI-001")
def square_norm(columns: Sequence[Sequence[float]]) -> float:
    """Return ``|W|^2`` for the largest singular value of a few columns.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    if len(columns) < 2:
        return math.fsum(v * v for c in columns for v in c)
    small = gram(columns, columns)
    return max(symmetric_eigen(tuple(map(tuple, small)))[0])


@_equation("EQ-MATEQ-ADI-001")
def orthonormal(
    columns: Sequence[Sequence[float]], basis: Columns | None = None
) -> Columns:
    """Return orthonormal columns for a space; columns that depend are left out.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    found = [] if basis is None else basis
    for column in columns:
        start = math.hypot(*column)
        v, length = list(column), start
        for _ in range(2):
            for q in found:
                share = inner(q, v)
                v = [x - share * y for x, y in zip(v, q, strict=True)]
            length = math.hypot(*v)
        if start > 0.0 and length > 1e-12 * start:
            found.append([x / length for x in v])
    return found
