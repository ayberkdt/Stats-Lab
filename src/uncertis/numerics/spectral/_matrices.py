"""Small helpers for matrices of complex numbers, as lists of rows.

References:
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation

Rows = list[list[complex]]

UNIT = 2.0**-53


@_equation("EQ-SPEC-SCHUR-001")
def checked(matrix: Sequence[Sequence[Any]], name: str = "matrix") -> Rows:
    """Return a square matrix as complex numbers.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    rows = [[complex(v) for v in row] for row in matrix]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{name} must be square")
    if any(
        not (math.isfinite(v.real) and math.isfinite(v.imag)) for r in rows for v in r
    ):
        raise ValueError(f"{name} must be finite")
    return rows


@_equation("EQ-SPEC-SCHUR-001")
def is_real(matrix: Sequence[Sequence[Any]]) -> bool:
    """Return whether no entry of a matrix is complex.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return not any(isinstance(v, complex) and v.imag for row in matrix for v in row)


@_equation("EQ-SPEC-SCHUR-001")
def unit(n: int) -> Rows:
    """Return the unit matrix.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return [[1.0 + 0.0j if i == j else 0.0j for j in range(n)] for i in range(n)]


@_equation("EQ-SPEC-SCHUR-001")
def product(a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]]) -> Rows:
    """Return ``A B``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return [[sum(map(mul, row, c)) for c in columns] for row in a]


@_equation("EQ-SPEC-SCHUR-001")
def image(a: Sequence[Sequence[complex]], v: Sequence[complex]) -> list[complex]:
    """Return ``A v``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return [sum(map(mul, row, v)) for row in a]


@_equation("EQ-SPEC-SCHUR-001")
def adjoint(a: Sequence[Sequence[complex]]) -> Rows:
    """Return the conjugate transpose.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return [[v.conjugate() for v in column] for column in zip(*a, strict=True)]


@_equation("EQ-SPEC-SCHUR-001")
def combined(
    a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]], share: complex = 1.0
) -> Rows:
    """Return ``A + s B``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return [
        [p + share * q for p, q in zip(r, s, strict=True)]
        for r, s in zip(a, b, strict=True)
    ]


@_equation("EQ-SPEC-SCHUR-001")
def scaled(a: Sequence[Sequence[complex]], share: complex) -> Rows:
    """Return ``s A``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return [[share * v for v in row] for row in a]


@_equation("EQ-SPEC-SCHUR-001")
def size(a: Sequence[Sequence[complex]]) -> float:
    """Return the norm of Frobenius.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return math.hypot(*(p for row in a for v in row for p in (v.real, v.imag)))


@_equation("EQ-SPEC-SCHUR-001")
def length(v: Sequence[complex]) -> float:
    """Return the length of a vector.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return math.hypot(*(p for x in v for p in (x.real, x.imag)))


@_equation("EQ-SPEC-SCHUR-001")
def inner(a: Sequence[complex], b: Sequence[complex]) -> complex:
    """Return ``a* b``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return sum(x.conjugate() * y for x, y in zip(a, b, strict=True))


@_equation("EQ-SPEC-SCHUR-001")
def row_sum(a: Sequence[Sequence[complex]]) -> float:
    """Return the largest sum of the moduli in a row.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return max(math.fsum(map(abs, row)) for row in a)


@_equation("EQ-SPEC-SCHUR-001")
def column_sum(a: Sequence[Sequence[complex]]) -> float:
    """Return the largest sum of the moduli in a column.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    return max(math.fsum(map(abs, column)) for column in zip(*a, strict=True))


@_equation("EQ-SPEC-SCHUR-001")
def as_result(
    a: Sequence[Sequence[complex]], real: bool
) -> tuple[tuple[Any, ...], ...]:
    """Return a matrix as tuples, with real numbers if wanted.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    if real:
        return tuple(tuple(v.real for v in row) for row in a)
    return tuple(tuple(complex(v) for v in row) for row in a)
