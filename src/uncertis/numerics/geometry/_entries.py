"""Components that are numbers or local power series, and lists of them.

A component of a tensor field near a point is a truncated power series in the
displacement from this point. Many components are zero or constant; these are kept as
plain numbers, and products with zero are left out. Tensors are flat lists in the order
in which the last index changes first.

The order of a series is a promise only up to what was asked for: a component that is
zero up to the wanted order is replaced by the number zero.

Main entry points:
    ``total``, ``times``, ``slope``: arithmetic with components.
    ``contracted``, ``outer``, ``permuted``: operations with flat lists.
    ``inverted``, ``determinant``: small matrices of components.

Assumptions:
    All series of one calculation have the same variables, and either all numbers are
    rational or none has to be.

Common pitfalls:
    - ``slope`` lowers the order by one. The caller has to ask for one order more.

References:
    [EQ-GEO-FIELD-001], [REF-BERZ-1999].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.numerics import admath
from uncertis.numerics.differential_algebra import TruncatedSeries

__all__ = [
    "Entry",
    "Number",
    "contracted",
    "determinant",
    "flattened",
    "inverted",
    "is_zero",
    "nested",
    "number",
    "outer",
    "parity",
    "permuted",
    "position",
    "slope",
    "solved",
    "tidy",
    "times",
    "total",
]

Number = float | Fraction
# An int, a float, a Fraction or a TruncatedSeries.
Entry = Any


@_equation("EQ-GEO-FIELD-001")
def is_zero(a: Entry) -> bool:
    """Return whether a component is the number zero.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    return not isinstance(a, TruncatedSeries) and a == 0


@_equation("EQ-GEO-FIELD-001")
def tidy(a: Entry) -> Entry:
    """Return a component, or zero if a series has no term.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    if isinstance(a, TruncatedSeries) and not a.stored_terms:
        return 0
    return a


@_equation("EQ-GEO-FIELD-001")
def times(a: Entry, b: Entry) -> Entry:
    """Return a product.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    if is_zero(a) or is_zero(b):
        return 0
    return a * b


@_equation("EQ-GEO-FIELD-001")
def total(terms: Iterable[Entry]) -> Entry:
    """Return a sum with one rounding.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    found = [v for v in terms if not is_zero(v)]
    if not found:
        return 0
    if len(found) == 1:
        return found[0]
    if any(isinstance(v, TruncatedSeries) for v in found):
        return tidy(admath.fsum(found))
    if any(isinstance(v, float) for v in found):
        return math.fsum(found)
    return sum(found[1:], found[0])


@_equation("EQ-GEO-FIELD-001")
def slope(a: Entry, variable: int) -> Entry:
    """Return the derivative with respect to a variable, of one order less.

    References:
        [EQ-GEO-FIELD-001].

    """
    if not isinstance(a, TruncatedSeries):
        return 0
    return tidy(a.differentiate(variable))


@_equation("EQ-GEO-FIELD-001")
def number(a: Entry) -> Number:
    """Return the value at the point itself.

    References:
        [EQ-GEO-FIELD-001]. The term of order zero.

    """
    if isinstance(a, TruncatedSeries):
        return a.taylor_coefficient((0,) * a.dimension)
    return a if isinstance(a, float | Fraction) else Fraction(a)


@_equation("EQ-GEO-TENSOR-001")
def flattened(values: Any, dimension: int, rank: int) -> list[Entry]:
    """Return nested sequences as a flat list.

    Raises:
        TypeError: If an entry is not a number or a series.
        ValueError: If a length is wrong.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    rows = [values]
    for _ in range(rank):
        fresh: list[Any] = []
        for row in rows:
            if isinstance(row, str) or not isinstance(row, Sequence):
                raise TypeError(f"components need {rank} levels of sequences")
            if len(row) != dimension:
                raise ValueError(f"every level of components needs {dimension} entries")
            fresh.extend(row)
        rows = fresh
    for v in rows:
        if isinstance(v, bool) or not isinstance(
            v, int | float | Fraction | TruncatedSeries
        ):
            raise TypeError("components must be real numbers")
        if isinstance(v, float) and not math.isfinite(v):
            raise ArithmeticError("a component is not finite at this point")
    return [tidy(v) for v in rows]


@_equation("EQ-GEO-TENSOR-001")
def nested(values: Sequence[Any], dimension: int, rank: int) -> Any:
    """Return a flat list as nested tuples.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    rows: list[Any] = list(values)
    for _ in range(rank):
        rows = [tuple(rows[i : i + dimension]) for i in range(0, len(rows), dimension)]
    return rows[0]


@_equation("EQ-GEO-TENSOR-001")
def position(index: Sequence[int], dimension: int) -> int:
    """Return the place of an entry in the flat list.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    place = 0
    for i in index:
        place = place * dimension + i
    return place


@_equation("EQ-GEO-TENSOR-002")
def outer(a: Sequence[Entry], b: Sequence[Entry]) -> list[Entry]:
    """Return all products of entries.

    References:
        [EQ-GEO-TENSOR-002].

    """
    return [times(x, y) for x in a for y in b]


@_equation("EQ-GEO-TENSOR-002")
def contracted(
    a: Sequence[Entry], dimension: int, rank: int, first: int, second: int
) -> list[Entry]:
    """Return the sum over two equal indices.

    References:
        [EQ-GEO-TENSOR-002].

    """
    first, second = min(first, second), max(first, second)
    others = [k for k in range(rank) if k not in (first, second)]
    steps = [dimension ** (rank - 1 - k) for k in range(rank)]
    jump = steps[first] + steps[second]
    return [
        total(
            a[start + i * jump]
            for start in (
                sum(steps[k] * i for k, i in zip(others, index, strict=True)),
            )
            for i in range(dimension)
        )
        for index in itertools.product(range(dimension), repeat=rank - 2)
    ]


@_equation("EQ-GEO-TENSOR-002")
def permuted(
    a: Sequence[Entry], dimension: int, rank: int, order: Sequence[int]
) -> list[Entry]:
    """Return a list whose index ``k`` is the index ``order[k]`` of the given one.

    References:
        [EQ-GEO-TENSOR-002].

    """
    steps = [dimension ** (rank - 1 - k) for k in order]
    return [
        a[sum(s * i for s, i in zip(steps, index, strict=True))]
        for index in itertools.product(range(dimension), repeat=rank)
    ]


@_equation("EQ-GEO-FORM-001")
def parity(order: Sequence[int]) -> int:
    """Return the sign of a permutation, or zero if a number occurs twice.

    References:
        [EQ-GEO-FORM-001].

    """
    if len(set(order)) < len(order):
        return 0
    pairs = sum(a > b for a, b in itertools.combinations(order, 2))
    return -1 if pairs % 2 else 1


@_equation("EQ-GEO-METRIC-001")
def _pivoted(rows: list[list[Entry]]) -> Iterator[tuple[int, int]]:
    """Eliminate column after column and yield the steps and exchanged rows.

    Raises:
        ArithmeticError: If the matrix is singular at the point.

    References:
        [EQ-GEO-METRIC-001]. Gauss elimination with the values at the point as pivots.

    """
    n = len(rows)
    size = max(abs(float(number(v))) for row in rows for v in row[:n])
    for k in range(n):
        best = max(range(k, n), key=lambda r: abs(float(number(rows[r][k]))))
        pivot = number(rows[best][k])
        if not abs(float(pivot)) > 1e-14 * size:
            raise ArithmeticError("a matrix of the metric or of a map is singular here")
        rows[k], rows[best] = rows[best], rows[k]
        yield k, best


@_equation("EQ-GEO-METRIC-001")
def solved(
    matrix: Sequence[Sequence[Entry]], right: Sequence[Sequence[Entry]]
) -> list[list[Entry]]:
    """Return the solution of a linear system with several right-hand sides.

    Raises:
        ArithmeticError: If the matrix is singular at the point.

    References:
        [EQ-GEO-METRIC-001]. Elimination with exchanges of rows.

    """
    n = len(matrix)
    rows = [[*a, *b] for a, b in zip(matrix, right, strict=True)]
    for k, _ in _pivoted(rows):
        pivot = rows[k][k]
        rows[k] = [
            0 if is_zero(v) else v / pivot if j > k else v
            for j, v in enumerate(rows[k])
        ]
        for r in range(n):
            factor = rows[r][k]
            if r != k and not is_zero(factor):
                rows[r] = [
                    v if j <= k else total((v, -times(factor, p)))
                    for j, (v, p) in enumerate(zip(rows[r], rows[k], strict=True))
                ]
    return [row[n:] for row in rows]


@_equation("EQ-GEO-METRIC-001")
def inverted(matrix: Sequence[Sequence[Entry]]) -> list[list[Entry]]:
    """Return the inverse of a matrix of components.

    Raises:
        ArithmeticError: If the matrix is singular at the point.

    References:
        [EQ-GEO-METRIC-001].

    """
    n = len(matrix)
    found: list[list[Entry]] = solved(
        matrix, [[int(i == j) for j in range(n)] for i in range(n)]
    )
    return found


@_equation("EQ-GEO-FORM-002")
def determinant(matrix: Sequence[Sequence[Entry]]) -> Entry:
    """Return the determinant of a matrix of components.

    References:
        [EQ-GEO-FORM-002]. The rows are taken one after the other, with one minor for
        every set of columns.

    """
    n = len(matrix)
    minors: dict[tuple[int, ...], Entry] = {(): 1}
    for r in range(n):
        minors = {
            columns: total(
                times(
                    minors[columns[:k] + columns[k + 1 :]],
                    matrix[r][c] if (r - k) % 2 == 0 else -matrix[r][c],
                )
                for k, c in enumerate(columns)
            )
            for columns in itertools.combinations(range(n), r + 1)
        }
    return minors[tuple(range(n))]
