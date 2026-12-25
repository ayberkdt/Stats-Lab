"""The exponential of a rational matrix with a proved error.

The matrices of exact models have fractions as entries, and integers of any length cost
little. The exponential is therefore computed with fixed point numbers of a few hundred
bits, and the error is bounded from the largest sums of rows: of the first term that is
left out, and of every rounding on the way ([EQ-SYM-EXP-001]).

Main entry points:
    ``exact_action``: ``exp(t A) c`` as fractions, with one bound for all entries.

Assumptions:
    The matrix has some hundred rows at most.

Common pitfalls:
    - The work grows with ``t |A|``. For large values the matrix is squared, which needs
      a dense matrix of the same size.

References:
    [EQ-SYM-EXP-001], [REF-MOLER-VAN-LOAN-2003].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["exact_action"]

Integers = list[dict[int, int]]

#: The series is summed for a vector up to this size of ``t |A|``.
_LONGEST_SERIES = 400
#: Bits of the result, and the largest number of bits that is tried.
_BITS, _MOST_BITS = 80, 20_000
#: Largest matrix that is squared.
_DENSE = 160


@_equation("EQ-SYM-EXP-001")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
def exact_action(
    rows: Sequence[dict[int, Fraction]], vectors: Sequence[Sequence[Fraction]]
) -> tuple[list[list[Fraction]], Fraction]:
    """Return ``exp(B) c`` for vectors ``c`` and a bound of every entry's error.

    Args:
        rows: The matrix ``B``, one table of the nonzero entries per row.
        vectors: The vectors ``c``.

    Raises:
        ArithmeticError: If the matrix is too large or needs too many bits.

    References:
        [EQ-SYM-EXP-001], [REF-MOLER-VAN-LOAN-2003].

    """
    below = math.lcm(1, *(v.denominator for row in rows for v in row.values()))
    table = [{j: int(v * below) for j, v in row.items()} for row in rows]
    size = Fraction(
        max((sum(map(abs, row.values())) for row in table), default=0), below
    )
    largest = max((abs(v) for c in vectors for v in c), default=Fraction(0))
    if not size or not largest:
        return [list(c) for c in vectors], Fraction(0)
    units = [[v / largest for v in c] for c in vectors]
    if size <= _LONGEST_SERIES:
        bits = _BITS + math.ceil(1.45 * float(size)) + 12
        found = [_series(table, below, size, c, bits) for c in units]
        error = max(e for _, e in found)
        scale = largest / 2**bits
        return [[scale * v for v in c] for c, _ in found], scale * error
    return _squared(table, below, size, units, largest)


@_equation("EQ-SYM-EXP-001")
def _series(
    table: Integers, below: int, size: Fraction, vector: Sequence[Fraction], bits: int
) -> tuple[list[int], Fraction]:
    """Return the series for one vector in units of ``2^-bits`` and a bound.

    References:
        [EQ-SYM-EXP-001]. One product with the matrix per term.

    """
    term = [_nearest(v.numerator << bits, v.denominator) for v in vector]
    total = list(term)
    growth = float(size) * (1.0 + 1e-12)
    single = summed = 0.5
    k = 0
    while True:
        k += 1
        term = [
            _nearest(sum(m * term[j] for j, m in row.items()), below * k)
            for row in table
        ]
        single = (single * growth / k + 0.5) * (1.0 + 1e-12)
        summed = (summed + single) * (1.0 + 1e-12)
        total = [a + b for a, b in zip(total, term, strict=True)]
        ratio = growth / (k + 1)
        if ratio <= 0.5 and max(map(abs, term)) <= 1:
            rest = (1.0 + single) * ratio / (1.0 - ratio)
            return total, Fraction((summed + rest) * (1.0 + 1e-12))


@_equation("EQ-SYM-EXP-001")
def _squared(
    table: Integers,
    below: int,
    size: Fraction,
    units: Sequence[Sequence[Fraction]],
    largest: Fraction,
) -> tuple[list[list[Fraction]], Fraction]:
    """Return ``exp(B) c`` from repeated squares of the exponential of a part of ``B``.

    Raises:
        ArithmeticError: If the matrix is too large or needs too many bits.

    References:
        [EQ-SYM-EXP-001]. ``exp(B) = exp(B / 2^s)^(2^s)``.

    """
    count = len(table)
    if count > _DENSE:
        raise ArithmeticError(
            f"the time is too long for a model with {count} functions"
        )
    turns = max(0, math.ceil(math.log2(float(size)))) + 1
    bits = 2 * _BITS + turns
    while bits <= _MOST_BITS:
        one = 1 << bits
        columns = []
        error = 0
        for j in range(count):
            unit = [Fraction(int(i == j)) for i in range(count)]
            column, slip = _series(table, below << turns, size / 2**turns, unit, bits)
            columns.append(column)
            error += math.ceil(slip)
        matrix = [list(row) for row in zip(*columns, strict=True)]
        for _ in range(turns):
            # Everything in units of 2^-bits; rounded up.
            norm = max(sum(map(abs, row)) for row in matrix)
            error = (2 * norm * error + error * error) // one + 1 + count
            if error > one:
                break
            turned = list(zip(*matrix, strict=True))
            matrix = [
                [
                    _nearest(sum(a * b for a, b in zip(row, c, strict=True) if a), one)
                    for c in turned
                ]
                for row in matrix
            ]
        scale = largest / one
        if error <= one >> _BITS:
            found = [
                [
                    scale * sum((m * v for m, v in zip(row, c, strict=True)), 0)
                    for row in matrix
                ]
                for c in units
            ]
            # The entries of the vectors are at most one.
            return found, scale * error
        bits *= 2
    raise ArithmeticError("the exponential needs too many bits")


@_equation("EQ-SYM-EXP-001")
def _nearest(value: int, divisor: int) -> int:
    """Return a quotient rounded to the nearest integer.

    References:
        [EQ-SYM-EXP-001]. The error is at most one half.

    """
    return (2 * value + divisor) // (2 * divisor)
