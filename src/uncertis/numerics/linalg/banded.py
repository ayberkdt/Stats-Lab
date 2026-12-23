"""Elimination without pivoting for diagonally dominant sparse matrices.

The matrices of Markov chains and of monotone difference schemes are dominated by
their diagonal. Elimination in the given order is stable for them, keeps their
sign pattern and fills in only within the band. The factorization is stored and
can be used for the matrix and for its transpose, which belong to the backward
and the forward equation of the same process ([EQ-LINALG-BAND-001]).

The rows of a Markov chain add to zero, or to the small rate at which it is left.
This rate decides about rare events, and it is lost when the diagonal is stored as a
rounded sum. Given separately as ``excess``, it is carried through an elimination
without any subtraction, and every entry of the solution for a nonnegative
right-hand side has a small relative error, however rare the event is
([EQ-LINALG-BAND-002]).

Main entry points:
    ``DominantFactor``: factorize once, solve many times.

Assumptions:
    A matrix that is diagonally dominant by rows or by columns.

Common pitfalls:
    - For a general matrix the elimination can break down or lose accuracy. Use
      ``sparse_lu_factor`` there.

References:
    [EQ-LINALG-BAND-001], [EQ-LINALG-BAND-002], [REF-GOLUB-VANLOAN-2013],
    [REF-GRASSMANN-TAKSAR-HEYMAN-1985].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["DominantFactor"]


class DominantFactor:
    """The factors ``L U`` of a sparse diagonally dominant matrix.

    Args:
        rows: The nonzero entries of every row by column.
        excess: The sum of every row, for a matrix with entries that are not positive
            beside the diagonal. The diagonal entries are not used then.

    References:
        [EQ-LINALG-BAND-001], [EQ-LINALG-BAND-002], [REF-GOLUB-VANLOAN-2013],
        [REF-GRASSMANN-TAKSAR-HEYMAN-1985].

    """

    __slots__ = ("_lower", "_pivots", "_upper")

    @_equation("EQ-LINALG-BAND-001")
    @_equation("EQ-LINALG-BAND-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.1", relation="background")
    @_source("REF-GRASSMANN-TAKSAR-HEYMAN-1985", where=None, relation="background")
    def __init__(
        self, rows: Sequence[Mapping[int, float]], excess: Sequence[float] | None = None
    ) -> None:
        """Eliminate the entries below the diagonal in the given order.

        Raises:
            ArithmeticError: If a pivot vanishes against its row.
            ValueError: If ``excess`` is given and a row sum is negative or an entry
                beside the diagonal is positive.

        Equation:
            [EQ-LINALG-BAND-001], [EQ-LINALG-BAND-002].

        References:
            [EQ-LINALG-BAND-001], [EQ-LINALG-BAND-002],
            [REF-GOLUB-VANLOAN-2013, Section 4.1], [REF-GRASSMANN-TAKSAR-HEYMAN-1985].

        """
        n = len(rows)
        work = [dict(row) for row in rows]
        sums = None if excess is None else [float(v) for v in excess]
        if sums is not None:
            if len(sums) != n or not all(v >= 0.0 for v in sums):
                raise ValueError("excess needs one number per row, none negative")
            for i, row in enumerate(work):
                row.pop(i, None)
                if any(v > 0.0 for v in row.values()):
                    raise ValueError("entries beside the diagonal must not be positive")
        below: list[set[int]] = [set() for _ in range(n)]
        for i, row in enumerate(work):
            for j in row:
                if j < i:
                    below[j].add(i)
        self._pivots: list[float] = []
        self._upper: list[list[tuple[int, float]]] = []
        self._lower: list[list[tuple[int, float]]] = []
        for k in range(n):
            line = work[k]
            rest = [(j, v) for j, v in line.items() if j > k and v]
            if sums is None:
                pivot = line.get(k, 0.0)
                tiny = 1e-14 * max(map(abs, line.values()), default=0.0)
            else:
                pivot, tiny = sums[k] - math.fsum(v for _, v in rest), 0.0
            if not abs(pivot) > tiny:
                raise ArithmeticError("a pivot vanishes; the matrix is singular")
            factors = []
            for i in sorted(below[k]):
                other = work[i]
                v = other.pop(k, 0.0)
                if not v:
                    continue
                factor = v / pivot
                factors.append((i, factor))
                if sums is not None:
                    # Both terms are positive, here and in every entry below.
                    sums[i] -= factor * sums[k]
                for j, w in rest:
                    if j == i and sums is not None:
                        continue
                    if j in other:
                        other[j] -= factor * w
                    else:
                        other[j] = -factor * w
                        if j < i:
                            below[j].add(i)
            self._pivots.append(pivot)
            self._upper.append(rest)
            self._lower.append(factors)
            work[k] = {}

    @_equation("EQ-LINALG-BAND-001")
    def solve(self, right: Sequence[float]) -> list[float]:
        """Return ``x`` with ``A x = b``.

        References:
            [EQ-LINALG-BAND-001]. Two triangular systems are solved.

        """
        x = [float(v) for v in right]
        for v_index, factors in enumerate(self._lower):
            v = x[v_index]
            if v:
                for i, factor in factors:
                    x[i] -= factor * v
        for k in reversed(range(len(x))):
            total = x[k]
            for j, w in self._upper[k]:
                total -= w * x[j]
            x[k] = total / self._pivots[k]
        return x

    @_equation("EQ-LINALG-BAND-001")
    def solve_transposed(self, right: Sequence[float]) -> list[float]:
        """Return ``x`` with ``A'x = b``.

        References:
            [EQ-LINALG-BAND-001]. The factors are used in the opposite order.

        """
        x = [float(v) for v in right]
        for k, pivot in enumerate(self._pivots):
            x[k] /= pivot
            v = x[k]
            if v:
                for j, w in self._upper[k]:
                    x[j] -= w * v
        for k in reversed(range(len(x))):
            total = x[k]
            for i, factor in self._lower[k]:
                total -= factor * x[i]
            x[k] = total
        return x
