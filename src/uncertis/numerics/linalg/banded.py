"""Elimination without pivoting for diagonally dominant sparse matrices.

The matrices of Markov chains and of monotone difference schemes are dominated by
their diagonal. Elimination in the given order is stable for them, keeps their
sign pattern and fills in only within the band. The factorization is stored and
can be used for the matrix and for its transpose, which belong to the backward
and the forward equation of the same process ([EQ-LINALG-BAND-001]).

Main entry points:
    ``DominantFactor``: factorize once, solve many times.

Assumptions:
    A matrix that is diagonally dominant by rows or by columns.

Common pitfalls:
    - For a general matrix the elimination can break down or lose accuracy. Use
      ``sparse_lu_factor`` there.

References:
    [EQ-LINALG-BAND-001], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["DominantFactor"]


class DominantFactor:
    """The factors of a sparse matrix without row exchanges.

    Args:
        rows: The nonzero entries of every row by column.

    References:
        [EQ-LINALG-BAND-001], [REF-GOLUB-VANLOAN-2013].

    """

    __slots__ = ("_lower", "_pivots", "_upper")

    @_equation("EQ-LINALG-BAND-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.1", relation="background")
    def __init__(self, rows: Sequence[Mapping[int, float]]) -> None:
        """Eliminate the entries below the diagonal.

        Raises:
            ArithmeticError: If a pivot vanishes against its row.

        Equation:
            [EQ-LINALG-BAND-001].

        References:
            [EQ-LINALG-BAND-001], [REF-GOLUB-VANLOAN-2013, Section 4.1].

        """
        n = len(rows)
        work = [dict(row) for row in rows]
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
            pivot = line.get(k, 0.0)
            if not abs(pivot) > 1e-14 * max(map(abs, line.values()), default=0.0):
                raise ArithmeticError("a pivot vanishes; the matrix is singular")
            rest = [(j, v) for j, v in line.items() if j > k and v]
            factors = []
            for i in sorted(below[k]):
                other = work[i]
                v = other.pop(k, 0.0)
                if not v:
                    continue
                factor = v / pivot
                factors.append((i, factor))
                for j, w in rest:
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
