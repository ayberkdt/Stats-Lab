"""Triangular factors of ``A + p M`` without exchanges, for real and complex ``p``.

If the energy of a system falls, all pivots of ``A + p M`` stay away from zero for a
shift ``p`` in the left half-plane, whatever the order of the unknowns is. The order can
then be chosen for few entries alone, and it serves every shift.

References:
    [REF-GOLUB-VANLOAN-2013], [REF-DAVIS-2006].

"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    COOBuilder,
    CSRMatrix,
    SymbolicFactorization,
    sparse_lu_factor,
    symbolic_cholesky,
)

Value = TypeVar("Value", float, complex)


class Pattern:
    """The entries of ``A`` and ``M`` in an order with few entries in the factors.

    References:
        [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def __init__(self, state: CSRMatrix, mass: CSRMatrix) -> None:
        """Choose the order and sort the entries.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        n = state.shape[0]
        entries = {(i, j): v for i, j, v in state.to_triplets()}
        weights = {(i, j): v for i, j, v in mass.to_triplets()}
        places = {(i, i) for i in range(n)}
        for i, j in (*entries, *weights):
            places |= {(i, j), (j, i)}
        builder = COOBuilder((n, n))
        for i, j in sorted(places):
            builder.add(i, j, 1.0)
        self.symbolic: SymbolicFactorization = symbolic_cholesky(
            builder.to_csr(), "min_degree"
        )
        order = self.symbolic.permutation
        self.size, self.order = n, order
        position = [0] * n
        for new, old in enumerate(order):
            position[old] = new
        # For every unknown the earlier ones it is coupled to, with both entries.
        self.before: list[list[tuple[int, float, float, float, float]]] = [
            [] for _ in range(n)
        ]
        self.diagonal: list[tuple[float, float]] = [(0.0, 0.0)] * n
        self.symmetric = state.symmetry_report().symmetric
        for i, j in places:
            k, m = position[i], position[j]
            if m < k:
                self.before[k].append(
                    (
                        m,
                        entries.get((j, i), 0.0),
                        entries.get((i, j), 0.0),
                        weights.get((j, i), 0.0),
                        weights.get((i, j), 0.0),
                    )
                )
            elif m == k:
                self.diagonal[k] = (entries.get((i, i), 0.0), weights.get((i, i), 0.0))

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def rows(self) -> list[list[int]]:
        """Return the columns with entries in each row, in an order for elimination.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        n, parent = self.size, self.symbolic.parent
        mark, found = [-1] * n, []
        for k in range(n):
            mark[k] = k
            segments = []
            for m, *_ in self.before[k]:
                node, path = m, []
                while mark[node] != k:
                    path.append(node)
                    mark[node] = k
                    node = parent[node]
                if path:
                    segments.append(path)
            found.append([v for path in reversed(segments) for v in path])
        return found


class StaticFactor:
    """The factors ``L D U`` of ``A + p M`` in the order of a pattern.

    References:
        [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def __init__(
        self, pattern: Pattern, rows: Sequence[Sequence[int]], shift: complex
    ) -> None:
        """Eliminate the unknowns one after the other.

        Raises:
            ArithmeticError: If a pivot is zero.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        n = pattern.size
        self.pattern = pattern
        p = shift if shift.imag else shift.real
        zero = 0.0 * p
        self.index: list[list[int]] = [[] for _ in range(n)]
        self.up: list[list[complex]] = [[] for _ in range(n)]
        self.low: list[list[complex]] = (
            self.up if pattern.symmetric else [[] for _ in range(n)]
        )
        self.pivots: list[complex] = []
        above, left = [zero] * n, [zero] * n
        for k in range(n):
            for m, up, low, first, second in pattern.before[k]:
                above[m] = up + p * first
                left[m] = low + p * second
            entry, weight = pattern.diagonal[k]
            pivot = entry + p * weight
            for m in rows[k] if pattern.symmetric else ():
                a, ups = above[m], self.up[m]
                above[m] = zero
                for i, y in zip(self.index[m], ups, strict=True):
                    above[i] -= y * a
                b_ = a / self.pivots[m]
                pivot -= b_ * a
                self.index[m].append(k)
                ups.append(b_)
            for m in () if pattern.symmetric else rows[k]:
                a, b, d = above[m], left[m], self.pivots[m]
                above[m] = left[m] = zero
                lows, ups = self.low[m], self.up[m]
                for i, x, y in zip(self.index[m], lows, ups, strict=True):
                    above[i] -= x * a
                    left[i] -= y * b
                a_, b_ = a / d, b / d
                pivot -= b * a_
                self.index[m].append(k)
                lows.append(b_)
                ups.append(a_)
            if not abs(pivot) > 0.0:
                raise ArithmeticError("a pivot is zero")
            self.pivots.append(pivot)

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def solve(self, rhs: Sequence[complex], turned: bool = False) -> list[complex]:
        """Return the solution for one right-hand side, or for the transposed matrix.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        order, n = self.pattern.order, self.pattern.size
        first, second = (self.up, self.low) if turned else (self.low, self.up)
        y: list[complex] = [rhs[i] for i in order]
        for j in range(n):
            v = y[j]
            if v:
                for i, x in zip(self.index[j], first[j], strict=True):
                    y[i] -= x * v
        y = [v / d for v, d in zip(y, self.pivots, strict=True)]
        for j in range(n - 1, -1, -1):
            total = y[j]
            for i, x in zip(self.index[j], second[j], strict=True):
                total -= x * y[i]
            y[j] = total
        found: list[complex] = [0.0] * n
        for k, i in enumerate(order):
            found[i] = y[k]
        return found


class ExchangedFactor:
    """Triangular factors of ``A + p M`` with exchanges of rows.

    They take several times as long and are used where the order of a pattern fails. For
    a complex ``p`` the real and the imaginary part of the solution are the unknowns of
    a real system.

    References:
        [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def __init__(self, state: CSRMatrix, mass: CSRMatrix, shift: complex) -> None:
        """Factor the matrix.

        Raises:
            ArithmeticError: If the matrix is singular.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        self.size, self.wide = state.shape[0], bool(shift.imag)
        step = 2 if self.wide else 1
        builder = COOBuilder((step * self.size, step * self.size))
        for matrix, share in ((state, 1.0 + 0.0j), (mass, complex(shift))):
            for i, j, v in matrix.to_triplets():
                builder.add(step * i, step * j, share.real * v)
                if self.wide:
                    builder.add(2 * i + 1, 2 * j + 1, share.real * v)
                    builder.add(2 * i, 2 * j + 1, -share.imag * v)
                    builder.add(2 * i + 1, 2 * j, share.imag * v)
        self.factor = sparse_lu_factor(builder.to_csr())
        if not self.factor.converged:
            raise ArithmeticError("a shifted matrix is singular")

    @_equation("EQ-MATEQ-LU-001")
    @_source("REF-DAVIS-2006", where=None, relation="background")
    def solve(self, rhs: Sequence[complex], turned: bool = False) -> list[complex]:
        """Return the solution for one right-hand side, or for the transposed matrix.

        References:
            [EQ-MATEQ-LU-001], [REF-DAVIS-2006]. No other equation is evaluated.

        """
        if not self.wide:
            back = self.factor.solve_transpose if turned else self.factor.solve
            return [complex(v) for v in back([complex(v).real for v in rhs])]
        # The transposed real matrix belongs to the conjugate of the transposed one.
        sign = -1.0 if turned else 1.0
        parts = [p for v in rhs for p in (complex(v).real, sign * complex(v).imag)]
        found = (
            self.factor.solve_transpose(parts) if turned else self.factor.solve(parts)
        )
        return [
            complex(x, sign * y) for x, y in zip(found[::2], found[1::2], strict=True)
        ]
