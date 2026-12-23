"""Tensor trains: arrays with many indices as products of small matrices.

A table with ``d`` indices of length ``n`` has ``n^d`` entries. Many tables of
practical interest depend weakly between groups of indices; then every entry is a
product of ``d`` small matrices, one per index, and ``d n r^2`` numbers describe
the whole table ([EQ-TEN-TT-001]). Sums, products, norms and integrals are
computed from these numbers without ever forming the table. Every operation that
raises the sizes is followed by a truncation with a known error
([EQ-TEN-TT-002]).

Main entry points:
    ``TensorTrain``: entries, algebra, norms, contraction and truncation.
    ``TensorTrain.from_array``: decomposition of a given array.

Assumptions:
    The ranks stay moderate. They depend on the order of the indices; strongly
    coupled ones belong next to each other.

Common pitfalls:
    - A product of two trains multiplies their ranks. Round before the next one.
    - The error of ``round`` is measured in the norm of the whole table, not for
      each entry.

References:
    [EQ-TEN-TT-001], [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.svd import singular_value_decomposition

__all__ = ["TensorTrain"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Rows = Sequence[Sequence[float]]
# One matrix per value of the index.
Core = tuple[Matrix, ...]


@_equation("EQ-TEN-TT-001")
def _times(a: Rows, b: Rows) -> Matrix:
    """Return the product of two matrices.

    References:
        [EQ-TEN-TT-001]. No equation of its own is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return tuple(tuple(sum(map(mul, row, c)) for c in columns) for row in a)


@_equation("EQ-TEN-TT-001")
def _row_times(row: Sequence[float], b: Rows) -> list[float]:
    """Return the product of a row and a matrix.

    References:
        [EQ-TEN-TT-001]. No equation of its own is evaluated.

    """
    return [sum(map(mul, row, c)) for c in zip(*b, strict=True)]


@_equation("EQ-TEN-TT-002")
def _split(matrix: Rows, bound: float, limit: int) -> tuple[Matrix, Vector, Matrix]:
    """Return a truncated singular value decomposition ``U, s, V'``.

    The discarded part has a Frobenius norm of at most ``bound``. At least one
    term is kept.

    References:
        [EQ-TEN-TT-002]. The smallest singular values are dropped.

    """
    found = singular_value_decomposition(tuple(map(tuple, matrix)))
    values = list(found.singular_values)
    keep = len(values)
    tail = 0.0
    while keep > 1:
        tail += values[keep - 1] ** 2
        if tail > bound * bound:
            break
        keep -= 1
    keep = max(1, min(keep, limit))
    left = tuple(tuple(row[:keep]) for row in found.u)
    right = tuple(tuple(row[:keep]) for row in found.v)
    return left, tuple(values[:keep]), tuple(zip(*right, strict=True))


class TensorTrain:
    """A table as a product of matrices, one factor per index.

    Args:
        cores: For every index a tuple of matrices, one per value of the index.
            The first ones have one row, the last ones one column.

    References:
        [EQ-TEN-TT-001], [REF-OSELEDETS-2011].

    """

    __slots__ = ("cores",)

    @_equation("EQ-TEN-TT-001")
    def __init__(self, cores: Sequence[Sequence[Rows]]) -> None:
        """Check and store the cores.

        Raises:
            ValueError: If neighbouring sizes do not fit.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        stored: list[Core] = []
        before = 1
        for core in cores:
            slices = tuple(tuple(tuple(map(float, row)) for row in m) for m in core)
            if not slices or not slices[0] or len(slices[0]) != before:
                raise ValueError("the sizes of neighbouring cores do not fit")
            after = len(slices[0][0])
            if any(
                len(m) != before or any(len(row) != after for row in m) for m in slices
            ):
                raise ValueError("the matrices of a core must have one size")
            stored.append(slices)
            before = after
        if not stored or before != 1:
            raise ValueError("the last core must have one column")
        self.cores: tuple[Core, ...] = tuple(stored)

    @classmethod
    @_equation("EQ-TEN-TT-001")
    def from_vectors(cls, vectors: Sequence[Sequence[float]]) -> TensorTrain:
        """Return the table ``v_1[i_1] v_2[i_2] ...`` of rank one.

        References:
            [EQ-TEN-TT-001]. Every matrix is a number.

        """
        return cls([[[[v]] for v in vector] for vector in vectors])

    @classmethod
    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def from_array(
        cls, array: Any, *, tolerance: float = 1e-12, max_rank: int = 10**9
    ) -> TensorTrain:
        """Decompose an array given as nested sequences.

        Args:
            array: Nested sequences of numbers with equal lengths on every level.
            tolerance: Largest error relative to the Frobenius norm.
            max_rank: Largest rank.

        Returns:
            The train.

        Raises:
            ValueError: If the nesting is not regular.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        shape, flat = _flattened(array)
        size = math.sqrt(math.fsum(v * v for v in flat))
        bound = tolerance * size / math.sqrt(max(1, len(shape) - 1))
        cores: list[Core] = []
        rank = 1
        rest = [flat]
        for n in shape[:-1]:
            # Rows are the pairs (rank, index), columns the remaining indices.
            whole = [v for row in rest for v in row]
            width = len(whole) // (rank * n)
            table = [whole[k * width : (k + 1) * width] for k in range(rank * n)]
            left, values, right = _split(table, bound, max_rank)
            cores.append(
                tuple(tuple(left[a * n + i] for a in range(rank)) for i in range(n))
            )
            rank = len(values)
            rest = [[s * v for v in row] for s, row in zip(values, right, strict=True)]
        n = shape[-1]
        cores.append(tuple(tuple((rest[a][i],) for a in range(rank)) for i in range(n)))
        return cls(cores)

    @property
    @_equation("EQ-TEN-TT-001")
    def shape(self) -> tuple[int, ...]:
        """Return the lengths of the indices.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        return tuple(map(len, self.cores))

    @property
    @_equation("EQ-TEN-TT-001")
    def ranks(self) -> tuple[int, ...]:
        """Return the sizes between neighbouring cores.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        return tuple(len(core[0][0]) for core in self.cores[:-1])

    @property
    @_equation("EQ-TEN-TT-001")
    def stored_numbers(self) -> int:
        """Return the number of stored entries.

        References:
            [EQ-TEN-TT-001]. The sizes of all matrices are added.

        """
        return sum(len(core) * len(core[0]) * len(core[0][0]) for core in self.cores)

    @_equation("EQ-TEN-TT-001")
    def __getitem__(self, index: Sequence[int]) -> float:
        """Return one entry of the table.

        Raises:
            IndexError: If the index does not fit.

        References:
            [EQ-TEN-TT-001]. The matrices are multiplied from the left.

        """
        if len(index) != len(self.cores):
            raise IndexError(f"an index needs {len(self.cores)} parts")
        row: Sequence[float] = (1.0,)
        for core, i in zip(self.cores, index, strict=True):
            row = _row_times(row, core[i])
        return row[0]

    @_equation("EQ-TEN-TT-001")
    def contracted(self, vectors: Sequence[Sequence[float]]) -> float:
        """Return ``sum T[i_1, ..., i_d] v_1[i_1] ... v_d[i_d]``.

        Integrals and mean values of tabulated functions have this form.

        Raises:
            ValueError: If a vector has the wrong length.

        References:
            [EQ-TEN-TT-001]. Each index is summed on its own.

        """
        if tuple(map(len, vectors)) != self.shape:
            raise ValueError("one vector per index with its length is needed")
        row: Sequence[float] = (1.0,)
        for core, weights in zip(self.cores, vectors, strict=True):
            row = _row_times(row, _mixed(core, weights))
        return row[0]

    @_equation("EQ-TEN-TT-001")
    def to_array(self) -> Any:
        """Return the whole table as nested lists.

        References:
            [EQ-TEN-TT-001]. Every entry is formed; only for small tables.

        """

        @_equation("EQ-TEN-TT-001")
        def level(row: Sequence[float], k: int) -> Any:
            """Return the part of the table behind a partial product.

            References:
                [EQ-TEN-TT-001]. One more matrix is multiplied.

            """
            if k == len(self.cores):
                return row[0]
            return [level(_row_times(row, m), k + 1) for m in self.cores[k]]

        return level((1.0,), 0)

    @_equation("EQ-TEN-TT-001")
    def __add__(self, other: object) -> TensorTrain:
        """Return the sum of two tables; the ranks are added.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-TEN-TT-001]. The matrices form blocks on the diagonal.

        """
        if not isinstance(other, TensorTrain):
            return NotImplemented
        if other.shape != self.shape:
            raise ValueError("the tables have different shapes")
        last = len(self.cores) - 1
        if last == 0:
            return TensorTrain(
                [
                    [
                        [[a[0][0] + b[0][0]]]
                        for a, b in zip(self.cores[0], other.cores[0], strict=True)
                    ]
                ]
            )
        cores = []
        for k, (first, second) in enumerate(zip(self.cores, other.cores, strict=True)):
            core = []
            for a, b in zip(first, second, strict=True):
                if k == 0:
                    core.append([[*a[0], *b[0]]])
                elif k == last:
                    core.append([*map(list, a), *map(list, b)])
                else:
                    left, right = [0.0] * len(b[0]), [0.0] * len(a[0])
                    core.append(
                        [[*row, *left] for row in a] + [[*right, *row] for row in b]
                    )
            cores.append(core)
        return TensorTrain(cores)

    @_equation("EQ-TEN-TT-001")
    def scaled(self, factor: float) -> TensorTrain:
        """Return the table multiplied by a number.

        References:
            [EQ-TEN-TT-001]. The first core takes the factor.

        """
        first = [[[factor * v for v in row] for row in m] for m in self.cores[0]]
        return TensorTrain([first, *self.cores[1:]])

    @_equation("EQ-TEN-TT-001")
    def __sub__(self, other: object) -> TensorTrain:
        """Return the difference of two tables.

        References:
            [EQ-TEN-TT-001]. The second one is multiplied by minus one.

        """
        if not isinstance(other, TensorTrain):
            return NotImplemented
        return self + other.scaled(-1.0)

    @_equation("EQ-TEN-TT-001")
    def product(self, other: TensorTrain) -> TensorTrain:
        """Return the product entry by entry; the ranks are multiplied.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-TEN-TT-001]. The matrices are Kronecker products.

        """
        if other.shape != self.shape:
            raise ValueError("the tables have different shapes")
        return TensorTrain(
            [
                [
                    [[x * y for x in row for y in line] for row in a for line in b]
                    for a, b in zip(first, second, strict=True)
                ]
                for first, second in zip(self.cores, other.cores, strict=True)
            ]
        )

    @_equation("EQ-TEN-TT-001")
    def inner(
        self, other: TensorTrain, weights: Sequence[Sequence[float]] | None = None
    ) -> float:
        """Return the scalar product of two tables, optionally with weights.

        Args:
            other: A table of the same shape.
            weights: One vector per index; the entries are multiplied by the
                product of the weights.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-TEN-TT-001]. The sum over one index at a time.

        """
        if other.shape != self.shape:
            raise ValueError("the tables have different shapes")
        state: Rows = ((1.0,),)
        for k, (first, second) in enumerate(zip(self.cores, other.cores, strict=True)):
            total = [[0.0] * len(second[0][0]) for _ in first[0][0]]
            for i, (a, b) in enumerate(zip(first, second, strict=True)):
                w = 1.0 if weights is None else weights[k][i]
                if not w:
                    continue
                part = _times(list(zip(*a, strict=True)), _times(state, b))
                for line, row in zip(total, part, strict=True):
                    for j, v in enumerate(row):
                        line[j] += w * v
            state = total
        return state[0][0]

    @_equation("EQ-TEN-TT-002")
    def _orthogonal(self) -> list[list[Rows]]:
        """Return cores of which all but the first have orthonormal rows.

        References:
            [EQ-TEN-TT-002]. The other factors move to the left.

        """
        cores: list[list[Rows]] = [list(core) for core in self.cores]
        for k in range(len(cores) - 1, 0, -1):
            after = len(cores[k][0][0])
            table = [
                [v for m in cores[k] for v in m[a]] for a in range(len(cores[k][0]))
            ]
            left, values, right = _split(table, 0.0, 10**9)
            cores[k] = [
                tuple(tuple(row[i * after : (i + 1) * after]) for row in right)
                for i in range(len(cores[k]))
            ]
            carry = [[v * s for v, s in zip(row, values, strict=True)] for row in left]
            cores[k - 1] = [_times(m, carry) for m in cores[k - 1]]
        return cores

    @property
    @_equation("EQ-TEN-TT-002")
    def norm(self) -> float:
        """Return the Frobenius norm.

        The value is accurate also for the difference of two trains that are
        almost equal, where the scalar product loses half of the digits.

        References:
            [EQ-TEN-TT-002]. The norm of the first core when the others have
            orthonormal rows.

        """
        first = self._orthogonal()[0]
        return math.sqrt(math.fsum(v * v for m in first for row in m for v in row))

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def round(self, tolerance: float = 1e-10, max_rank: int = 10**9) -> TensorTrain:
        """Return a train with smaller ranks and a bounded error.

        Args:
            tolerance: Largest error relative to the norm of the table.
            max_rank: Largest rank; it can make the error larger.

        Returns:
            The truncated train.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        d = len(self.cores)
        if d == 1:
            return self
        cores = self._orthogonal()
        size = math.sqrt(math.fsum(v * v for m in cores[0] for row in m for v in row))
        bound = tolerance * size / math.sqrt(d - 1)
        for k in range(d - 1):
            n, before = len(cores[k]), len(cores[k][0])
            table = [list(m[a]) for m in cores[k] for a in range(before)]
            left, values, right = _split(table, bound, max_rank)
            cores[k] = [tuple(left[i * before : (i + 1) * before]) for i in range(n)]
            carry = [[s * v for v in row] for s, row in zip(values, right, strict=True)]
            cores[k + 1] = [_times(carry, m) for m in cores[k + 1]]
        return TensorTrain(cores)

    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def __repr__(self) -> str:
        """Return shape and ranks.

        References:
            [REF-OSELEDETS-2011]. No mathematical equation is evaluated.

        """
        return f"TensorTrain(shape={self.shape}, ranks={self.ranks})"


@_equation("EQ-TEN-TT-001")
def _mixed(core: Core, weights: Sequence[float]) -> list[list[float]]:
    """Return ``sum_i w_i G[i]`` for one core.

    References:
        [EQ-TEN-TT-001]. The matrices of a core are combined.

    """
    total = [[0.0] * len(core[0][0]) for _ in core[0]]
    for m, w in zip(core, weights, strict=True):
        if w:
            for line, row in zip(total, m, strict=True):
                for j, v in enumerate(row):
                    line[j] += w * v
    return total


@_equation("EQ-TEN-TT-002")
def _flattened(array: Any) -> tuple[list[int], list[float]]:
    """Return shape and entries of nested sequences.

    Raises:
        ValueError: If the nesting is not regular.

    References:
        [EQ-TEN-TT-002]. No equation is evaluated.

    """
    shape = []
    level = array
    while isinstance(level, Sequence):
        if not len(level):
            raise ValueError("an index has the length zero")
        shape.append(len(level))
        level = level[0]
    if not shape:
        raise ValueError("array must have at least one index")

    @_equation("EQ-TEN-TT-002")
    def entries(part: Any, depth: int) -> list[float]:
        """Return the entries below one level.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        if depth == len(shape):
            if isinstance(part, Sequence):
                raise ValueError("the nesting is not regular")
            return [float(part)]
        if not isinstance(part, Sequence) or len(part) != shape[depth]:
            raise ValueError("the nesting is not regular")
        return [v for item in part for v in entries(item, depth + 1)]

    return shape, entries(array, 0)
