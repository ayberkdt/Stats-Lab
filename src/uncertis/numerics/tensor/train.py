"""Tensor trains: arrays with many indices as products of small matrices.

A table with ``d`` indices of length ``n`` has ``n^d`` entries. Many tables of
practical interest depend weakly between groups of indices; then every entry is a
product of ``d`` small matrices, one per index, and ``d n r^2`` numbers describe
the whole table ([EQ-TEN-TT-001]). Sums, products, norms and integrals are
computed from these numbers without ever forming the table. Every operation that
raises the sizes is followed by a truncation whose error is known, not guessed
([EQ-TEN-TT-002]).

Main entry points:
    ``TensorTrain``: entries, algebra, norms, contraction and truncation.
    ``TensorTrain.truncated``: the truncation together with its error.
    ``TensorTrain.from_array``: decomposition of a given array.

Assumptions:
    The ranks stay moderate. They depend on the order of the indices; strongly
    coupled ones belong next to each other.

Common pitfalls:
    - A product of two trains multiplies their ranks. Round before the next one.
    - The error of ``round`` is measured in the norm of the whole table, not for
      each entry.
    - A rank limit and a tolerance can contradict each other. Then the limit wins,
      and a ``TensorRankWarning`` or ``Truncation.met`` says so.

References:
    [EQ-TEN-TT-001], [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

"""

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor._sweeps import Core, Vector, Working, split, split_array

__all__ = ["TensorRankWarning", "TensorTrain", "Truncation"]

Rows = Sequence[Sequence[float]]

# Tables with more entries than this one are never formed.
_LARGEST_TABLE = 5_000_000


class TensorRankWarning(RuntimeWarning):
    """A rank limit made the error of a train larger than its tolerance.

    References:
        [EQ-TEN-TT-002]. No equation is evaluated.

    """


@_equation("EQ-TEN-TT-001")
def _row_times(row: Sequence[float], b: Rows) -> list[float]:
    """Return the product of a row and a matrix.

    References:
        [EQ-TEN-TT-001]. No equation of its own is evaluated.

    """
    return [sum(map(mul, row, c)) for c in zip(*b, strict=True)]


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
        cls, array: Any, *, tolerance: float | None = 1e-12, max_rank: int | None = None
    ) -> TensorTrain:
        """Decompose an array given as nested sequences.

        Args:
            array: Nested sequences of numbers with equal lengths on every level,
                or an object with a method ``tolist``.
            tolerance: Largest error relative to the Frobenius norm. ``None``
                leaves the error to the rank limit.
            max_rank: Largest rank, or ``None``.

        Returns:
            The train. :func:`~uncertis.numerics.tensor.train_decomposition` returns
            its error too.

        Raises:
            ValueError: If the nesting is not regular.

        Warns:
            TensorRankWarning: If the rank limit breaks the tolerance.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        return _announced(decomposed(array, tolerance, max_rank))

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
    def summed(self, vectors: Mapping[int, Sequence[float]]) -> TensorTrain:
        """Return the table with some indices summed against vectors.

        Args:
            vectors: One vector for every position that is to disappear. At least
                one index must stay.

        Returns:
            The train over the other indices, in their order.

        Raises:
            ValueError: If a position or a length does not fit, or if no index
                stays.

        References:
            [EQ-TEN-TT-001]. The matrices that are left over are multiplied into a
            neighbour.

        """
        shape = self.shape
        if any(
            not 0 <= k < len(shape) or len(v) != shape[k] for k, v in vectors.items()
        ):
            raise ValueError("a vector needs a position and the length of its index")
        if len(vectors) >= len(shape):
            raise ValueError("at least one index must stay")
        cores: list[list[list[list[float]]]] = []
        carry: list[list[float]] | None = None
        for k, core in enumerate(self.cores):
            if k in vectors:
                own = _mixed(core, vectors[k])
                carry = (
                    own if carry is None else [_row_times(row, own) for row in carry]
                )
                continue
            cores.append(
                [
                    [list(row) for row in m]
                    if carry is None
                    else [_row_times(row, m) for row in carry]
                    for m in core
                ]
            )
            carry = None
        if carry is not None:
            end = carry
            cores[-1] = [[_row_times(row, end) for row in m] for m in cores[-1]]
        return TensorTrain(cores)

    @_equation("EQ-TEN-TT-001")
    def outer(self, other: TensorTrain) -> TensorTrain:
        """Return the table ``T[i] S[j]`` over the indices of both tables.

        References:
            [EQ-TEN-TT-001]. The cores follow each other; the rank between them is
            one.

        """
        return TensorTrain([*self.cores, *other.cores])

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
    @_equation("EQ-TEN-TT-002")
    def product(
        self, other: TensorTrain, *, tolerance: float | None = None
    ) -> TensorTrain:
        """Return the product entry by entry.

        Args:
            other: A table of the same shape.
            tolerance: Without it the ranks are multiplied and nothing is lost. With it
                the product is truncated to this relative error. If a train with the
                multiplied ranks would need more numbers than the table itself, the
                table is formed instead.

        Raises:
            ValueError: If the shapes differ or the tolerance is negative.

        References:
            [EQ-TEN-TT-001], [EQ-TEN-TT-002]. The matrices are Kronecker products.

        """
        if other.shape != self.shape:
            raise ValueError("the tables have different shapes")
        if tolerance is not None:
            _check(tolerance, None)
            ranks = [
                1,
                *(a * b for a, b in zip(self.ranks, other.ranks, strict=True)),
                1,
            ]
            numbers = sum(
                a * n * b for a, n, b in zip(ranks, self.shape, ranks[1:], strict=False)
            )
            total = math.prod(self.shape)
            if numbers <= 4 * total or total > _LARGEST_TABLE:
                return self.product(other).round(tolerance)
            entries = zip(self._entries(), other._entries(), strict=True)
            work, *_ = split_array(
                active_kernels(),
                [a * b for a, b in entries],
                self.shape,
                tolerance,
                None,
            )
            return TensorTrain(work.nested())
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
    def _entries(self) -> list[float]:
        """Return all entries, the last index running fastest.

        References:
            [EQ-TEN-TT-001].

        """
        kernels = active_kernels()
        work = Working.of(kernels, self.cores)
        state = kernels.matrix([1.0], 1)
        for block, n in zip(work.cores, work.shape, strict=True):
            state = kernels.product(state, block)
            state = kernels.folded(state, kernels.size(state)[0] * n)
        return [math.ldexp(v, work.exponent) for v in kernels.numbers(state)]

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
        kernels = active_kernels()
        first, second = (Working.of(kernels, t.cores) for t in (self, other))
        state = kernels.matrix((1.0,), 1)
        exponent = first.exponent + second.exponent
        for k, n in enumerate(self.shape):
            part = kernels.product(state, second.cores[k])
            if weights is not None:
                after = second.ranks[k + 1]
                part = kernels.times_columns(
                    part, [float(w) for w in weights[k] for _ in range(after)]
                )
            rows = first.ranks[k] * n
            state = kernels.product(
                kernels.turned(kernels.folded(first.cores[k], rows)),
                kernels.folded(part, rows),
            )
            top = kernels.largest(state)
            if not top:
                return 0.0
            shift = math.frexp(top)[1]
            if abs(shift) > 100:
                state = kernels.scaled(state, math.ldexp(1.0, -shift))
                exponent += shift
        return math.ldexp(kernels.numbers(state)[0], exponent)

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
        work = Working.of(active_kernels(), self.cores)
        work.orthogonal_rows()
        return math.ldexp(work.size(), work.exponent)

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def truncated(
        self, tolerance: float | None = 1e-10, max_rank: int | None = None
    ) -> Truncation:
        """Return a train with smaller ranks together with its error.

        Args:
            tolerance: Largest error relative to the norm of the table. ``None``
                leaves the error to the rank limit.
            max_rank: Largest rank, or ``None``.

        Returns:
            The truncated train, its error and what limited it.

        Raises:
            ValueError: If the tolerance is negative, or the rank below one.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        return reduced(Working.of(active_kernels(), self.cores), tolerance, max_rank)

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def round(
        self, tolerance: float | None = 1e-10, max_rank: int | None = None
    ) -> TensorTrain:
        """Return a train with smaller ranks and a bounded error.

        Args:
            tolerance: Largest error relative to the norm of the table. ``None``
                leaves the error to the rank limit.
            max_rank: Largest rank, or ``None``. It can make the error larger.

        Returns:
            The truncated train. :meth:`truncated` returns its error too.

        Raises:
            ValueError: If the tolerance is negative, or the rank below one.

        Warns:
            TensorRankWarning: If the rank limit breaks the tolerance.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        return _announced(self.truncated(tolerance, max_rank))

    @_equation("EQ-TEN-TT-003")
    @_equation("EQ-TEN-TT-002")
    def permuted(
        self,
        order: Sequence[int],
        tolerance: float | None = 1e-12,
        max_rank: int | None = None,
    ) -> Truncation:
        """Return the table with its indices in another order.

        Args:
            order: ``order[k]`` is the present position of the index that comes to
                position ``k``.
            tolerance: Largest error relative to the norm of the table, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The train ``S[i_order[0], i_order[1], ...] = T[i_0, i_1, ...]``. The
            ranks can be much larger or smaller than before. The error is an upper
            bound: the errors of the single exchanges are added.

        Raises:
            ValueError: If ``order`` is not a permutation.

        Equation:
            [EQ-TEN-TT-003].

        References:
            [EQ-TEN-TT-003], [EQ-TEN-TT-002]. Neighbours are exchanged one after the
            other.

        """
        _check(tolerance, max_rank)
        d = len(self.cores)
        if sorted(order) != list(range(d)):
            raise ValueError("order must hold every position once")
        rank_of = {position: k for k, position in enumerate(order)}
        places = [rank_of[k] for k in range(d)]
        swaps = sum(a > b for k, a in enumerate(places) for b in places[k + 1 :])
        kernels = active_kernels()
        work = Working.of(kernels, self.cores)
        work.orthogonal_rows()
        whole = work.size()
        budget = 0.0 if tolerance is None else (tolerance / max(1, swaps)) ** 2
        error = 0.0
        limited: set[int] = set()
        spectra: list[Vector] = [(1.0,)] * (d - 1)
        centre = 0
        for end in range(d - 1, 0, -1):
            # One pass of a bubble sort; the core without orthogonality moves along.
            start = next((k for k in range(end) if places[k] > places[k + 1]), None)
            if start is None:
                continue
            _move_centre(work, centre, start)
            centre = start
            for k in range(start, end):
                before, after = work.ranks[k], work.ranks[k + 2]
                n, m = work.shape[k], work.shape[k + 1]
                pair = kernels.product(
                    kernels.folded(work.cores[k], before * n), work.cores[k + 1]
                )
                exchange = places[k] > places[k + 1]
                if exchange:
                    # (before, n, m, after) becomes (before, m, n, after).
                    pair = kernels.exchanged(pair, before, n, m, after)
                    work.shape[k], work.shape[k + 1] = m, n
                    places[k], places[k + 1] = places[k + 1], places[k]
                u, carry, scaled, wanted, loss = split(
                    kernels,
                    kernels.folded(pair, before * work.shape[k]),
                    whole or 1.0,
                    budget if exchange else 0.0,
                    max_rank,
                )
                work.ranks[k + 1] = kernels.size(carry)[0]
                if work.ranks[k + 1] < wanted:
                    limited.add(k)
                error += math.sqrt(loss)
                spectra[k] = scaled
                work.cores[k] = kernels.folded(u, before)
                work.cores[k + 1] = carry
            centre = end
        return Truncation(
            train=TensorTrain(work.nested()),
            relative_error=error,
            tolerance=tolerance,
            norm=math.ldexp(whole, work.exponent),
            limited=() if tolerance is None else tuple(sorted(limited)),
            ranks_before=self.ranks,
            singular_values=tuple(spectra),
        )

    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def __repr__(self) -> str:
        """Return shape and ranks.

        References:
            [REF-OSELEDETS-2011]. No mathematical equation is evaluated.

        """
        return f"TensorTrain(shape={self.shape}, ranks={self.ranks})"


@dataclass(frozen=True, slots=True)
class Truncation:
    """A train with smaller ranks and what the reduction cost.

    Attributes:
        train: The new train.
        relative_error: Frobenius norm of the difference to the given table,
            divided by the norm of the table. It follows from the singular values
            that were dropped, not from an estimate. Rounding errors of the
            arithmetic, a few ``1e-16`` per core, come on top.
        tolerance: The relative error that was allowed, or ``None``.
        norm: Frobenius norm of the given table.
        limited: Bonds at which the rank limit dropped more than the tolerance
            allows. Bond ``k`` lies behind index ``k``.
        ranks_before: The ranks of the given train.
        singular_values: For every bond the singular values before the cut,
            relative to the norm.

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """

    train: TensorTrain
    relative_error: float
    tolerance: float | None
    norm: float
    limited: tuple[int, ...]
    ranks_before: tuple[int, ...]
    singular_values: tuple[Vector, ...] = field(repr=False)

    @property
    @_equation("EQ-TEN-TT-002")
    def met(self) -> bool:
        """Return whether the error is within the tolerance.

        Without a tolerance nothing was asked for, and the answer is true.

        References:
            [EQ-TEN-TT-002]. The error is compared with the tolerance.

        """
        return self.tolerance is None or self.relative_error <= self.tolerance

    @property
    @_equation("EQ-TEN-TT-002")
    def error(self) -> float:
        """Return the Frobenius norm of the difference to the given table.

        References:
            [EQ-TEN-TT-002]. The relative error times the norm.

        """
        return self.relative_error * self.norm

    @property
    @_equation("EQ-TEN-TT-001")
    def compression(self) -> float:
        """Return how many entries of the table one stored number stands for.

        References:
            [EQ-TEN-TT-001]. The number of entries by the number of stored numbers.

        """
        return math.prod(self.train.shape) / self.train.stored_numbers

    @property
    @_equation("EQ-TEN-TT-002")
    def gaps(self) -> tuple[float, ...]:
        """Return for every bond the relative gap at the cut.

        ``1 - s_(r+1) / s_r`` with the last value that was kept and the first one
        that was dropped; one if nothing was dropped there. At a gap of zero the
        result of a truncation is not unique, and it does not depend smoothly on the
        table.

        References:
            [EQ-TEN-TT-002]. Quotients of neighbouring singular values.

        """
        found = []
        for rank, values in zip(self.train.ranks, self.singular_values, strict=True):
            if rank < len(values) and values[rank - 1] > 0.0:
                found.append(1.0 - values[rank] / values[rank - 1])
            else:
                found.append(1.0)
        return tuple(found)


@_equation("EQ-TEN-TT-002")
@_source("REF-OSELEDETS-2011", where=None, relation="background")
def reduced(work: Working, tolerance: float | None, max_rank: int | None) -> Truncation:
    """Return the truncation of a train that is given in blocks.

    Products with large ranks are truncated without a detour over nested tuples.

    Raises:
        ValueError: If the tolerance is negative, or the rank below one.

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """
    _check(tolerance, max_rank)
    before = tuple(work.ranks[1:-1])
    work.orthogonal_rows()
    whole = math.ldexp(work.size(), work.exponent)
    error, limited, spectra = work.truncate(tolerance, max_rank)
    return Truncation(
        train=TensorTrain(work.nested()),
        relative_error=error,
        tolerance=tolerance,
        norm=whole,
        limited=() if tolerance is None else tuple(limited),
        ranks_before=before,
        singular_values=tuple(spectra),
    )


@_equation("EQ-TEN-TT-002")
def _check(tolerance: float | None, max_rank: int | None) -> None:
    """Refuse a tolerance or a rank that has no meaning.

    Raises:
        ValueError: If the tolerance is negative, or the rank below one.

    References:
        [EQ-TEN-TT-002]. No equation is evaluated.

    """
    if tolerance is not None and not tolerance >= 0.0:
        raise ValueError("tolerance must not be negative")
    if max_rank is not None:
        integer_at_least(max_rank, "max_rank")


@_equation("EQ-TEN-TT-002")
def _announced(found: Truncation) -> TensorTrain:
    """Return the train and warn if its tolerance was not met.

    Warns:
        TensorRankWarning: If the rank limit breaks the tolerance.

    References:
        [EQ-TEN-TT-002]. No equation is evaluated.

    """
    if not found.met:
        warnings.warn(
            f"the rank limit gives a relative error of {found.relative_error:.1e} "
            f"instead of {found.tolerance:.1e}; use truncated() to handle this, or "
            "tolerance=None if only the rank matters",
            TensorRankWarning,
            stacklevel=3,
        )
    return found.train


@_equation("EQ-TEN-TT-002")
@_source("REF-OSELEDETS-2011", where=None, relation="background")
def decomposed(
    array: Any,
    tolerance: float | None,
    max_rank: int | None,
    rng: random.Random | None = None,
) -> Truncation:
    """Return the train of a complete table with its error.

    Raises:
        ValueError: If the nesting is not regular or an option has no meaning.

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """
    _check(tolerance, max_rank)
    shape, flat = _flattened(array)
    work, whole, error, limited, spectra = split_array(
        active_kernels(), flat, shape, tolerance, max_rank, rng
    )
    return Truncation(
        train=TensorTrain(work.nested()),
        relative_error=error,
        tolerance=tolerance,
        norm=math.ldexp(whole, work.exponent),
        limited=() if tolerance is None else tuple(limited),
        ranks_before=_largest_ranks(shape),
        singular_values=tuple(spectra),
    )


@_equation("EQ-TEN-TT-001")
def _largest_ranks(shape: Sequence[int]) -> tuple[int, ...]:
    """Return the ranks that a train of this shape can have at most.

    References:
        [EQ-TEN-TT-001]. The smaller number of entries on the two sides of a bond.

    """
    return tuple(
        min(math.prod(shape[: k + 1]), math.prod(shape[k + 1 :]))
        for k in range(len(shape) - 1)
    )


@_equation("EQ-TEN-TT-002")
def _move_centre(work: Working, centre: int, target: int) -> None:
    """Move the core without orthogonality to another position.

    References:
        [EQ-TEN-TT-002]. QR factorizations; the table does not change.

    """
    kernels = work.kernels
    for k in range(centre, target):
        q, r = kernels.qr(kernels.folded(work.cores[k], work.ranks[k] * work.shape[k]))
        work.cores[k] = kernels.folded(q, work.ranks[k])
        work.ranks[k + 1] = kernels.size(q)[1]
        work.cores[k + 1] = kernels.product(r, work.cores[k + 1])
    for k in range(centre, target, -1):
        q, r = kernels.qr(kernels.turned(work.cores[k]))
        rows = work.ranks[k - 1] * work.shape[k - 1]
        carried = kernels.product(
            kernels.folded(work.cores[k - 1], rows), kernels.turned(r)
        )
        work.cores[k] = kernels.turned(q)
        work.ranks[k] = kernels.size(q)[1]
        work.cores[k - 1] = kernels.folded(carried, work.ranks[k - 1])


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
    if hasattr(array, "tolist"):
        array = array.tolist()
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
