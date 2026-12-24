"""Dense blocks for the algorithms on trains, in plain Python or with NumPy.

Every algorithm of this package works on small matrices. They are written once,
against the operations of :class:`Kernels`, and run on two implementations:
:class:`PythonKernels` keeps a matrix as one list of floats and is always there;
:class:`NumPyKernels` uses arrays. The second one is chosen only when the caller
has selected the NumPy backend of :mod:`uncertis.numerics.linalg.backend`, so the
library has no hidden dependency and no result changes because a package happens to
be installed.

Main entry points:
    ``active_kernels``: the implementation that belongs to the selected backend.

Assumptions:
    A core with the sizes ``(before, n, after)`` is held as a matrix with ``before``
    rows and ``n * after`` columns, the last index running fastest.

Common pitfalls:
    - Blocks of the two implementations must not be mixed.

References:
    [REF-GOLUB-VANLOAN-2013], [EQ-TEN-TT-001].

"""

from __future__ import annotations

import importlib
import math
import random
from collections.abc import Callable, Iterable, Sequence
from itertools import chain
from operator import mul
from typing import Any, Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.backend import NUMPY_BACKEND, get_backend
from uncertis.numerics.linalg.dense import symmetric_eigen
from uncertis.numerics.linalg.svd import singular_value_decomposition

__all__ = [
    "Block",
    "Dense",
    "Kernels",
    "NumPyKernels",
    "PythonKernels",
    "active_kernels",
    "exponent_of",
    "kernels_named",
]

# A matrix of the active implementation: ``Dense`` or a NumPy array.
Block = Any
Numbers = Sequence[float]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _plain_dot(a: Numbers, b: Numbers) -> float:
    """Return ``sum a_i b_i``.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    total: float = sum(map(mul, a, b))
    return total


# Python 3.12 has a faster inner product with extended precision.
_dot: Callable[[Numbers, Numbers], float] = getattr(math, "sumprod", _plain_dot)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def exponent_of(value: float) -> int:
    """Return ``e`` with ``2^(e-1) <= |value| < 2^e``, and 0 for zero.

    Raises:
        OverflowError: If the value is not finite.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    if not math.isfinite(value):
        raise OverflowError("the numbers of a tensor left the range of the floats")
    return math.frexp(value)[1] if value else 0


class Dense:
    """A matrix as one list of numbers, row after row.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    __slots__ = ("columns", "data", "rows")

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def __init__(self, data: list[float], rows: int) -> None:
        """Store the numbers and the sizes.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        self.data = data
        self.rows = rows
        self.columns = len(data) // rows


class Kernels(Protocol):
    """The operations that the algorithms on trains need.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    name: str
    # Local systems up to the first size are factorized as a whole; those up to the
    # second one only when an iteration fails.
    direct_size: int
    rescue_size: int

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def matrix(self, numbers: Iterable[float], rows: int) -> Block:
        """Return a matrix from its numbers, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def numbers(self, a: Block) -> list[float]:
        """Return the numbers of a matrix, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def size(self, a: Block) -> tuple[int, int]:
        """Return the numbers of rows and columns.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def zeros(self, rows: int, columns: int) -> Block:
        """Return a matrix of zeros.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def folded(self, a: Block, rows: int) -> Block:
        """Return the same numbers with another number of rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def turned(self, a: Block) -> Block:
        """Return the transposed matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_equation("EQ-TEN-TT-001")
    def mirrored(self, a: Block, before: int, after: int) -> Block:
        """Return a core ``(before, n, after)`` with its outer indices exchanged.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """

    @_equation("EQ-TEN-TT-003")
    def exchanged(self, a: Block, before: int, n: int, m: int, after: int) -> Block:
        """Return a block ``(before, n, m, after)`` as ``(before, m, n, after)``.

        References:
            [EQ-TEN-TT-003]. No equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def product(self, a: Block, b: Block) -> Block:
        """Return the product of two matrices.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def combined(self, a: Block, factor: float, b: Block) -> Block:
        """Return ``a + factor * b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def scaled(self, a: Block, factor: float) -> Block:
        """Return ``factor * a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def inner(self, a: Block, b: Block) -> float:
        """Return the sum of the products of all entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def largest(self, a: Block) -> float:
        """Return the largest absolute value.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def norm(self, a: Block) -> float:
        """Return the Frobenius norm; intermediate squares cannot overflow.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def widest(self, a: Block) -> float:
        """Return the largest sum of absolute values of a row or a column.

        The spectral norm is not larger.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def beside(self, a: Block, b: Block) -> Block:
        """Return the matrix ``[a, b]``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def above(self, a: Block, b: Block) -> Block:
        """Return the matrix with the rows of ``a`` and then those of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def first_rows(self, a: Block, count: int) -> Block:
        """Return the first rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def times_columns(self, a: Block, factors: Numbers) -> Block:
        """Return ``a`` with every column multiplied by its own factor.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def qr(self, a: Block) -> tuple[Block, Block]:
        """Return ``q, r`` with orthonormal columns in ``q``.

        The smaller one of the two sizes of ``a`` is the size of ``r``. The columns
        of ``q`` are orthonormal also when those of ``a`` are dependent.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def svd(self, a: Block) -> tuple[Block, list[float], Block]:
        """Return ``u, s, v'`` with descending singular values.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def eigh(self, a: Block) -> tuple[list[float], Block]:
        """Return eigenvalues and eigenvectors of a symmetric matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def divided(self, a: Block, b: Block) -> Block:
        """Return the quotients of the entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def rowwise(self, a: Block, b: Block) -> Block:
        """Return ``sum_m a[k][m, c] b[k][m]`` for every row ``k`` and every ``c``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def faces(self, a: Block, b: Block) -> Block:
        """Return the Kronecker product of every row of ``a`` with that of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def taken(self, a: Block, rows: Sequence[int]) -> Block:
        """Return the chosen rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def gaussian(self, rng: random.Random, rows: int, columns: int) -> Block:
        """Return a matrix of independent standard normal numbers.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solver(self, a: Block) -> Callable[[Block], Block]:
        """Return a function that solves one square system for every row.

        Row ``k`` of ``a`` holds the entries of the matrix of system ``k``. The
        function takes a matrix whose row ``k`` is its right-hand side.

        Raises:
            ZeroDivisionError: If a matrix is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def linked(self, a: Block, groups: Sequence[Sequence[int]] | None = None) -> Any:
        """Return a form of a matrix that is cheap to multiply from the left.

        Args:
            a: The matrix.
            groups: Sets of rows of equal size that have their entries in few common
                columns, for example the rows that belong to one cell of a grid.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def through(self, link: Any, a: Block) -> Block:
        """Return the product of a matrix from ``linked`` and ``a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _reflector(x: list[float]) -> list[float]:
    """Return the vector of the reflection that clears a column, or an empty list.

    Its square is two, so that the reflection is ``1 - x x'``.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    length = math.hypot(*x)
    if not length:
        return []
    x = [v / length for v in x]
    x[0] += math.copysign(1.0, x[0])
    size = math.sqrt(2.0 * abs(x[0]))
    return [v / size * math.sqrt(2.0) for v in x]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _reflect(x: list[float], column: list[float], start: int) -> None:
    """Apply a reflection to a column from an index on.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    tail = column[start:]
    s = _dot(x, tail)
    column[start:] = [t - s * v for t, v in zip(tail, x, strict=True)]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _basis(vectors: Sequence[list[float]], size: int) -> list[list[float]]:
    """Return the first columns of a product of reflections.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    basis = []
    for j in range(len(vectors)):
        column = [0.0] * size
        column[j] = 1.0
        for k in range(j, -1, -1):
            if vectors[k]:
                _reflect(vectors[k], column, k)
        basis.append(column)
    return basis


class PythonKernels:
    """Matrices as lists of floats.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    name = "python"
    direct_size = 120
    rescue_size = 500

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def matrix(self, numbers: Iterable[float], rows: int) -> Dense:
        """Return a matrix from its numbers, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(list(numbers), rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def numbers(self, a: Dense) -> list[float]:
        """Return the numbers of a matrix, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a.data

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def size(self, a: Dense) -> tuple[int, int]:
        """Return the numbers of rows and columns.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a.rows, a.columns

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def zeros(self, rows: int, columns: int) -> Dense:
        """Return a matrix of zeros.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense([0.0] * (rows * columns), rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def folded(self, a: Dense, rows: int) -> Dense:
        """Return the same numbers with another number of rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(a.data, rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def turned(self, a: Dense) -> Dense:
        """Return the transposed matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        if a.rows == 1 or a.columns == 1:
            return Dense(a.data, a.columns)
        parts = (a.data[c :: a.columns] for c in range(a.columns))
        return Dense(list(chain.from_iterable(parts)), a.columns)

    @_equation("EQ-TEN-TT-001")
    def mirrored(self, a: Dense, before: int, after: int) -> Dense:
        """Return a core ``(before, n, after)`` with its outer indices exchanged.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        step = len(a.data) // before
        starts = (i + c for c in range(after) for i in range(0, step, after))
        parts = (a.data[start::step] for start in starts)
        return Dense(list(chain.from_iterable(parts)), after)

    @_equation("EQ-TEN-TT-003")
    def exchanged(self, a: Dense, before: int, n: int, m: int, after: int) -> Dense:
        """Return a block ``(before, n, m, after)`` as ``(before, m, n, after)``.

        References:
            [EQ-TEN-TT-003]. No equation is evaluated.

        """
        step, width = m * after, n * m * after
        starts = (
            r + j * after + i * step
            for r in range(0, before * width, width)
            for j in range(m)
            for i in range(n)
        )
        parts = (a.data[start : start + after] for start in starts)
        return Dense(list(chain.from_iterable(parts)), before)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def product(self, a: Dense, b: Dense) -> Dense:
        """Return the product of two matrices.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        k = a.columns
        if k == 1:
            return Dense([x * y for x in a.data for y in b.data], a.rows)
        columns = [b.data[c :: b.columns] for c in range(b.columns)]
        rows = [a.data[r : r + k] for r in range(0, len(a.data), k)]
        return Dense([_dot(row, column) for row in rows for column in columns], a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def combined(self, a: Dense, factor: float, b: Dense) -> Dense:
        """Return ``a + factor * b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(
            [x + factor * y for x, y in zip(a.data, b.data, strict=True)], a.rows
        )

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def scaled(self, a: Dense, factor: float) -> Dense:
        """Return ``factor * a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense([factor * x for x in a.data], a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def inner(self, a: Dense, b: Dense) -> float:
        """Return the sum of the products of all entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return _dot(a.data, b.data)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def largest(self, a: Dense) -> float:
        """Return the largest absolute value.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        top, low = max(a.data), min(a.data)
        # A comparison with NaN is false, so the sum is what shows it.
        return math.nan if math.isnan(sum(a.data)) else max(top, -low)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def norm(self, a: Dense) -> float:
        """Return the Frobenius norm; intermediate squares cannot overflow.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return math.hypot(*a.data)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def widest(self, a: Dense) -> float:
        """Return the largest sum of absolute values of a row or a column.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        n, data = a.columns, [abs(v) for v in a.data]
        rows = max(math.fsum(data[r : r + n]) for r in range(0, len(data), n))
        return max(rows, *(math.fsum(data[c::n]) for c in range(n)))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def beside(self, a: Dense, b: Dense) -> Dense:
        """Return the matrix ``[a, b]``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        data: list[float] = []
        for r in range(a.rows):
            data += a.data[r * a.columns : (r + 1) * a.columns]
            data += b.data[r * b.columns : (r + 1) * b.columns]
        return Dense(data, a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def above(self, a: Dense, b: Dense) -> Dense:
        """Return the matrix with the rows of ``a`` and then those of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(a.data + b.data, a.rows + b.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def first_rows(self, a: Dense, count: int) -> Dense:
        """Return the first rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(a.data[: count * a.columns], count)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def times_columns(self, a: Dense, factors: Numbers) -> Dense:
        """Return ``a`` with every column multiplied by its own factor.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense(list(map(mul, a.data, list(factors) * a.rows)), a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def qr(self, a: Dense) -> tuple[Dense, Dense]:
        """Return ``q, r`` with orthonormal columns in ``q``.

        Householder reflections, applied to columns. Very small and very large
        matrices are scaled first: what is left of dependent columns would
        otherwise be a subnormal number without enough digits for a direction.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        shift = exponent_of(self.largest(a))
        if abs(shift) > 200:
            q, r = self.qr(Dense([math.ldexp(v, -shift) for v in a.data], a.rows))
            return q, Dense([math.ldexp(v, shift) for v in r.data], r.rows)
        m, n = a.rows, a.columns
        count = min(m, n)
        work = [a.data[c::n] for c in range(n)]
        vectors: list[list[float]] = []
        for k in range(count):
            x = _reflector(work[k][k:])
            if x:
                for column in work[k:]:
                    _reflect(x, column, k)
            vectors.append(x)
        upper = [work[c][r] if r <= c else 0.0 for r in range(count) for c in range(n)]
        basis = _basis(vectors, m)
        rows = list(chain.from_iterable(zip(*basis, strict=True)))
        return Dense(rows, m), Dense(upper, count)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    @_source("REF-DRMAC-VESELIC-2008", where=None, relation="background")
    def svd(self, a: Dense) -> tuple[Dense, list[float], Dense]:
        """Return ``u, s, v'`` with descending singular values.

        A QR factorization with exchanges of columns comes first. What it leaves out
        is below the rounding errors, so that singular values of this size can be
        missing. The Jacobi method then needs few passes.

        References:
            [REF-GOLUB-VANLOAN-2013], [REF-DRMAC-VESELIC-2008]. No numbered equation
            is evaluated.

        """
        if a.rows < a.columns:
            v, values, u = self.svd(self.turned(a))
            return self.turned(u), values, self.turned(v)
        q, r = self._pivoted(a)
        n, count = r.columns, r.rows
        # a = q r and r' = u s v', so that a = (q v) s u'.
        found = singular_value_decomposition(
            tuple(tuple(r.data[c::n]) for c in range(n))
        )
        middle = Dense(list(chain.from_iterable(found.v)), count)
        right = Dense(list(chain.from_iterable(zip(*found.u, strict=True))), count)
        return self.product(q, middle), list(found.singular_values), right

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _pivoted(self, a: Dense) -> tuple[Dense, Dense]:
        """Return ``q, r`` with orthonormal columns in ``q``, as few as are needed.

        The longest column that is left is eliminated next, until all of them together
        are shorter than the rounding error of the matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        shift = exponent_of(self.largest(a))
        if abs(shift) > 200:
            q, r = self._pivoted(self.scaled(a, math.ldexp(1.0, -shift)))
            return q, self.scaled(r, math.ldexp(1.0, shift))
        m, n = a.rows, a.columns
        work = [a.data[c::n] for c in range(n)]
        order = list(range(n))
        limit = 2.0**-51 * math.hypot(*a.data)
        vectors: list[list[float]] = []
        for k in range(min(m, n)):
            lengths = [math.hypot(*column[k:]) for column in work[k:]]
            if k and math.hypot(*lengths) <= limit:
                break
            best = k + lengths.index(max(lengths))
            work[k], work[best] = work[best], work[k]
            order[k], order[best] = order[best], order[k]
            x = _reflector(work[k][k:])
            if x:
                for column in work[k:]:
                    _reflect(x, column, k)
            vectors.append(x)
        count = len(vectors)
        upper = [[0.0] * n for _ in range(count)]
        for place, (c, column) in enumerate(zip(order, work, strict=True)):
            for k in range(min(count, place + 1)):
                upper[k][c] = column[k]
        basis = _basis(vectors, m)
        return (
            Dense(list(chain.from_iterable(zip(*basis, strict=True))), m),
            Dense(list(chain.from_iterable(upper)), count),
        )

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def eigh(self, a: Dense) -> tuple[list[float], Dense]:
        """Return eigenvalues and eigenvectors of a symmetric matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        n, d = a.rows, a.data
        values, vectors = symmetric_eigen(
            tuple(
                tuple(0.5 * (d[i * n + j] + d[j * n + i]) for j in range(n))
                for i in range(n)
            )
        )
        return list(values), Dense(list(chain.from_iterable(vectors)), n)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def divided(self, a: Dense, b: Dense) -> Dense:
        """Return the quotients of the entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense([x / y for x, y in zip(a.data, b.data, strict=True)], a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def rowwise(self, a: Dense, b: Dense) -> Dense:
        """Return ``sum_m a[k][m, c] b[k][m]`` for every row ``k`` and every ``c``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        step, count = a.columns, b.columns
        width = step // count
        data = []
        for k in range(a.rows):
            row = a.data[k * step : (k + 1) * step]
            factors = b.data[k * count : (k + 1) * count]
            data += [_dot(row[c::width], factors) for c in range(width)]
        return Dense(data, a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def faces(self, a: Dense, b: Dense) -> Dense:
        """Return the Kronecker product of every row of ``a`` with that of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        m, n = a.columns, b.columns
        data: list[float] = []
        for k in range(a.rows):
            other = b.data[k * n : (k + 1) * n]
            data += [x * y for x in a.data[k * m : (k + 1) * m] for y in other]
        return Dense(data, a.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def taken(self, a: Dense, rows: Sequence[int]) -> Dense:
        """Return the chosen rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        n = a.columns
        parts = (a.data[r * n : (r + 1) * n] for r in rows)
        return Dense(list(chain.from_iterable(parts)), len(rows))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def gaussian(self, rng: random.Random, rows: int, columns: int) -> Dense:
        """Return a matrix of independent standard normal numbers.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return Dense([rng.gauss(0.0, 1.0) for _ in range(rows * columns)], rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solver(self, a: Dense) -> Callable[[Dense], Dense]:
        """Return a function that solves one square system for every row.

        Gaussian elimination with row exchanges.

        Raises:
            ZeroDivisionError: If a matrix is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        step = a.columns
        size = math.isqrt(step)
        factors = [
            _factorized(Dense(a.data[k * step : (k + 1) * step], size))
            for k in range(a.rows)
        ]

        @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
        def solve(b: Dense) -> Dense:
            """Return the solutions of all systems.

            References:
                [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

            """
            n = b.columns
            data: list[float] = []
            for k, (order, lower, upper) in enumerate(factors):
                row = b.data[k * n : (k + 1) * n]
                x: list[float] = []
                for i, line in zip(order, lower, strict=True):
                    x.append(row[i] - _dot(line, x))
                y: list[float] = []
                for value, (pivot, line) in zip(
                    reversed(x), reversed(upper), strict=True
                ):
                    y.append((value - _dot(line, y)) / pivot)
                data += reversed(y)
            return Dense(data, b.rows)

        return solve

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def linked(
        self, a: Dense, groups: Sequence[Sequence[int]] | None = None
    ) -> tuple[int, list[list[tuple[int, float]]]]:
        """Return the entries of every row that are not zero.

        The cores of differential operators consist of zeros for the most part.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        n = a.columns
        rows = [a.data[r : r + n] for r in range(0, len(a.data), n)]
        return n, [[(c, v) for c, v in enumerate(row) if v] for row in rows]

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def through(
        self, link: tuple[int, list[list[tuple[int, float]]]], a: Dense
    ) -> Dense:
        """Return the product of a matrix from ``linked`` and ``a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        n = a.columns
        rows = [a.data[r : r + n] for r in range(0, len(a.data), n)]
        data: list[float] = []
        for terms in link[1]:
            if not terms:
                data += [0.0] * n
            elif len(terms) == 1:
                ((c, v),) = terms
                data += rows[c] if v == 1.0 else [v * x for x in rows[c]]
            elif len(terms) == 2:
                (c, v), (e, w) = terms
                data += [v * x + w * y for x, y in zip(rows[c], rows[e], strict=True)]
            elif len(terms) == 3:
                (c, v), (e, w), (g, u) = terms
                data += [
                    v * x + w * y + u * z
                    for x, y, z in zip(rows[c], rows[e], rows[g], strict=True)
                ]
            else:
                factors = [v for _, v in terms]
                chosen = [rows[c] for c, _ in terms]
                data += [_dot(factors, line) for line in zip(*chosen, strict=True)]
        return Dense(data, len(link[1]))


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _factorized(
    block: Dense,
) -> tuple[list[int], list[list[float]], list[tuple[float, list[float]]]]:
    """Return the triangular factors of a square matrix with row exchanges.

    The rows of the upper factor are stored without their pivot and in reversed
    order, which is the order of the back substitution.

    Raises:
        ZeroDivisionError: If the matrix is singular.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    n = block.rows
    rows = [block.data[r * n : (r + 1) * n] for r in range(n)]
    lower: list[list[float]] = [[] for _ in range(n)]
    order = list(range(n))
    upper: list[tuple[float, list[float]]] = []
    for k in range(n):
        best = max(range(k, n), key=lambda r: abs(rows[r][k]))
        rows[k], rows[best] = rows[best], rows[k]
        lower[k], lower[best] = lower[best], lower[k]
        order[k], order[best] = order[best], order[k]
        pivot, line = rows[k][k], rows[k][k + 1 :]
        if not pivot or not math.isfinite(pivot):
            raise ZeroDivisionError("a local system is singular")
        upper.append((pivot, line[::-1]))
        for r in range(k + 1, n):
            row = rows[r]
            if row[k]:
                f = row[k] / pivot
                row[k + 1 :] = [
                    x - f * y for x, y in zip(row[k + 1 :], line, strict=True)
                ]
                lower[r].append(f)
            else:
                lower[r].append(0.0)
    return order, lower, upper


class _Blocks:
    """The blocks of a matrix that are not zero, for sets of rows.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    __slots__ = ("blocks", "columns", "lines")

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def __init__(self, blocks: Any, columns: Any, lines: Any) -> None:
        """Store the blocks, their columns and their rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        self.blocks, self.columns, self.lines = blocks, columns, lines


class NumPyKernels:
    """Matrices as NumPy arrays.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    name = "numpy"
    direct_size = 600
    rescue_size = 2500

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def __init__(self) -> None:
        """Load NumPy.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        self._np = importlib.import_module("numpy")

    @property
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def module(self) -> Any:
        """Return the NumPy module.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return self._np

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def matrix(self, numbers: Iterable[float], rows: int) -> Block:
        """Return a matrix from its numbers, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return self._np.array(list(numbers), dtype=float).reshape(rows, -1)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def numbers(self, a: Block) -> list[float]:
        """Return the numbers of a matrix, row after row.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        found: list[float] = a.ravel().tolist()
        return found

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def size(self, a: Block) -> tuple[int, int]:
        """Return the numbers of rows and columns.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return int(a.shape[0]), int(a.shape[1])

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def zeros(self, rows: int, columns: int) -> Block:
        """Return a matrix of zeros.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return self._np.zeros((rows, columns))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def folded(self, a: Block, rows: int) -> Block:
        """Return the same numbers with another number of rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a.reshape(rows, -1)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def turned(self, a: Block) -> Block:
        """Return the transposed matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a.T

    @_equation("EQ-TEN-TT-001")
    def mirrored(self, a: Block, before: int, after: int) -> Block:
        """Return a core ``(before, n, after)`` with its outer indices exchanged.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        return a.reshape(before, -1, after).transpose(2, 1, 0).reshape(after, -1)

    @_equation("EQ-TEN-TT-003")
    def exchanged(self, a: Block, before: int, n: int, m: int, after: int) -> Block:
        """Return a block ``(before, n, m, after)`` as ``(before, m, n, after)``.

        References:
            [EQ-TEN-TT-003]. No equation is evaluated.

        """
        return a.reshape(before, n, m, after).swapaxes(1, 2).reshape(before, -1)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def product(self, a: Block, b: Block) -> Block:
        """Return the product of two matrices.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a @ b

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def combined(self, a: Block, factor: float, b: Block) -> Block:
        """Return ``a + factor * b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a + factor * b

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def scaled(self, a: Block, factor: float) -> Block:
        """Return ``factor * a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return factor * a

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def inner(self, a: Block, b: Block) -> float:
        """Return the sum of the products of all entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return float(self._np.vdot(a, b))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def largest(self, a: Block) -> float:
        """Return the largest absolute value.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return float(self._np.abs(a).max())

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def norm(self, a: Block) -> float:
        """Return the Frobenius norm; intermediate squares cannot overflow.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        shift = exponent_of(self.largest(a))
        return math.ldexp(float(self._np.linalg.norm(self._np.ldexp(a, -shift))), shift)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def widest(self, a: Block) -> float:
        """Return the largest sum of absolute values of a row or a column.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        sizes = self._np.abs(a)
        return float(max(sizes.sum(axis=0).max(), sizes.sum(axis=1).max()))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def beside(self, a: Block, b: Block) -> Block:
        """Return the matrix ``[a, b]``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return self._np.hstack((a, b))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def above(self, a: Block, b: Block) -> Block:
        """Return the matrix with the rows of ``a`` and then those of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return self._np.vstack((a, b))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def first_rows(self, a: Block, count: int) -> Block:
        """Return the first rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a[:count]

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def times_columns(self, a: Block, factors: Numbers) -> Block:
        """Return ``a`` with every column multiplied by its own factor.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a * self._np.array(factors)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def qr(self, a: Block) -> tuple[Block, Block]:
        """Return ``q, r`` with orthonormal columns in ``q``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        q, r = self._np.linalg.qr(a)
        return q, r

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def svd(self, a: Block) -> tuple[Block, list[float], Block]:
        """Return ``u, s, v'`` with descending singular values.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        try:
            u, s, v = self._np.linalg.svd(a, full_matrices=False)
        except self._np.linalg.LinAlgError:
            # The divide-and-conquer method can fail; the Jacobi method does not.
            plain = PythonKernels()
            left, values, right = plain.svd(plain.matrix(self.numbers(a), a.shape[0]))
            return (
                self.matrix(left.data, left.rows),
                values,
                self.matrix(right.data, right.rows),
            )
        return u, s.tolist(), v

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def eigh(self, a: Block) -> tuple[list[float], Block]:
        """Return eigenvalues and eigenvectors of a symmetric matrix.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        values, vectors = self._np.linalg.eigh(0.5 * (a + a.T))
        return values.tolist(), vectors

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def divided(self, a: Block, b: Block) -> Block:
        """Return the quotients of the entries.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a / b

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def rowwise(self, a: Block, b: Block) -> Block:
        """Return ``sum_m a[k][m, c] b[k][m]`` for every row ``k`` and every ``c``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        rows, count = b.shape
        return self._np.einsum("kmc,km->kc", a.reshape(rows, count, -1), b)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def faces(self, a: Block, b: Block) -> Block:
        """Return the Kronecker product of every row of ``a`` with that of ``b``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def taken(self, a: Block, rows: Sequence[int]) -> Block:
        """Return the chosen rows.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return a[list(rows)]

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def gaussian(self, rng: random.Random, rows: int, columns: int) -> Block:
        """Return a matrix of independent standard normal numbers.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        stream = self._np.random.default_rng(rng.getrandbits(64))
        return stream.standard_normal((rows, columns))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solver(self, a: Block) -> Callable[[Block], Block]:
        """Return a function that solves one square system for every row.

        Raises:
            ZeroDivisionError: If a matrix is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        np = self._np
        try:
            size = math.isqrt(a.shape[1])
            inverses = np.linalg.inv(a.reshape(-1, size, size))
        except np.linalg.LinAlgError as error:
            raise ZeroDivisionError("a local system is singular") from error
        if not np.isfinite(inverses).all():
            raise ZeroDivisionError("a local system is singular")

        @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
        def solve(b: Block) -> Block:
            """Return the solutions of all systems.

            References:
                [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

            """
            return np.einsum("kij,kj->ki", inverses, b)

        return solve

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def linked(self, a: Block, groups: Sequence[Sequence[int]] | None = None) -> Any:
        """Return the matrix, or its blocks that are not zero if they are few.

        The core of a differential operator joins every cell with few others. The rows
        of a cell then need a small part of the columns only.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        np = self._np
        if groups is None or a.size < 40_000:
            return a
        lines = np.asarray(groups)
        needed = np.any(a[lines] != 0.0, axis=1)
        width = max(1, int(needed.sum(axis=1).max()))
        if 4 * width > a.shape[1]:
            return a
        # The needed columns first; the others fill up to a common number.
        order = np.argsort(~needed, axis=1, kind="stable")[:, :width]
        blocks = np.take_along_axis(a[lines], order[:, None, :], axis=2)
        return _Blocks(blocks, order, lines)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def through(self, link: Any, a: Block) -> Block:
        """Return the product of a matrix from ``linked`` and ``a``.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        if not isinstance(link, _Blocks):
            return link @ a
        found = self._np.empty((link.lines.size, a.shape[1]))
        found[link.lines] = link.blocks @ a[link.columns]
        return found


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def kernels_named(name: str) -> Kernels:
    """Return the kernels with the name ``"python"`` or ``"numpy"``.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    return NumPyKernels() if name == NumPyKernels.name else PythonKernels()


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def active_kernels() -> Kernels:
    """Return the kernels of the selected dense backend.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    return kernels_named("numpy" if get_backend().name == NUMPY_BACKEND else "python")
