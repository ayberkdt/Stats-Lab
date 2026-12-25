"""Matrices in train form: linear maps between tables with many indices.

A linear map between tables with ``d`` indices of length ``n`` is a matrix with
``n^d`` rows and columns. Differential operators, transition matrices of coupled
systems and covariance operators have a simple structure in it: a few terms, each of
which is a product of small matrices, one per index. :class:`TensorMatrix` holds such
a map as a train whose cores have two indices, one for the row and one for the
column ([EQ-TEN-MPO-001]). Products, sums, traces and norms follow from the cores.
The large matrix is never formed.

Main entry points:
    ``TensorMatrix.kronecker_sum``: the matrix ``A_1 + ... + A_d`` in which every part
        acts on its own index, for example a Laplace operator.
    ``TensorMatrix.kronecker_product``: one small matrix for every index.
    ``TensorMatrix.diagonal``: multiplication with a table.
    ``TensorMatrix.norm_bounds``: bounds of the spectral norm.

Assumptions:
    The entries are real.

Common pitfalls:
    - Products multiply the ranks. Round the result before the next product.
    - ``truncated`` measures its error in the Frobenius norm. This is also a bound of
      the spectral norm of the difference, often a much too large one.

References:
    [EQ-TEN-MPO-001], [EQ-TEN-MPO-002], [REF-OSELEDETS-2011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.linalg.operators import OperatorBase
from uncertis.numerics.tensor._acting import (
    Acting,
    MatrixCore,
    extended,
    summed_core,
)
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor._norms import best_product, product_bound
from uncertis.numerics.tensor._sweeps import Vector, Working, balanced
from uncertis.numerics.tensor.train import (
    TensorTrain,
    Truncation,
    _announced,
    _row_times,
    reduced,
)

__all__ = ["TensorMatrix", "TensorMatrixOperator"]

Rows = Sequence[Sequence[float]]


class TensorMatrix:
    """A matrix whose rows and columns are numbered by several indices.

    Args:
        cores: ``cores[k][i][j]`` is the matrix of core ``k`` for row ``i`` and
            column ``j``. The first cores have one row, the last ones one column.

    References:
        [EQ-TEN-MPO-001], [REF-OSELEDETS-2011].

    """

    __slots__ = ("_acting", "cores")

    @_equation("EQ-TEN-MPO-001")
    def __init__(self, cores: Sequence[Sequence[Sequence[Rows]]]) -> None:
        """Check and store the cores.

        Raises:
            ValueError: If the sizes do not fit.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        stored: list[MatrixCore] = []
        before = 1
        for core in cores:
            lines = tuple(
                tuple(tuple(tuple(map(float, row)) for row in m) for m in line)
                for line in core
            )
            if not lines or not lines[0] or len(lines[0][0]) != before:
                raise ValueError("the sizes of neighbouring cores do not fit")
            columns, after = len(lines[0]), len(lines[0][0][0])
            for line in lines:
                if len(line) != columns or any(
                    len(m) != before or any(len(row) != after for row in m)
                    for m in line
                ):
                    raise ValueError("the matrices of a core must have one size")
            stored.append(lines)
            before = after
        if not stored or before != 1:
            raise ValueError("the last core must have one column")
        self.cores: tuple[MatrixCore, ...] = tuple(stored)
        self._acting: dict[str, Acting] = {}

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def identity(cls, sizes: Sequence[int]) -> TensorMatrix:
        """Return the identity for tables of a shape.

        Raises:
            ValueError: If a size is not positive.

        References:
            [EQ-TEN-MPO-001]. All ranks are one.

        """
        if not sizes or min(sizes) < 1:
            raise ValueError("every index needs a positive length")
        return cls.kronecker_product([_identity(n) for n in sizes])

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def kronecker_product(cls, matrices: Sequence[Rows]) -> TensorMatrix:
        """Return the matrix ``A_1 x A_2 x ... x A_d``, one small one per index.

        References:
            [EQ-TEN-MPO-001]. All ranks are one.

        """
        return cls([[[[[v]] for v in row] for row in m] for m in matrices])

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def kronecker_sum(
        cls, matrices: Sequence[Rows], masses: Sequence[Rows] | None = None
    ) -> TensorMatrix:
        """Return the sum of matrices that act on one index each.

        Args:
            matrices: One square matrix per index.
            masses: The matrices that stand at the other indices. Without them the
                identity is used.

        Returns:
            ``A_1 x M_2 x ... x M_d + M_1 x A_2 x ... x M_d + ...`` with ranks of
            two. A Laplace operator on a box has this form.

        Raises:
            ValueError: If the sizes do not fit.

        References:
            [EQ-TEN-MPO-001]. The cores are ``[[M, 0], [A, M]]``.

        """
        d = len(matrices)
        others = [_identity(len(a)) for a in matrices] if masses is None else masses
        if len(others) != d or d < 1:
            raise ValueError("one mass matrix per index is needed")
        for a, m in zip(matrices, others, strict=True):
            if len(a) != len(m) or any(
                len(p) != len(q) for p, q in zip(a, m, strict=True)
            ):
                raise ValueError("a matrix and its mass matrix differ in size")
        if d == 1:
            return cls.kronecker_product(matrices)
        cores: list[list[list[list[list[float]]]]] = []
        for k, (a, m) in enumerate(zip(matrices, others, strict=True)):
            core = []
            for row, line in zip(a, m, strict=True):
                parts = []
                for v, w in zip(row, line, strict=True):
                    if k == 0:
                        parts.append([[v, w]])
                    elif k == d - 1:
                        parts.append([[w], [v]])
                    else:
                        parts.append([[w, 0.0], [v, w]])
                core.append(parts)
            cores.append(core)
        return cls(cores)

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def sum_of_products(
        cls, terms: Sequence[Sequence[Rows | None]], sizes: Sequence[int]
    ) -> TensorMatrix:
        """Return a sum of Kronecker products.

        Args:
            terms: For every term one matrix per index. ``None`` stands for the
                identity.
            sizes: Length of every index, used for the identities.

        Returns:
            The matrix. Its ranks are the number of terms; ``round`` removes what
            the terms have in common.

        Raises:
            ValueError: If there is no term or the sizes do not fit.

        References:
            [EQ-TEN-MPO-001]. The matrices of the terms form diagonals.

        """
        for size in sizes:
            integer_at_least(size, "sizes")
        if not terms or any(len(term) != len(sizes) for term in terms):
            raise ValueError("every term needs one matrix per index")
        found: TensorMatrix | None = None
        for term in terms:
            part = cls.kronecker_product(
                [
                    _identity(n) if m is None else m
                    for m, n in zip(term, sizes, strict=True)
                ]
            )
            found = part if found is None else found + part
        if found is None:  # pragma: no cover - excluded above
            raise ValueError("a sum needs a term")
        return found

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def diagonal(cls, table: TensorTrain) -> TensorMatrix:
        """Return the matrix that multiplies entry by entry with a table.

        References:
            [EQ-TEN-MPO-001]. The ranks are those of the table.

        """
        cores = []
        for core in table.cores:
            empty = [[0.0] * len(core[0][0]) for _ in core[0]]
            cores.append(
                [
                    [m if i == j else empty for j in range(len(core))]
                    for i, m in enumerate(core)
                ]
            )
        return cls(cores)

    @classmethod
    @_equation("EQ-TEN-MPO-001")
    def from_train(cls, train: TensorTrain, columns: Sequence[int]) -> TensorMatrix:
        """Return the matrix whose entries are listed in a train.

        Args:
            train: Index ``k`` counts the pairs of row and column of core ``k``,
                the column running fastest.
            columns: Number of columns of every core.

        Raises:
            ValueError: If the lengths do not fit.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        if len(columns) != len(train.cores) or any(
            c < 1 or n % c for n, c in zip(train.shape, columns, strict=True)
        ):
            raise ValueError("the numbers of columns do not divide the lengths")
        return cls(
            [
                [core[i : i + c] for i in range(0, len(core), c)]
                for core, c in zip(train.cores, columns, strict=True)
            ]
        )

    @classmethod
    @_equation("EQ-TEN-TT-002")
    @_equation("EQ-TEN-MPO-001")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def from_matrix(
        cls,
        matrix: Rows,
        row_shape: Sequence[int],
        column_shape: Sequence[int],
        *,
        tolerance: float | None = 1e-12,
        max_rank: int | None = None,
    ) -> TensorMatrix:
        """Decompose a complete matrix.

        Args:
            matrix: The rows. The last index of rows and columns runs fastest.
            row_shape: Lengths of the row indices.
            column_shape: Lengths of the column indices.
            tolerance: Largest error relative to the Frobenius norm, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The matrix in train form.

        Raises:
            ValueError: If the sizes do not fit.

        Warns:
            TensorRankWarning: If the rank limit breaks the tolerance.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-MPO-001], [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        rows, columns = math.prod(row_shape), math.prod(column_shape)
        if len(row_shape) != len(column_shape) or not row_shape:
            raise ValueError("rows and columns need the same number of indices")
        if len(matrix) != rows or any(len(row) != columns for row in matrix):
            raise ValueError("the size of the matrix does not fit the shapes")

        @_equation("EQ-TEN-MPO-001")
        def entries(k: int, row: int, column: int) -> Any:
            """Return the entries behind the first indices as nested lists.

            References:
                [EQ-TEN-MPO-001]. No equation is evaluated.

            """
            if k == len(row_shape):
                return float(matrix[row][column])
            return [
                entries(k + 1, row * row_shape[k] + i, column * column_shape[k] + j)
                for i in range(row_shape[k])
                for j in range(column_shape[k])
            ]

        train = TensorTrain.from_array(
            entries(0, 0, 0), tolerance=tolerance, max_rank=max_rank
        )
        return cls.from_train(train, column_shape)

    @property
    @_equation("EQ-TEN-MPO-001")
    def row_shape(self) -> tuple[int, ...]:
        """Return the lengths of the row indices.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        return tuple(map(len, self.cores))

    @property
    @_equation("EQ-TEN-MPO-001")
    def column_shape(self) -> tuple[int, ...]:
        """Return the lengths of the column indices.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        return tuple(len(core[0]) for core in self.cores)

    @property
    @_equation("EQ-TEN-MPO-001")
    def ranks(self) -> tuple[int, ...]:
        """Return the sizes between neighbouring cores.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        return tuple(len(core[0][0][0]) for core in self.cores[:-1])

    @property
    @_equation("EQ-TEN-MPO-001")
    def stored_numbers(self) -> int:
        """Return the number of stored entries, zeros included.

        References:
            [EQ-TEN-MPO-001]. The sizes of all matrices are added.

        """
        return self.as_train().stored_numbers

    @_equation("EQ-TEN-MPO-001")
    def as_train(self) -> TensorTrain:
        """Return the entries as a train; see :meth:`from_train`.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        return TensorTrain([[m for line in core for m in line] for core in self.cores])

    @_equation("EQ-TEN-MPO-001")
    def acting(self) -> Acting:
        """Return the matrix in the form that the active kernels multiply fastest.

        The form is kept, so that repeated products do not build it again.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        kernels = active_kernels()
        if kernels.name not in self._acting:
            self._acting[kernels.name] = Acting(kernels, self.cores)
        return self._acting[kernels.name]

    @_equation("EQ-TEN-MPO-001")
    def __matmul__(self, other: Any) -> Any:
        """Return the product with a table or with another matrix.

        Args:
            other: A :class:`~uncertis.numerics.tensor.TensorTrain` or a
                :class:`TensorMatrix`.

        Returns:
            An object of the same type. The ranks are multiplied.

        Raises:
            ValueError: If the shapes do not fit.

        References:
            [EQ-TEN-MPO-001]. The cores are summed over the common index.

        """
        if isinstance(other, TensorTrain):
            return TensorTrain(self._applied(other).nested())
        if isinstance(other, TensorMatrix):
            if other.row_shape != self.column_shape:
                raise ValueError("the shapes of the matrices do not fit")
            acting = self.acting()
            x = Working.of(acting.kernels, other.as_train().cores)
            product = acting.applied(x, other.column_shape)
            return TensorMatrix.from_train(
                TensorTrain(product.nested()), other.column_shape
            )
        return NotImplemented

    @_equation("EQ-TEN-MPO-001")
    @_equation("EQ-TEN-TT-002")
    def apply(
        self,
        table: TensorTrain,
        tolerance: float | None = 1e-10,
        max_rank: int | None = None,
    ) -> Truncation:
        """Return the truncated product with a table and its error.

        Args:
            table: The table ``x``.
            tolerance: Largest error relative to the norm of the product, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The report with ``A x`` as its train. This is faster than a product
            followed by ``truncated`` when the ranks are large.

        Raises:
            ValueError: If the shapes do not fit.

        Equation:
            [EQ-TEN-MPO-001].

        References:
            [EQ-TEN-MPO-001], [EQ-TEN-TT-002].

        """
        return reduced(self._applied(table), tolerance, max_rank)

    @_equation("EQ-TEN-MPO-001")
    def _applied(self, table: TensorTrain) -> Working:
        """Return the product with a table in blocks.

        Raises:
            ValueError: If the shapes do not fit.

        References:
            [EQ-TEN-MPO-001].

        """
        if table.shape != self.column_shape:
            raise ValueError("the shapes of matrix and table do not fit")
        acting = self.acting()
        return acting.applied(Working.of(acting.kernels, table.cores))

    @_equation("EQ-TEN-MPO-001")
    def transposed(self) -> TensorMatrix:
        """Return the transposed matrix.

        References:
            [EQ-TEN-MPO-001]. The two indices of every core are exchanged.

        """
        return TensorMatrix([list(zip(*core, strict=True)) for core in self.cores])

    @_equation("EQ-TEN-MPO-001")
    def __add__(self, other: object) -> TensorMatrix:
        """Return the sum; the ranks are added.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-TEN-MPO-001]. The matrices form blocks on the diagonal.

        """
        if not isinstance(other, TensorMatrix):
            return NotImplemented
        if (self.row_shape, self.column_shape) != (other.row_shape, other.column_shape):
            raise ValueError("the matrices have different shapes")
        return TensorMatrix.from_train(
            self.as_train() + other.as_train(), self.column_shape
        )

    @_equation("EQ-TEN-MPO-001")
    def __sub__(self, other: object) -> TensorMatrix:
        """Return the difference.

        References:
            [EQ-TEN-MPO-001]. The second matrix is multiplied by minus one.

        """
        if not isinstance(other, TensorMatrix):
            return NotImplemented
        return self + other.scaled(-1.0)

    @_equation("EQ-TEN-MPO-001")
    def scaled(self, factor: float) -> TensorMatrix:
        """Return the matrix multiplied by a number.

        References:
            [EQ-TEN-MPO-001]. The first core takes the factor.

        """
        return TensorMatrix.from_train(
            self.as_train().scaled(factor), self.column_shape
        )

    @_equation("EQ-TEN-MPO-001")
    def kronecker(self, other: TensorMatrix) -> TensorMatrix:
        """Return the Kronecker product with the indices of ``other`` at the end.

        References:
            [EQ-TEN-MPO-001]. The cores follow each other.

        """
        return TensorMatrix([*self.cores, *other.cores])

    @_equation("EQ-TEN-MPO-001")
    def trace(self) -> float:
        """Return the sum of the entries on the diagonal.

        Raises:
            ValueError: If a core is not square.

        References:
            [EQ-TEN-MPO-001]. Every core is summed over equal indices.

        """
        if self.row_shape != self.column_shape:
            raise ValueError("a trace needs square cores")
        return self.as_train().contracted(
            [
                [float(i == j) for i in range(n) for j in range(n)]
                for n in self.row_shape
            ]
        )

    @_equation("EQ-TEN-MPO-001")
    def diagonal_entries(self) -> TensorTrain:
        """Return the diagonal of the matrix as a table.

        Raises:
            ValueError: If a core is not square.

        References:
            [EQ-TEN-MPO-001]. Only the entries with equal indices are kept.

        """
        if self.row_shape != self.column_shape:
            raise ValueError("a diagonal needs square cores")
        return TensorTrain([[line[i] for i, line in enumerate(c)] for c in self.cores])

    @_equation("EQ-TEN-MPO-001")
    def inner(self, other: TensorMatrix) -> float:
        """Return the sum of the products of all entries, ``trace(A'B)``.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-TEN-MPO-001]. The scalar product of two trains.

        """
        if (self.row_shape, self.column_shape) != (other.row_shape, other.column_shape):
            raise ValueError("the matrices have different shapes")
        return self.as_train().inner(other.as_train())

    @_equation("EQ-TEN-ALS-001")
    def bilinear(self, left: TensorTrain, right: TensorTrain) -> float:
        """Return ``left' A right`` without forming the product ``A right``.

        Raises:
            ValueError: If the shapes do not fit.

        References:
            [EQ-TEN-ALS-001]. One core of each train is contracted at a time.

        """
        if left.shape != self.row_shape or right.shape != self.column_shape:
            raise ValueError("the shapes of matrix and tables do not fit")
        acting = self.acting()
        kernels = acting.kernels
        x, y = (Working.of(kernels, t.cores) for t in (right, left))
        exponent = acting.exponent + x.exponent + y.exponent
        state = kernels.matrix((1.0,), 1)
        for k in range(len(self.cores) - 1, -1, -1):
            state, shift = extended(acting, k, state, x.cores[k], y.cores[k])
            exponent += shift
        return math.ldexp(kernels.numbers(state)[0], exponent)

    @property
    @_equation("EQ-TEN-TT-002")
    def frobenius_norm(self) -> float:
        """Return the root of the sum of all squared entries.

        References:
            [EQ-TEN-TT-002]. The norm of the train of the entries.

        """
        return self.as_train().norm

    @_equation("EQ-TEN-MPO-001")
    def is_symmetric(self, tolerance: float = 1e-12) -> bool:
        """Return whether the matrix agrees with its transpose.

        Args:
            tolerance: Largest Frobenius norm of the difference, relative to the
                norm of the matrix.

        References:
            [EQ-TEN-MPO-001]. The norm of the difference is computed.

        """
        if self.row_shape != self.column_shape:
            return False
        difference = (self - self.transposed()).frobenius_norm
        return difference <= tolerance * self.frobenius_norm

    @_equation("EQ-TEN-TT-002")
    @_equation("EQ-TEN-MPO-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def truncated(
        self, tolerance: float | None = 1e-12, max_rank: int | None = None
    ) -> tuple[TensorMatrix, Truncation]:
        """Return a matrix with smaller ranks together with its error.

        Args:
            tolerance: Largest error relative to the Frobenius norm, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The matrix, and the report for the train of its entries. ``error`` of the
            report bounds the spectral norm of the difference too.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [EQ-TEN-MPO-002], [REF-OSELEDETS-2011].

        """
        report = self.as_train().truncated(tolerance, max_rank)
        return TensorMatrix.from_train(report.train, self.column_shape), report

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def round(
        self, tolerance: float | None = 1e-12, max_rank: int | None = None
    ) -> TensorMatrix:
        """Return a matrix with smaller ranks and a bounded error.

        Args:
            tolerance: Largest error relative to the Frobenius norm, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The truncated matrix.

        Warns:
            TensorRankWarning: If the rank limit breaks the tolerance.

        Equation:
            [EQ-TEN-TT-002].

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

        """
        report = self.as_train().truncated(tolerance, max_rank)
        return TensorMatrix.from_train(_announced(report), self.column_shape)

    @_equation("EQ-TEN-TT-003")
    @_equation("EQ-TEN-MPO-001")
    def permuted(
        self,
        order: Sequence[int],
        tolerance: float | None = 1e-12,
        max_rank: int | None = None,
    ) -> tuple[TensorMatrix, Truncation]:
        """Return the matrix with its indices in another order.

        Args:
            order: ``order[k]`` is the present position of the index that comes to
                position ``k``. Rows and columns are moved together.
            tolerance: Largest error relative to the Frobenius norm, or ``None``.
            max_rank: Largest rank, or ``None``.

        Returns:
            The matrix, and the report for the train of its entries.

        Equation:
            [EQ-TEN-TT-003].

        References:
            [EQ-TEN-TT-003], [EQ-TEN-MPO-001].

        """
        report = self.as_train().permuted(order, tolerance, max_rank)
        columns = [self.column_shape[k] for k in order]
        return TensorMatrix.from_train(report.train, columns), report

    @_equation("EQ-TEN-MPO-002")
    def norm_bounds(self, sweeps: int = 6) -> tuple[float, float]:
        """Return a lower and an upper bound of the spectral norm.

        Args:
            sweeps: Passes of the search for the lower bound.

        Returns:
            Two numbers around ``max |A x| / |x|``. Both hold up to rounding errors
            of the arithmetic, a few ``1e-16`` per core.

        Raises:
            ValueError: If the number of passes is negative.

        Equation:
            [EQ-TEN-MPO-002].

        References:
            [EQ-TEN-MPO-002]. The smallest of up to four upper bounds is taken; two of
            them are left out for large ranks. The lower bound is the value for the
            best table of rank one that was found.

        """
        if sweeps < 0:
            raise ValueError("sweeps must not be negative")
        upper = min(
            self.frobenius_norm,
            math.sqrt(
                product_bound(self.cores, "rows") * product_bound(self.cores, "columns")
            ),
        )
        ranks = (1, *self.ranks, 1)
        if sum(a * b for a, b in zip(ranks, ranks[1:], strict=False)) <= 200:
            upper = min(upper, product_bound(self.cores, "spectral"))
        if max(ranks) <= 8:
            squared: TensorMatrix = self.transposed() @ self
            upper = min(upper, math.sqrt(squared.frobenius_norm))
        table = best_product(self.cores, sweeps)
        image: TensorTrain = self @ table
        return min(image.norm / table.norm, upper), upper

    @_equation("EQ-TEN-MPO-001")
    def to_matrix(self) -> tuple[Vector, ...]:
        """Return the complete matrix, only for small ones.

        References:
            [EQ-TEN-MPO-001]. Every entry is formed.

        """
        # For every row and column so far the product of the matrices.
        rows: list[list[list[float]]] = [[[1.0]]]
        for core in self.cores:
            rows = [
                [_row_times(state, m) for state in line for m in own]
                for line in rows
                for own in core
            ]
        return tuple(tuple(state[0] for state in line) for line in rows)

    @_equation("EQ-LINALG-OP-001")
    def as_operator(self) -> TensorMatrixOperator:
        """Return the map for complete vectors, for the solvers of ``numerics.linalg``.

        References:
            [EQ-LINALG-OP-001]. No equation is evaluated.

        """
        return TensorMatrixOperator(self)

    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def __repr__(self) -> str:
        """Return shapes and ranks.

        References:
            [REF-OSELEDETS-2011]. No mathematical equation is evaluated.

        """
        return (
            f"TensorMatrix(rows={self.row_shape}, columns={self.column_shape}, "
            f"ranks={self.ranks})"
        )


class TensorMatrixOperator(OperatorBase):
    """A matrix in train form as a map between complete vectors.

    A vector lists all entries of a table, the last index running fastest. The memory
    is that of the vectors; the matrix itself is not formed.

    References:
        [EQ-LINALG-OP-001], [EQ-TEN-MPO-001].

    """

    __slots__ = ("_matrix", "_transposed")

    @_equation("EQ-LINALG-OP-001")
    def __init__(self, matrix: TensorMatrix) -> None:
        """Store the matrix.

        References:
            [EQ-LINALG-OP-001]. No equation is evaluated.

        """
        super().__init__(
            math.prod(matrix.row_shape),
            math.prod(matrix.column_shape),
            name="tensor matrix",
        )
        self._matrix = matrix
        self._transposed: TensorMatrix | None = None

    @_equation("EQ-LINALG-OP-001")
    @_equation("EQ-TEN-MPO-001")
    def _forward(self, vector: Vector) -> Vector:
        """Return the product with a vector.

        References:
            [EQ-LINALG-OP-001], [EQ-TEN-MPO-001].

        """
        return _applied_to_vector(self._matrix, vector)

    @_equation("EQ-LINALG-OP-001")
    @_equation("EQ-TEN-MPO-001")
    def _transpose(self, vector: Vector) -> Vector:
        """Return the product of the transposed matrix with a vector.

        References:
            [EQ-LINALG-OP-001], [EQ-TEN-MPO-001].

        """
        if self._transposed is None:
            self._transposed = self._matrix.transposed()
        return _applied_to_vector(self._transposed, vector)


@_equation("EQ-TEN-MPO-001")
def _applied_to_vector(matrix: TensorMatrix, vector: Vector) -> Vector:
    """Return the product with a complete vector, one core after the other.

    References:
        [EQ-TEN-MPO-001]. The last index is summed first.

    """
    acting = matrix.acting()
    kernels = acting.kernels
    block, exponent = balanced(kernels, kernels.matrix(vector, 1))
    for k in range(len(matrix.cores) - 1, -1, -1):
        front = math.prod(acting.columns[:k])
        block = summed_core(acting, k, block, front, False)
    exponent += acting.exponent
    return tuple(math.ldexp(v, exponent) for v in kernels.numbers(block))


@_equation("EQ-TEN-MPO-001")
def _identity(n: int) -> list[list[float]]:
    """Return the identity matrix.

    References:
        [EQ-TEN-MPO-001]. No equation is evaluated.

    """
    return [[float(i == j) for j in range(n)] for i in range(n)]
