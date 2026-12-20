"""Structural sparsity patterns of derivative matrices and their graphs.

A :class:`SparsityPattern` records which entries of an ``m x n`` matrix *may*
be nonzero. It is a statement about the program that computes the matrix, not
about one evaluation: an entry whose value happens to be ``0.0`` at a point
stays in the pattern, and an entry is absent only when the program cannot make
it nonzero at all [EQ-AD-SPARSITY-001].

The pattern is immutable. Rows are stored as sorted tuples of column indices;
the column view, the compressed row and column index arrays and the graphs
are derived on request. Graphs are tuples of frozen sets of neighbours.

Experimental (unreleased; ADR-0560).

References:
    [EQ-AD-SPARSITY-001], [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeAlias

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix

Graph: TypeAlias = tuple[frozenset[int], ...]
"""An undirected graph: entry ``v`` is the set of neighbours of vertex ``v``."""

__all__ = [
    "Graph",
    "SparsityPattern",
]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _index(value: object, bound: int, name: str) -> int:
    """Return ``value`` as an index in ``range(bound)``.

    Raises:
        TypeError: If the value is not an integer (a ``bool`` is refused).
        ValueError: If the index is out of range.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if not 0 <= value < bound:
        raise ValueError(f"{name} = {value} is outside range({bound})")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _size(value: object, name: str) -> int:
    """Return ``value`` as a non-negative size.

    Raises:
        TypeError: If the value is not an integer.
        ValueError: If it is negative.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


class SparsityPattern:
    """The set of structurally nonzero entries of an ``m x n`` matrix.

    Args:
        shape: ``(rows, columns)``.
        rows: For each row, the column indices that may be nonzero, in any
            order; repeated indices are merged.

    Raises:
        TypeError: If an index is not an integer or ``rows`` is not a
            sequence of iterables.
        ValueError: If the number of rows differs from ``shape[0]`` or a
            column index is out of range.

    Equation:
        [EQ-AD-SPARSITY-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """

    __slots__ = ("_columns", "_rows", "_shape")

    @_equation("EQ-AD-SPARSITY-001")
    def __init__(self, shape: tuple[int, int], rows: Sequence[Iterable[int]]) -> None:
        """Validate and store the pattern.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise TypeError("shape must be a pair (rows, columns)")
        m = _size(shape[0], "shape[0]")
        n = _size(shape[1], "shape[1]")
        if isinstance(rows, str | bytes) or not isinstance(rows, Sequence):
            raise TypeError("rows must be a sequence with one entry per row")
        if len(rows) != m:
            raise ValueError(f"rows has {len(rows)} entries for {m} matrix rows")
        stored: list[tuple[int, ...]] = []
        for i, row in enumerate(rows):
            if isinstance(row, str | bytes):
                raise TypeError(f"rows[{i}] must be an iterable of column indices")
            stored.append(
                tuple(sorted({_index(j, n, f"rows[{i}] entry") for j in row}))
            )
        self._shape = (m, n)
        self._rows = tuple(stored)
        self._columns: tuple[tuple[int, ...], ...] | None = None

    # -- constructors --------------------------------------------------

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def from_entries(
        cls, shape: tuple[int, int], entries: Iterable[tuple[int, int]]
    ) -> SparsityPattern:
        """Build a pattern from ``(row, column)`` pairs.

        References:
            [EQ-AD-SPARSITY-001].

        """
        m = _size(shape[0], "shape[0]")
        rows: list[list[int]] = [[] for _ in range(m)]
        for i, j in entries:
            rows[_index(i, m, "row index")].append(j)
        return cls(shape, rows)

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def from_dense(cls, mask: Sequence[Sequence[object]]) -> SparsityPattern:
        """Build a pattern from a rectangular array of truth values.

        The entries are read as *structural* flags. To take the pattern of a
        numerical matrix use :meth:`from_matrix`, which keeps stored zeros.

        Raises:
            ValueError: If the rows have different lengths.

        References:
            [EQ-AD-SPARSITY-001].

        """
        m = len(mask)
        n = len(mask[0]) if m else 0
        if any(len(row) != n for row in mask):
            raise ValueError("mask must be rectangular")
        return cls((m, n), [[j for j, flag in enumerate(row) if flag] for row in mask])

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def from_matrix(cls, matrix: CSRMatrix | CSCMatrix) -> SparsityPattern:
        """Return the stored positions of a sparse matrix.

        A stored entry whose value is ``0.0`` is kept: storage, not value,
        decides structure.

        Raises:
            TypeError: If ``matrix`` is not a ``CSRMatrix`` or ``CSCMatrix``.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if not isinstance(matrix, CSRMatrix | CSCMatrix):
            raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
        m, n = matrix.shape
        pointers = matrix.indptr
        indices = matrix.indices
        if isinstance(matrix, CSRMatrix):
            return cls(
                (m, n), [indices[pointers[i] : pointers[i + 1]] for i in range(m)]
            )
        rows: list[list[int]] = [[] for _ in range(m)]
        for j in range(n):
            for i in indices[pointers[j] : pointers[j + 1]]:
                rows[i].append(j)
        return cls((m, n), rows)

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def banded(
        cls, size: int, lower: int, upper: int, *, columns: int | None = None
    ) -> SparsityPattern:
        """Return the band pattern ``i - lower <= j <= i + upper``.

        References:
            [EQ-AD-SPARSITY-001].

        """
        m = _size(size, "size")
        n = m if columns is None else _size(columns, "columns")
        low = _size(lower, "lower")
        up = _size(upper, "upper")
        return cls(
            (m, n), [range(max(0, i - low), min(n, i + up + 1)) for i in range(m)]
        )

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def from_blocks(
        cls,
        row_sizes: Sequence[int],
        column_sizes: Sequence[int],
        blocks: Iterable[tuple[int, int]],
    ) -> SparsityPattern:
        """Expand a block pattern: block ``(I, J)`` becomes a dense block.

        Args:
            row_sizes: Number of rows of each block row.
            column_sizes: Number of columns of each block column.
            blocks: The block positions that may be nonzero.

        References:
            [EQ-AD-SPARSITY-001].

        """
        row_start = [0]
        for k, size in enumerate(row_sizes):
            row_start.append(row_start[-1] + _size(size, f"row_sizes[{k}]"))
        column_start = [0]
        for k, size in enumerate(column_sizes):
            column_start.append(column_start[-1] + _size(size, f"column_sizes[{k}]"))
        rows: list[list[int]] = [[] for _ in range(row_start[-1])]
        for block_row, block_column in blocks:
            bi = _index(block_row, len(row_sizes), "block row")
            bj = _index(block_column, len(column_sizes), "block column")
            span = range(column_start[bj], column_start[bj + 1])
            for i in range(row_start[bi], row_start[bi + 1]):
                rows[i].extend(span)
        return cls((row_start[-1], column_start[-1]), rows)

    @classmethod
    @_equation("EQ-AD-SPARSITY-001")
    def dense(cls, shape: tuple[int, int]) -> SparsityPattern:
        """Return the full pattern of the given shape.

        References:
            [EQ-AD-SPARSITY-001].

        """
        n = _size(shape[1], "shape[1]")
        return cls(shape, [range(n)] * _size(shape[0], "shape[0]"))

    # -- views ---------------------------------------------------------

    @property
    @_equation("EQ-AD-SPARSITY-001")
    def shape(self) -> tuple[int, int]:
        """``(rows, columns)``.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return self._shape

    @property
    @_equation("EQ-AD-SPARSITY-001")
    def rows(self) -> tuple[tuple[int, ...], ...]:
        """Sorted column indices of each row.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return self._rows

    @property
    @_equation("EQ-AD-SPARSITY-001")
    def columns(self) -> tuple[tuple[int, ...], ...]:
        """Sorted row indices of each column.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if self._columns is None:
            columns: list[list[int]] = [[] for _ in range(self._shape[1])]
            for i, row in enumerate(self._rows):
                for j in row:
                    columns[j].append(i)
            self._columns = tuple(tuple(column) for column in columns)
        return self._columns

    @property
    @_equation("EQ-AD-SPARSITY-001")
    def nnz(self) -> int:
        """Number of structural nonzeros.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return sum(len(row) for row in self._rows)

    @property
    @_equation("EQ-AD-SPARSITY-001")
    def density(self) -> float:
        """Structural nonzeros over all entries (``0.0`` for an empty shape).

        References:
            [EQ-AD-SPARSITY-001].

        """
        m, n = self._shape
        return self.nnz / (m * n) if m and n else 0.0

    @_equation("EQ-AD-SPARSITY-001")
    def entries(self) -> tuple[tuple[int, int], ...]:
        """Return the ``(row, column)`` pairs in row-major order.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return tuple((i, j) for i, row in enumerate(self._rows) for j in row)

    @_equation("EQ-AD-SPARSITY-001")
    def csr_arrays(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the compressed row arrays ``(indptr, indices)``.

        References:
            [EQ-AD-SPARSITY-001].

        """
        pointers = [0]
        for row in self._rows:
            pointers.append(pointers[-1] + len(row))
        return tuple(pointers), tuple(j for row in self._rows for j in row)

    @_equation("EQ-AD-SPARSITY-001")
    def csc_arrays(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the compressed column arrays ``(indptr, indices)``.

        References:
            [EQ-AD-SPARSITY-001].

        """
        pointers = [0]
        for column in self.columns:
            pointers.append(pointers[-1] + len(column))
        return tuple(pointers), tuple(i for column in self.columns for i in column)

    @_equation("EQ-AD-SPARSITY-001")
    def to_dense(self) -> tuple[tuple[bool, ...], ...]:
        """Return the pattern as rows of truth values.

        References:
            [EQ-AD-SPARSITY-001].

        """
        n = self._shape[1]
        dense = []
        for row in self._rows:
            flags = [False] * n
            for j in row:
                flags[j] = True
            dense.append(tuple(flags))
        return tuple(dense)

    # -- set operations ------------------------------------------------

    @_equation("EQ-AD-SPARSITY-001")
    def transpose(self) -> SparsityPattern:
        """Return the pattern of the transposed matrix.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return SparsityPattern((self._shape[1], self._shape[0]), self.columns)

    @_equation("EQ-AD-SPARSITY-001")
    @_scientific_method(
        "uncertis.sparsity_pattern.union", operation="numerics.sparsity_pattern.combine"
    )
    def union(self, other: SparsityPattern) -> SparsityPattern:
        """Return the entries that are in either pattern.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-AD-SPARSITY-001].

        """
        self._same_shape(other)
        return SparsityPattern(
            self._shape,
            [a + b for a, b in zip(self._rows, other._rows, strict=True)],
        )

    @_equation("EQ-AD-SPARSITY-001")
    def missing_from(self, other: SparsityPattern) -> tuple[tuple[int, int], ...]:
        """Return the entries of this pattern that ``other`` does not have.

        An empty result means ``other`` is a superset of this pattern.

        Raises:
            ValueError: If the shapes differ.

        References:
            [EQ-AD-SPARSITY-001].

        """
        self._same_shape(other)
        missing: list[tuple[int, int]] = []
        for i, (mine, theirs) in enumerate(zip(self._rows, other._rows, strict=True)):
            have = set(theirs)
            missing.extend((i, j) for j in mine if j not in have)
        return tuple(missing)

    @_equation("EQ-AD-SPARSITY-001")
    def is_symmetric(self) -> bool:
        """Tell whether the pattern is square and equal to its transpose.

        References:
            [EQ-AD-SPARSITY-001].

        """
        return self._shape[0] == self._shape[1] and self._rows == self.columns

    @_equation("EQ-AD-SPARSITY-001")
    def symmetrized(self) -> SparsityPattern:
        """Return the union of a square pattern with its transpose.

        Raises:
            ValueError: If the pattern is not square.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if self._shape[0] != self._shape[1]:
            raise ValueError("only a square pattern can be symmetrized")
        return self.union(self.transpose())

    @_equation("EQ-AD-SPARSITY-001")
    def __contains__(self, entry: object) -> bool:
        """Tell whether ``(row, column)`` is a structural nonzero.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if not isinstance(entry, tuple) or len(entry) != 2:
            return False
        i, j = entry
        if not isinstance(i, int) or not 0 <= i < self._shape[0]:
            return False
        return j in self._rows[i]

    @_equation("EQ-AD-SPARSITY-001")
    def __eq__(self, other: object) -> bool:
        """Compare shape and entries.

        References:
            [EQ-AD-SPARSITY-001].

        """
        if not isinstance(other, SparsityPattern):
            return NotImplemented
        return self._shape == other._shape and self._rows == other._rows

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__hash__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __hash__(self) -> int:
        """Hash shape and entries.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return hash((self._shape, self._rows))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return a short description.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return f"SparsityPattern(shape={self._shape}, nnz={self.nnz})"

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _same_shape(self, other: SparsityPattern) -> None:
        """Require ``other`` to be a pattern of the same shape.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        if not isinstance(other, SparsityPattern):
            raise TypeError("other must be a SparsityPattern")
        if other._shape != self._shape:
            raise ValueError(
                f"patterns of shapes {self._shape} and {other._shape} do not combine"
            )

    # -- graphs --------------------------------------------------------

    @_equation("EQ-AD-SPARSITY-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def column_intersection_graph(self) -> Graph:
        """Return the graph whose vertices are columns sharing some row.

        Two columns are adjacent when a row has a structural nonzero in
        both. A coloring of this graph is a partition of the columns into
        groups that can share one directional derivative. The construction
        visits every pair of entries of every row, so a row with ``k``
        entries costs ``k^2`` operations.

        Equation:
            [EQ-AD-SPARSITY-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        return _intersection(self._rows, self._shape[1])

    @_equation("EQ-AD-SPARSITY-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def row_intersection_graph(self) -> Graph:
        """Return the graph whose vertices are rows sharing some column.

        Equation:
            [EQ-AD-SPARSITY-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        return _intersection(self.columns, self._shape[0])

    @_equation("EQ-AD-SPARSITY-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    @_scientific_method(
        "uncertis.sparsity_pattern.adjacency_graph",
        operation="numerics.sparsity_pattern.graph_construction",
    )
    def adjacency_graph(self) -> Graph:
        """Return the graph of a symmetric pattern, without its diagonal.

        Vertices ``i`` and ``j`` are adjacent when ``i != j`` and ``(i, j)``
        is a structural nonzero.

        Raises:
            ValueError: If the pattern is not symmetric.

        Equation:
            [EQ-AD-SPARSITY-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        if not self.is_symmetric():
            raise ValueError("the adjacency graph needs a symmetric pattern")
        return tuple(
            frozenset(j for j in row if j != i) for i, row in enumerate(self._rows)
        )


@_equation("EQ-AD-SPARSITY-001")
def _intersection(groups: Sequence[Sequence[int]], vertices: int) -> Graph:
    """Join every two vertices that occur in one group.

    References:
        [EQ-AD-SPARSITY-001].

    """
    neighbours: list[set[int]] = [set() for _ in range(vertices)]
    for group in groups:
        for a in group:
            neighbours[a].update(group)
    return tuple(frozenset(found - {vertex}) for vertex, found in enumerate(neighbours))
