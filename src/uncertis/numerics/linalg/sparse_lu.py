"""Sparse LU factorization of a nonsymmetric matrix, with optional SciPy interop.

A reference left-looking sparse LU in pure Python, with storage
``O(nnz(L) + nnz(U) + n)`` and no ``n x n`` array. For a square matrix
``A`` given as a :class:`~uncertis.numerics.linalg.CSRMatrix` or
:class:`~uncertis.numerics.linalg.CSCMatrix` it computes

``P A Q = L U``,

with ``Q`` a column ordering chosen from the graph of ``A`` before any value
is read, ``P`` the row permutation chosen by threshold partial pivoting,
``L`` unit lower triangular and ``U`` upper triangular.

- The factorization is the left-looking algorithm of Gilbert and Peierls:
  column ``j`` of ``A Q`` is the right-hand side of a sparse unit lower
  triangular solve with the columns of ``L`` already computed; the nonzero
  pattern of the solution is found first by a depth-first search in the graph
  of ``L`` (the "reach" of the pattern of the column), its reverse postorder is
  a topological order, and the numeric solve then touches only that pattern,
  so the work is proportional to the arithmetic operations and not to ``n``
  [EQ-LINALG-SPLU-001].
- Pivoting is threshold partial pivoting: among the rows that are not yet
  pivotal, the diagonal candidate (the row whose index equals the original
  index of the column) is taken when its magnitude is at least
  ``pivot_threshold`` times the largest candidate; otherwise the largest
  candidate is taken, the smallest row index among equal magnitudes. With the
  default ``pivot_threshold = 1.0`` this is classical partial pivoting
  (``|L_ij| <= 1``) [EQ-LINALG-SPLU-002].
- The column ordering reuses the orderings of
  :mod:`~uncertis.numerics.linalg.sparse_factorization` (``"natural"``, ``"rcm"``,
  ``"min_degree"`` or a given permutation) on the pattern of ``A'A``
  (default; the fill of ``L`` and ``U`` is then bounded, for every row
  permutation, by the fill of the Cholesky factor of ``A'A``; a classical
  statement, not read here) or of
  ``A + A'`` (``ordering_pattern="aplusat"``, the better choice when the
  diagonal is a good pivot).
- A matrix that cannot be factored is REFUSED, never regularized: the result
  has status ``"singular"`` (or ``"nonfinite"``), no factor, the failing
  column, and a ``failed_kind`` that says whether the pattern is
  structurally singular (the structural rank, the size of a maximum
  matching of the pattern, is below ``n``) or only numerically so
  [EQ-LINALG-SPLU-002]. ``solve`` then raises
  :class:`~uncertis.numerics.linalg.SparseFactorizationError`.
- ``solve`` (``A x = b``), ``solve_transpose`` (``A' x = b``) and
  ``solve_many`` (several right sides, in the given order, one
  factorization) follow from ``A = P' L U Q'`` [EQ-LINALG-SPLU-003]. The
  fill-in, the operation counts of the factorization and of a solve, the
  pivot growth and the smallest pivot ratio are reported.

Optional SciPy interoperability (lazy import, never required, never the
oracle): ``to_scipy_csr``, ``from_scipy_sparse``, ``scipy_splu_solve`` and
``scipy_available``. Policies:

- ``to_scipy_csr`` always COPIES: the result owns new ``float64`` data
  (values), ``int32`` or ``int64`` indices (``int32`` when ``max(nnz, n) <
  2**31``), sorted indices and no duplicates; explicit zeros are kept; no
  array of the result shares memory with the source, which is immutable
  anyway. ``array=True`` returns a ``csr_array``.
- ``from_scipy_sparse`` never modifies its argument. It reads the entries in
  the order of ``obj.tocoo()`` (storage order for COO; row by row for CSR;
  column by column for CSC) and sums repeated positions in that order (the
  :func:`~uncertis.numerics.linalg.from_triplets` rule; the floating-point sum can
  depend on the order). The dtype must be boolean, integer (every value must
  be exactly representable in ``float64``) or floating point of at most
  eight bytes; complex and extended-precision floats are refused. Nonfinite
  entries are refused. Explicit zeros that are present in ``obj.tocoo()`` are
  kept by default (SciPy's DIA conversion drops stored zeros).
- ``scipy_splu_solve`` solves with ``scipy.sparse.linalg.splu`` for a
  comparison; it is a comparator only.

Main entry points:
    ``sparse_lu_factor`` and ``SparseLUFactorization``: the factorization with
        ``solve``, ``solve_transpose``, ``solve_many``, ``lower``, ``upper``,
        the permutations, ``nnz_l``, ``nnz_u``, ``fill_in``, ``flops``,
        ``solve_flops``, ``pivot_growth`` and the failure fields.
    ``structural_rank``: the size of a maximum matching of the pattern.
    ``to_scipy_csr``, ``from_scipy_sparse``, ``scipy_splu_solve``,
    ``scipy_available``: the optional interoperability.

Assumptions:
    The matrix is square and finite; stored explicit zeros are ignored (they
    are not part of the pattern). Permutation convention: ``column_permutation[j]``
    is the original column placed at position ``j`` and ``row_permutation[k]``
    is the original row chosen as the ``k``-th pivot, so
    ``(P A Q)[k][j] = A[row_permutation[k]][column_permutation[j]]``. Results
    are floating point; every sum of one factorization or solve is
    accumulated in a fixed order and only ``+ - * /`` are used, all correctly
    rounded, so no dependence on the platform math library is expected. The
    factorization is deterministic (ties are broken by index) and
    thread-safe: the factorization object is immutable and the factorization
    function only reads the matrix.

    Sources: the algorithm of Gilbert and Peierls (SIAM J. Sci. Stat.
    Comput. 9, 1988) and the threshold pivoting rule are classical and were
    NOT read in this work; the code is written from the rules stated here
    and checked against independent exact oracles. The bibliography is
    therefore not extended.

Common pitfalls:
    - ``status == "converged"`` means the factorization completed. A
      refused one has no factor and ``solve`` raises; test the status or
      ``failed_kind``, do not catch the refusal to go on.
    - ``pivot_tolerance`` is RELATIVE to the largest ORIGINAL entry of the
      column among the rows that are still pivot candidates (for a column
      with no such entry: the largest original entry of the candidate rows;
      failing that, of the column): a column whose LARGEST
      CANDIDATE falls to or below that fraction is refused as numerically
      singular (a diagonal pivot taken with ``pivot_threshold < 1`` may be
      smaller; read ``min_pivot_ratio``). Row scaling therefore does not
      change the decision, but an exactly nonsingular, extremely ill
      conditioned matrix may still be refused (lower the tolerance and read
      ``min_pivot_ratio`` and ``pivot_growth``).
    - A structurally singular matrix is refused before the numeric phase for
      every tolerance (``failed_kind == "structural"``).
    - ``pivot_growth`` is ``max |entries computed in a column| / max |A|``,
      a LOWER bound of Wilkinson's growth factor, which also counts the
      intermediate Schur-complement entries that a left-looking algorithm
      never forms.
    - The ordering on the pattern of ``A'A`` squares the row counts of the
      pattern (a dense row of ``A`` gives a dense block); use
      ``"aplusat"`` or a given permutation then.
    - Pure Python: a reference and an oracle, not a fast solver; no speed
      claim relative to SciPy is made.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-SPLU-001], [EQ-LINALG-SPLU-002], [EQ-LINALG-SPLU-003].

"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.numerics.linalg._shared import check_rhs as _check_rhs
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix, from_triplets
from uncertis.numerics.linalg.sparse_factorization import (
    OrderingSpec,
    SparseFactorizationError,
    minimum_degree_ordering,
    reverse_cuthill_mckee,
)

__all__ = [
    "ScipySolve",
    "SparseLUFactorization",
    "from_scipy_sparse",
    "scipy_available",
    "scipy_splu_solve",
    "sparse_lu_factor",
    "structural_rank",
    "to_scipy_csr",
]

_DEFAULT_PIVOT_TOLERANCE = 1e-12
"""Default relative pivot tolerance (a pivot below it times the column maximum)."""

_ORDERING_NAMES = ("natural", "rcm", "min_degree")
_ORDERING_PATTERNS = ("ata", "aplusat")
_INT32_LIMIT = 2**31
_EXACT_INTEGER = 2**53


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPLU-001")
def _check_matrix(matrix: object) -> CSRMatrix | CSCMatrix:
    """Return ``matrix`` if it is a square sparse matrix.

    Args:
        matrix: Candidate.

    Raises:
        TypeError: If it is not a ``CSRMatrix`` or ``CSCMatrix``.
        ValueError: If it is not square.

    References:
        [EQ-LINALG-SPLU-001]. No equation is evaluated.

    """
    if not isinstance(matrix, CSRMatrix | CSCMatrix):
        raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"matrix must be square, got shape {matrix.shape}")
    return matrix


@_equation("EQ-LINALG-SPLU-001")
def _columns(
    matrix: CSRMatrix | CSCMatrix,
) -> tuple[list[int], list[int], list[float]]:
    """Return the nonzero entries of ``matrix`` by column (explicit zeros dropped).

    Args:
        matrix: A sparse matrix.

    Returns:
        ``(colptr, rowind, values)`` of the compressed-column form, rows
        increasing inside a column.

    References:
        [EQ-LINALG-SPLU-001]. No equation is evaluated.

    """
    csc = matrix.to_csc()
    pointer = [0]
    rows: list[int] = []
    values: list[float] = []
    indptr, indices, data = csc.indptr, csc.indices, csc.data
    for j in range(csc.shape[1]):
        for p in range(indptr[j], indptr[j + 1]):
            if data[p] != 0.0:
                rows.append(indices[p])
                values.append(data[p])
        pointer.append(len(rows))
    return pointer, rows, values


# ---------------------------------------------------------------------------
# Structural rank
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPLU-002")
def _match_columns(
    rows: int,
    columns: int,
    colptr: Sequence[int],
    rowind: Sequence[int],
    order: Sequence[int],
) -> tuple[int, int]:
    """Match the columns one at a time in ``order`` by augmenting paths.

    Each column first takes a free row of its own if it has one, otherwise an
    augmenting path (iterative depth first search) is looked for. A column
    that cannot be matched when its turn comes proves that the columns up to
    and including it have no matching, so the first such position is the
    first structurally dependent column of the order. ``O(n nnz)`` in the
    worst case, ``O(nnz)`` when free rows are always found.

    Args:
        rows: Number of rows.
        columns: Number of columns.
        colptr: Column pointers.
        rowind: Row indices.
        order: The columns in the order they are processed.

    Returns:
        ``(rank, first_failure)``: the size of a maximum matching and the
        position in ``order`` of the first column that could not be matched
        (``-1`` if none).

    References:
        [EQ-LINALG-SPLU-002]. No equation is evaluated.

    """
    match_row = [-1] * rows
    matched = 0
    first_failure = -1
    visited = [-1] * rows
    for position, start in enumerate(order):
        free = next(
            (
                rowind[p]
                for p in range(colptr[start], colptr[start + 1])
                if match_row[rowind[p]] < 0
            ),
            -1,
        )
        if free >= 0:
            match_row[free] = start
            matched += 1
            continue
        path_cols = [start]
        path_ptr = [colptr[start]]
        path_rows: list[int] = []
        done = False
        while path_cols and not done:
            col = path_cols[-1]
            pos = path_ptr[-1]
            end = colptr[col + 1]
            advanced = False
            while pos < end:
                row = rowind[pos]
                pos += 1
                if visited[row] == position:
                    continue
                visited[row] = position
                path_ptr[-1] = pos
                path_rows.append(row)
                if match_row[row] < 0:
                    for c, r in zip(path_cols, path_rows, strict=True):
                        match_row[r] = c
                    matched += 1
                    done = True
                else:
                    path_cols.append(match_row[row])
                    path_ptr.append(colptr[match_row[row]])
                    advanced = True
                break
            if not done and not advanced:
                path_cols.pop()
                path_ptr.pop()
                if path_rows:
                    path_rows.pop()
        if not done and first_failure < 0:
            first_failure = position
    return matched, first_failure


@_equation("EQ-LINALG-SPLU-002")
@_scientific_method("uncertis.structural_rank", operation="numerics.linalg.matrix_rank")
def structural_rank(matrix: CSRMatrix | CSCMatrix) -> int:
    """Return the structural rank: the size of a maximum matching of the pattern.

    The structural rank is the largest rank over all matrices with the same
    pattern of nonzero entries; it is an upper bound of the numerical rank.
    Stored explicit zeros are ignored. The matrix may be rectangular.

    Args:
        matrix: A sparse matrix.

    Returns:
        The structural rank.

    Raises:
        TypeError: If ``matrix`` is not a ``CSRMatrix`` or ``CSCMatrix``.

    References:
        [EQ-LINALG-SPLU-002].

    """
    if not isinstance(matrix, CSRMatrix | CSCMatrix):
        raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
    colptr, rowind, _ = _columns(matrix)
    rows, columns = matrix.shape
    return _match_columns(rows, columns, colptr, rowind, range(columns))[0]


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPLU-001")
def _ordering_pattern(
    size: int, colptr: Sequence[int], rowind: Sequence[int], kind: str
) -> CSRMatrix:
    """Return the symmetric 0/1 pattern matrix of ``A + A'`` or ``A'A``.

    Args:
        size: ``n``.
        colptr: Column pointers of ``A``.
        rowind: Row indices of ``A``.
        kind: ``"aplusat"`` or ``"ata"``.

    Returns:
        A symmetric matrix of ones on the pattern with the full diagonal.

    References:
        [EQ-LINALG-SPLU-001]. No equation is evaluated.

    """
    pairs: set[tuple[int, int]] = set()
    if kind == "aplusat":
        for j in range(size):
            for p in range(colptr[j], colptr[j + 1]):
                i = rowind[p]
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
    else:
        row_columns: list[list[int]] = [[] for _ in range(size)]
        for j in range(size):
            for p in range(colptr[j], colptr[j + 1]):
                row_columns[rowind[p]].append(j)
        for members in row_columns:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    pairs.add((members[a], members[b]))
    triplets = [(i, i, 1.0) for i in range(size)]
    for a, b in sorted(pairs):
        triplets.append((a, b, 1.0))
        triplets.append((b, a, 1.0))
    matrix = from_triplets((size, size), triplets)
    assert isinstance(matrix, CSRMatrix)
    return matrix


@_equation("EQ-LINALG-SPLU-001")
def _column_order(
    size: int,
    colptr: Sequence[int],
    rowind: Sequence[int],
    ordering: OrderingSpec,
    kind: str,
) -> tuple[str, tuple[int, ...]]:
    """Return ``(label, q)``: the column permutation for an ordering request.

    Args:
        size: ``n``.
        colptr: Column pointers of ``A``.
        rowind: Row indices of ``A``.
        ordering: ``"natural"``, ``"rcm"``, ``"min_degree"`` or a permutation.
        kind: The pattern used by a named ordering.

    Raises:
        ValueError: If a name or a pattern is unknown or a sequence is not a
            permutation.
        TypeError: If an entry of a sequence is not an integer.

    References:
        [EQ-LINALG-SPLU-001]. No equation is evaluated.

    """
    if kind not in _ORDERING_PATTERNS:
        raise ValueError(
            f"unknown ordering_pattern {kind!r}; use one of {_ORDERING_PATTERNS}"
        )
    if isinstance(ordering, str):
        if ordering not in _ORDERING_NAMES:
            raise ValueError(
                f"unknown ordering {ordering!r}; use one of {_ORDERING_NAMES}"
            )
        if ordering == "natural" or size == 0:
            return ordering, tuple(range(size))
        pattern = _ordering_pattern(size, colptr, rowind, kind)
        if ordering == "rcm":
            return ordering, reverse_cuthill_mckee(pattern)
        return ordering, minimum_degree_ordering(pattern)
    perm = []
    for value in ordering:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("a permutation must hold integers")
        perm.append(value)
    if sorted(perm) != list(range(size)):
        raise ValueError(f"ordering is not a permutation of range({size})")
    return "given", tuple(perm)


# ---------------------------------------------------------------------------
# The factorization object
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SparseLUFactorization:
    """Result of :func:`sparse_lu_factor`: ``P A Q = L U`` or a refusal.

    Attributes:
        status: ``"converged"`` (the factorization completed), ``"singular"``
            (no acceptable pivot in a column) or ``"nonfinite"`` (a computed
            entry was not finite).
        converged: ``status == "converged"``.
        size: ``n``.
        nnz_a: Nonzero entries of ``A`` (stored zeros not counted).
        nnz_l: Entries of ``L`` strictly below the diagonal (the unit
            diagonal is implicit); exact zeros are not stored.
        nnz_u: Entries of ``U`` including the diagonal.
        fill_in: ``nnz_l + nnz_u - nnz_a`` (may be negative when entries
            cancel or when ``A`` has fewer entries than the factors drop).
        fill_ratio: ``(nnz_l + nnz_u) / nnz_a``.
        flops: Operations counted during the numeric phase: ``2`` per
            multiply-subtract of the triangular solves and ``1`` per division
            (the count up to the failure when it did not complete).
        solve_flops: Operations of one ``solve`` or ``solve_transpose``:
            ``2 nnz_l + 2 (nnz_u - n) + n``.
        pivot_growth: ``max |x| / max |A|`` over the computed columns (a
            lower bound of Wilkinson's growth factor).
        max_l: Largest magnitude of an entry of ``L`` (``<= 1`` with
            ``pivot_threshold = 1``, ``<= 1 / pivot_threshold`` otherwise).
        min_pivot_ratio: Smallest ``|pivot| / s_j`` (``s_j``: the scale of the
            singularity test, see ``pivot_tolerance``) over the
            accepted pivots (``inf`` for an empty matrix).
        pivot_threshold: The threshold ``u`` used.
        pivot_tolerance: The relative singularity tolerance used.
        ordering: Label of the column ordering (``"natural"``, ``"rcm"``,
            ``"min_degree"`` or ``"given"``).
        ordering_pattern: The pattern the ordering was computed on
            (``"ata"`` or ``"aplusat"``).
        column_permutation: ``q``: ``q[j]`` is the original column at
            position ``j``.
        row_permutation: ``p``: ``p[k]`` is the original row of the ``k``-th
            pivot (empty if failed).
        diagonal_pivots: Pivots taken on the diagonal candidate.
        off_diagonal_pivots: The other pivots.
        failed_column: Position ``j`` of the first refused column, or ``-1``.
        failed_index: The original column ``q[j]``, or ``-1``.
        failed_kind: ``""`` when completed; ``"structural"`` (the structural
            rank is below ``n``), ``"numerical"`` (the pattern admits a
            perfect matching but the pivot is zero or below the tolerance)
            or ``"nonfinite"``.
        failed_pivot: Largest magnitude among the pivot candidates of the
            refused column (``0.0`` when there was no candidate), or ``nan``.
        structural_rank: Structural rank, computed only on a refusal
            (``-1`` otherwise).
        l_indptr: Column pointers of ``L`` (position rows; empty if failed).
        l_indices: Row positions of ``L``.
        l_data: Entries of ``L``.
        u_indptr: Column pointers of ``U`` without its diagonal.
        u_indices: Row positions of ``U`` without its diagonal.
        u_data: Entries of ``U`` without its diagonal.
        u_diagonal: The pivots ``U_jj``.

    References:
        [EQ-LINALG-SPLU-001], [EQ-LINALG-SPLU-002], [EQ-LINALG-SPLU-003].

    """

    status: str
    converged: bool
    size: int
    nnz_a: int
    nnz_l: int
    nnz_u: int
    fill_in: int
    fill_ratio: float
    flops: int
    solve_flops: int
    pivot_growth: float
    max_l: float
    min_pivot_ratio: float
    pivot_threshold: float
    pivot_tolerance: float
    ordering: str
    ordering_pattern: str
    column_permutation: tuple[int, ...]
    row_permutation: tuple[int, ...]
    diagonal_pivots: int
    off_diagonal_pivots: int
    failed_column: int
    failed_index: int
    failed_kind: str
    failed_pivot: float
    structural_rank: int
    l_indptr: tuple[int, ...]
    l_indices: tuple[int, ...]
    l_data: tuple[float, ...]
    u_indptr: tuple[int, ...]
    u_indices: tuple[int, ...]
    u_data: tuple[float, ...]
    u_diagonal: tuple[float, ...]

    @_equation("EQ-LINALG-SPLU-002")
    def _require_converged(self) -> None:
        """Raise unless the factorization completed.

        Raises:
            SparseFactorizationError: If ``status`` is not ``"converged"``.

        References:
            [EQ-LINALG-SPLU-002]. No equation is evaluated.

        """
        if self.status != "converged":
            raise SparseFactorizationError(
                f"the LU factorization did not complete (status {self.status!r}, "
                f"{self.failed_kind} failure at column position "
                f"{self.failed_column}, original column {self.failed_index}, "
                f"largest candidate {self.failed_pivot!r}, structural rank "
                f"{self.structural_rank} of {self.size})"
            )

    @_equation("EQ-LINALG-SPLU-001")
    def lower(self) -> CSCMatrix:
        """Return ``L`` (unit diagonal included, pivot-row order) as a CSC matrix.

        Raises:
            SparseFactorizationError: If the factorization did not complete.

        References:
            [EQ-LINALG-SPLU-001].

        """
        self._require_converged()
        triplets = [(j, j, 1.0) for j in range(self.size)]
        for j in range(self.size):
            for p in range(self.l_indptr[j], self.l_indptr[j + 1]):
                triplets.append((self.l_indices[p], j, self.l_data[p]))
        matrix = from_triplets((self.size, self.size), triplets, format="csc")
        assert isinstance(matrix, CSCMatrix)
        return matrix

    @_equation("EQ-LINALG-SPLU-001")
    def upper(self) -> CSCMatrix:
        """Return ``U`` (diagonal included) as a CSC matrix.

        Raises:
            SparseFactorizationError: If the factorization did not complete.

        References:
            [EQ-LINALG-SPLU-001].

        """
        self._require_converged()
        triplets = [(j, j, self.u_diagonal[j]) for j in range(self.size)]
        for j in range(self.size):
            for p in range(self.u_indptr[j], self.u_indptr[j + 1]):
                triplets.append((self.u_indices[p], j, self.u_data[p]))
        matrix = from_triplets((self.size, self.size), triplets, format="csc")
        assert isinstance(matrix, CSCMatrix)
        return matrix

    @_equation("EQ-LINALG-SPLU-003")
    def _forward_backward(self, rhs: list[float]) -> list[float]:
        """Return the solution of ``L U y = P b`` mapped back by ``Q``.

        Args:
            rhs: Checked right-hand side.

        References:
            [EQ-LINALG-SPLU-003].

        """
        n = self.size
        z = [rhs[row] for row in self.row_permutation]
        lp, li, lx = self.l_indptr, self.l_indices, self.l_data
        for j in range(n):
            zj = z[j]
            for p in range(lp[j], lp[j + 1]):
                z[li[p]] -= lx[p] * zj
        up, ui, ux = self.u_indptr, self.u_indices, self.u_data
        for j in range(n - 1, -1, -1):
            z[j] /= self.u_diagonal[j]
            zj = z[j]
            for p in range(up[j], up[j + 1]):
                z[ui[p]] -= ux[p] * zj
        x = [0.0] * n
        for j, original in enumerate(self.column_permutation):
            x[original] = z[j]
        return x

    @_equation("EQ-LINALG-SPLU-003")
    def _transpose_solve(self, rhs: list[float]) -> list[float]:
        """Return the solution of ``U' L' (P x) = Q' b``.

        Args:
            rhs: Checked right-hand side.

        References:
            [EQ-LINALG-SPLU-003].

        """
        n = self.size
        w = [rhs[original] for original in self.column_permutation]
        up, ui, ux = self.u_indptr, self.u_indices, self.u_data
        for j in range(n):
            s = w[j]
            for p in range(up[j], up[j + 1]):
                s -= ux[p] * w[ui[p]]
            w[j] = s / self.u_diagonal[j]
        lp, li, lx = self.l_indptr, self.l_indices, self.l_data
        for j in range(n - 1, -1, -1):
            s = w[j]
            for p in range(lp[j], lp[j + 1]):
                s -= lx[p] * w[li[p]]
            w[j] = s
        x = [0.0] * n
        for k, original in enumerate(self.row_permutation):
            x[original] = w[k]
        return x

    @_equation("EQ-LINALG-SPLU-003")
    def _finish(self, x: list[float]) -> list[float]:
        """Return ``x`` after checking that every entry is finite.

        Raises:
            SparseFactorizationError: If a solution entry is not finite.

        References:
            [EQ-LINALG-SPLU-003]. No equation is evaluated.

        """
        if not all(math.isfinite(v) for v in x):
            raise SparseFactorizationError("the solution is not finite (overflow)")
        return x

    @_equation("EQ-LINALG-SPLU-003")
    def solve(self, rhs: Sequence[float]) -> list[float]:
        """Solve ``A x = rhs`` by ``L z = P b``, ``U y = z``, ``x = Q y``.

        Args:
            rhs: Right-hand side of length ``n``, finite.

        Returns:
            ``x`` in the original ordering.

        Raises:
            SparseFactorizationError: If the factorization did not complete
                or the solution overflows.
            ValueError: If ``rhs`` has the wrong length or a nonfinite entry.

        References:
            [EQ-LINALG-SPLU-003].

        """
        self._require_converged()
        return self._finish(self._forward_backward(_check_rhs(rhs, self.size)))

    @_equation("EQ-LINALG-SPLU-003")
    def solve_transpose(self, rhs: Sequence[float]) -> list[float]:
        """Solve ``A' x = rhs`` with the same factors.

        From ``A = P' L U Q'``: ``A' = Q U' L' P``, so ``U' w = Q' b``,
        ``L' v = w`` and ``x = P' v``.

        Args:
            rhs: Right-hand side of length ``n``, finite.

        Returns:
            ``x`` in the original ordering.

        Raises:
            SparseFactorizationError: If the factorization did not complete
                or the solution overflows.
            ValueError: If ``rhs`` has the wrong length or a nonfinite entry.

        References:
            [EQ-LINALG-SPLU-003].

        """
        self._require_converged()
        return self._finish(self._transpose_solve(_check_rhs(rhs, self.size)))

    @_equation("EQ-LINALG-SPLU-003")
    def solve_many(
        self, columns: Sequence[Sequence[float]], *, transpose: bool = False
    ) -> list[list[float]]:
        """Solve for several right-hand sides with one factorization.

        Args:
            columns: The right-hand sides; the ``k``-th result belongs to the
                ``k``-th column, in the given order.
            transpose: Solve ``A' x = b`` instead of ``A x = b``.

        Returns:
            The solutions, one list per right-hand side.

        Raises:
            SparseFactorizationError: If the factorization did not complete.
            ValueError: If a right-hand side is invalid.

        References:
            [EQ-LINALG-SPLU-003].

        """
        if transpose:
            return [self.solve_transpose(column) for column in columns]
        return [self.solve(column) for column in columns]


# ---------------------------------------------------------------------------
# Numeric phase
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPLU-002")
def _check_parameters(threshold: float, tolerance: float) -> tuple[float, float]:
    """Return the validated ``(pivot_threshold, pivot_tolerance)``.

    Args:
        threshold: Candidate threshold ``u`` in ``(0, 1]``.
        tolerance: Candidate relative tolerance in ``[0, 1)``.

    Raises:
        ValueError: If a value is not finite or out of range.

    References:
        [EQ-LINALG-SPLU-002]. No equation is evaluated.

    """
    u = float(threshold)
    tol = float(tolerance)
    if not (math.isfinite(u) and 0.0 < u <= 1.0):
        raise ValueError("pivot_threshold must be finite and in (0, 1]")
    if not (math.isfinite(tol) and 0.0 <= tol < 1.0):
        raise ValueError("pivot_tolerance must be finite and in [0, 1)")
    return u, tol


@_equation("EQ-LINALG-SPLU-001")
def _reach(
    start: int,
    stamp: int,
    pinv: Sequence[int],
    lp: Sequence[int],
    li: Sequence[int],
    mark: list[int],
    order: list[int],
) -> None:
    """Append to ``order`` the postorder of the unvisited part reached from ``start``.

    Iterative depth-first search in the graph of the columns of ``L`` already
    computed (rows in their original numbering): a row ``i`` that is pivotal
    for column ``c = pinv[i]`` has an edge to every row stored in column ``c``.

    Args:
        start: First row.
        stamp: Mark value of the current column.
        pinv: ``pinv[row]`` is the pivot position of a pivotal row, else ``-1``.
        lp: Column pointers of ``L``.
        li: Row indices of ``L`` (original numbering).
        mark: Visit stamps (updated).
        order: Postorder output (appended).

    References:
        [EQ-LINALG-SPLU-001]. No equation is evaluated.

    """
    mark[start] = stamp
    stack = [start]
    pointers = [lp[pinv[start]] if pinv[start] >= 0 else 0]
    while stack:
        node = stack[-1]
        column = pinv[node]
        descended = False
        if column >= 0:
            pos = pointers[-1]
            end = lp[column + 1]
            while pos < end:
                child = li[pos]
                pos += 1
                if mark[child] != stamp:
                    pointers[-1] = pos
                    mark[child] = stamp
                    stack.append(child)
                    pointers.append(lp[pinv[child]] if pinv[child] >= 0 else 0)
                    descended = True
                    break
        if not descended:
            stack.pop()
            pointers.pop()
            order.append(node)


@_equation("EQ-LINALG-SPLU-001")
@_equation("EQ-LINALG-SPLU-002")
@_scientific_method(
    "uncertis.sparse_lu_factor", operation="numerics.linalg.sparse_lu_factorization"
)
def sparse_lu_factor(
    matrix: CSRMatrix | CSCMatrix,
    ordering: OrderingSpec = "min_degree",
    *,
    ordering_pattern: str = "ata",
    pivot_threshold: float = 1.0,
    pivot_tolerance: float = _DEFAULT_PIVOT_TOLERANCE,
) -> SparseLUFactorization:
    """Factor a square sparse matrix, ``P A Q = L U``, by left-looking LU.

    Column ``j`` of ``A Q`` is solved against the columns of ``L`` found so
    far (sparse triangular solve on its reach), the entries of the solution on
    pivotal rows form ``U(:, j)``, and a pivot is chosen among the others by
    threshold partial pivoting (see the module docstring); the remaining
    entries divided by the pivot form ``L(:, j)``. A column without an
    acceptable pivot refuses the matrix: nothing is added to the diagonal and
    no random perturbation is made.

    Args:
        matrix: Square ``CSRMatrix`` or ``CSCMatrix``.
        ordering: Column ordering: ``"natural"``, ``"rcm"``, ``"min_degree"``
            or a permutation of ``range(n)`` (``q[j]`` is the original column
            at position ``j``).
        ordering_pattern: ``"ata"`` (default) or ``"aplusat"``: the pattern on
            which a named ordering is computed.
        pivot_threshold: ``u`` in ``(0, 1]``; the diagonal candidate is taken
            when ``|x_d| >= u * max |x|`` (``1.0``: partial pivoting).
        pivot_tolerance: A column whose largest candidate is at most this
            fraction of the largest original entry of the column among the
            rows that are still candidates (if there is none: of those rows;
            failing that, of the column) is refused as numerically
            singular (``0`` refuses only an exactly zero candidate). A
            structurally singular pattern is refused for every value.

    Returns:
        A :class:`SparseLUFactorization` (check ``status``).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix or an ordering entry
            is not an integer.
        ValueError: If the matrix is not square, an ordering or a parameter is
            invalid.

    References:
        [EQ-LINALG-SPLU-001], [EQ-LINALG-SPLU-002].

    """
    csr_or_csc = _check_matrix(matrix)
    u, tol = _check_parameters(pivot_threshold, pivot_tolerance)
    n = csr_or_csc.shape[0]
    colptr, rowind, values = _columns(csr_or_csc)
    label, q = _column_order(n, colptr, rowind, ordering, ordering_pattern)
    return _numeric_lu(n, colptr, rowind, values, q, label, ordering_pattern, u, tol)


@_equation("EQ-LINALG-SPLU-001")
@_equation("EQ-LINALG-SPLU-002")
def _numeric_lu(
    n: int,
    colptr: Sequence[int],
    rowind: Sequence[int],
    values: Sequence[float],
    q: tuple[int, ...],
    label: str,
    pattern: str,
    threshold: float,
    tolerance: float,
) -> SparseLUFactorization:
    """Run the left-looking factorization on the column-compressed arrays.

    Args:
        n: Size.
        colptr: Column pointers of ``A`` (explicit zeros removed).
        rowind: Row indices of ``A``.
        values: Entries of ``A``.
        q: Column permutation.
        label: Ordering label for the result.
        pattern: Ordering pattern for the result.
        threshold: Pivot threshold ``u``.
        tolerance: Relative singularity tolerance.

    Returns:
        The factorization or the refusal.

    References:
        [EQ-LINALG-SPLU-001], [EQ-LINALG-SPLU-002].

    """
    nnz_a = len(values)
    max_a = max((abs(v) for v in values), default=0.0)
    rank, first_failure = _match_columns(n, n, colptr, rowind, q)
    row_max = [0.0] * n
    for row, value in zip(rowind, values, strict=True):
        row_max[row] = max(row_max[row], abs(value))
    pinv = [-1] * n
    pivots: list[int] = []
    lp = [0]
    li: list[int] = []
    lx: list[float] = []
    up = [0]
    ui: list[int] = []
    ux: list[float] = []
    udiag: list[float] = []
    work = [0.0] * n
    mark = [-1] * n
    flops = 0
    growth = 0.0
    max_l = 0.0
    min_ratio = math.inf
    diagonal_pivots = 0
    off_diagonal_pivots = 0

    def refusal(kind: str, status: str, j: int, pivot: float) -> SparseLUFactorization:
        """Return the refusal record of column position ``j``.

        References:
            [EQ-LINALG-SPLU-002]. No equation is evaluated.

        """
        return SparseLUFactorization(
            status=status,
            converged=False,
            size=n,
            nnz_a=nnz_a,
            nnz_l=0,
            nnz_u=0,
            fill_in=0,
            fill_ratio=math.nan,
            flops=flops,
            solve_flops=0,
            pivot_growth=growth / max_a if max_a > 0.0 else math.nan,
            max_l=max_l,
            min_pivot_ratio=min_ratio,
            pivot_threshold=threshold,
            pivot_tolerance=tolerance,
            ordering=label,
            ordering_pattern=pattern,
            column_permutation=q,
            row_permutation=(),
            diagonal_pivots=diagonal_pivots,
            off_diagonal_pivots=off_diagonal_pivots,
            failed_column=j,
            failed_index=q[j],
            failed_kind=kind,
            failed_pivot=pivot,
            structural_rank=rank,
            l_indptr=(),
            l_indices=(),
            l_data=(),
            u_indptr=(),
            u_indices=(),
            u_data=(),
            u_diagonal=(),
        )

    if rank < n:
        # No pivoting sequence exists for any values on this pattern: refuse
        # before the numeric phase, whatever the tolerance.
        return refusal("structural", "singular", first_failure, 0.0)

    for j in range(n):
        k = q[j]
        start, stop = colptr[k], colptr[k + 1]
        order: list[int] = []
        column_max = 0.0
        candidate_max = 0.0
        for p in range(start, stop):
            row = rowind[p]
            work[row] = values[p]
            magnitude = abs(values[p])
            column_max = max(column_max, magnitude)
            if pinv[row] < 0:
                candidate_max = max(candidate_max, magnitude)
            if mark[row] != j:
                _reach(row, j, pinv, lp, li, mark, order)
        for node in reversed(order):
            c = pinv[node]
            if c >= 0:
                xv = work[node]
                for p in range(lp[c], lp[c + 1]):
                    work[li[p]] -= lx[p] * xv
                flops += 2 * (lp[c + 1] - lp[c])
        # Pivot search among the rows that are not pivotal yet.
        best = -1.0
        ipiv = -1
        candidates = 0
        row_scale = 0.0
        finite = True
        for node in order:
            magnitude = abs(work[node])
            if not math.isfinite(magnitude):
                finite = False
                break
            growth = max(growth, magnitude)
            if pinv[node] < 0:
                candidates += 1
                row_scale = max(row_scale, row_max[node])
                if magnitude > best or (magnitude == best and node < ipiv):
                    best = magnitude
                    ipiv = node
        if not finite:
            return refusal("nonfinite", "nonfinite", j, math.nan)
        # Scale of the test: the original entries of this column on the rows
        # that are still candidates (a row scaling then cancels); when none of
        # them has an original entry in this column (pure fill rows), the
        # largest original entry of the candidate rows, and the whole column
        # if that is zero too.
        scale = candidate_max or row_scale or column_max
        if candidates == 0 or best <= tolerance * scale or best == 0.0:
            return refusal("numerical", "singular", j, max(best, 0.0))
        diagonal = pinv[k] < 0 and mark[k] == j
        if diagonal and abs(work[k]) >= threshold * best and ipiv != k:
            ipiv = k
        if ipiv == k:
            diagonal_pivots += 1
        else:
            off_diagonal_pivots += 1
        pivot = work[ipiv]
        min_ratio = min(min_ratio, abs(pivot) / scale)
        for node in order:
            c = pinv[node]
            value = work[node]
            if c >= 0:
                if value != 0.0:
                    ui.append(c)
                    ux.append(value)
            elif node != ipiv:
                entry = value / pivot
                flops += 1
                if entry != 0.0:
                    li.append(node)
                    lx.append(entry)
                    max_l = max(max_l, abs(entry))
            work[node] = 0.0
        pinv[ipiv] = j
        pivots.append(ipiv)
        udiag.append(pivot)
        lp.append(len(li))
        up.append(len(ui))
    li = [pinv[r] for r in li]
    nnz_l = len(li)
    nnz_u = len(ui) + n
    return SparseLUFactorization(
        status="converged",
        converged=True,
        size=n,
        nnz_a=nnz_a,
        nnz_l=nnz_l,
        nnz_u=nnz_u,
        fill_in=nnz_l + nnz_u - nnz_a,
        fill_ratio=(nnz_l + nnz_u) / nnz_a if nnz_a else math.nan,
        flops=flops,
        solve_flops=2 * nnz_l + 2 * (nnz_u - n) + n,
        pivot_growth=growth / max_a if max_a > 0.0 else math.nan,
        max_l=max_l,
        min_pivot_ratio=min_ratio,
        pivot_threshold=threshold,
        pivot_tolerance=tolerance,
        ordering=label,
        ordering_pattern=pattern,
        column_permutation=q,
        row_permutation=tuple(pivots),
        diagonal_pivots=diagonal_pivots,
        off_diagonal_pivots=off_diagonal_pivots,
        failed_column=-1,
        failed_index=-1,
        failed_kind="",
        failed_pivot=math.nan,
        structural_rank=-1,
        l_indptr=tuple(lp),
        l_indices=tuple(li),
        l_data=tuple(lx),
        u_indptr=tuple(up),
        u_indices=tuple(ui),
        u_data=tuple(ux),
        u_diagonal=tuple(udiag),
    )


# ---------------------------------------------------------------------------
# Optional SciPy interoperability
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPLU-003")
def scipy_available() -> bool:
    """Return whether SciPy can be imported (without importing it).

    Returns:
        ``True`` if the ``scipy`` package is installed.

    References:
        [EQ-LINALG-SPLU-003]. No mathematical equation is evaluated.

    """
    return importlib.util.find_spec("scipy") is not None


@_equation("EQ-LINALG-SPLU-003")
def _import_scipy() -> tuple[Any, Any, Any]:
    """Import ``numpy``, ``scipy.sparse`` and ``scipy.sparse.linalg`` on demand.

    Returns:
        The three modules, typed ``Any`` so that type checking does not depend
        on whether SciPy is installed.

    Raises:
        ImportError: If SciPy or NumPy cannot be imported, with advice.

    References:
        [EQ-LINALG-SPLU-003]. No mathematical equation is evaluated.

    """
    try:
        numpy = importlib.import_module("numpy")
        sparse = importlib.import_module("scipy.sparse")
        linalg = importlib.import_module("scipy.sparse.linalg")
    except ImportError as error:
        raise ImportError(
            "SciPy and NumPy are optional and not installed; "
            "install them to use the SciPy interoperability of sparse_lu_factor"
        ) from error
    return numpy, sparse, linalg


@_equation("EQ-LINALG-SPLU-003")
@_scientific_method(
    "uncertis.to_scipy_csr", operation="numerics.linalg.sparse_format_conversion"
)
def to_scipy_csr(matrix: CSRMatrix | CSCMatrix, *, array: bool = False) -> Any:
    """Return a SciPy CSR matrix holding a COPY of ``matrix``.

    The result owns new ``float64`` values and ``int32`` (when
    ``max(nnz, n) < 2**31``) or ``int64`` indices; no array shares memory
    with the source. Indices are sorted and unique inside each row, and
    explicit zeros are kept. A CSC input is converted to CSR first.

    Args:
        matrix: A ``CSRMatrix`` or ``CSCMatrix``.
        array: Return a ``scipy.sparse.csr_array`` instead of a
            ``csr_matrix``.

    Returns:
        The SciPy matrix (typed ``Any``).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ImportError: If SciPy is not installed.

    References:
        [EQ-LINALG-SPLU-003].

    """
    if not isinstance(matrix, CSRMatrix | CSCMatrix):
        raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
    numpy, sparse, _ = _import_scipy()
    csr = matrix.to_csr()
    rows, columns = csr.shape
    index_type = (
        numpy.int32 if max(csr.nnz, rows, columns) < _INT32_LIMIT else numpy.int64
    )
    data = numpy.array(csr.data, dtype=numpy.float64)
    indices = numpy.array(csr.indices, dtype=index_type)
    indptr = numpy.array(csr.indptr, dtype=index_type)
    factory = sparse.csr_array if array else sparse.csr_matrix
    return factory((data, indices, indptr), shape=csr.shape)


@_equation("EQ-LINALG-SPLU-003")
@_scientific_method(
    "uncertis.from_scipy_sparse", operation="numerics.linalg.convert_sparse_format"
)
def from_scipy_sparse(obj: Any, *, explicit_zeros: str = "keep") -> CSRMatrix:
    """Return a :class:`CSRMatrix` built from any SciPy sparse matrix or array.

    The argument is never modified (no ``sum_duplicates``, no sorting in
    place). Entries are read in the order of ``obj.tocoo()`` and repeated
    positions are summed in that order. The dtype must be boolean, integer
    (each value exactly representable in ``float64``) or floating point of at
    most eight bytes; complex and extended-precision dtypes are refused, as
    are nonfinite entries.

    Args:
        obj: A SciPy sparse matrix or array of dimension two.
        explicit_zeros: ``"keep"`` (default) or ``"drop"``, as in
            :func:`~uncertis.numerics.linalg.from_triplets`. Only zeros that
            ``obj.tocoo()`` passes on can be kept (SciPy's DIA conversion
            drops stored zeros).

    Returns:
        The matrix in canonical CSR form.

    Raises:
        ImportError: If SciPy is not installed.
        TypeError: If ``obj`` is not a SciPy sparse object or its dtype is not
            supported.
        ValueError: If it is not two-dimensional, an integer is not exactly
            representable, or an entry is not finite.

    References:
        [EQ-LINALG-SPLU-003].

    """
    numpy, sparse, _ = _import_scipy()
    if not sparse.issparse(obj):
        raise TypeError("obj must be a SciPy sparse matrix or array")
    if len(obj.shape) != 2:
        raise ValueError("a two-dimensional SciPy sparse object is required")
    dtype = obj.dtype
    if dtype.kind not in "biuf" or dtype.itemsize > 8:
        raise TypeError(
            f"unsupported dtype {dtype}: use boolean, integer or float of at "
            "most eight bytes"
        )
    coo = obj.tocoo()
    rows = coo.row.tolist()
    cols = coo.col.tolist()
    raw = coo.data.tolist()
    data = [float(v) for v in raw]
    if dtype.kind in "iu":
        for original, converted in zip(raw, data, strict=True):
            if abs(original) > _EXACT_INTEGER and int(converted) != original:
                raise ValueError(
                    f"integer {original} is not exactly representable in float64"
                )
    result = from_triplets(
        (int(obj.shape[0]), int(obj.shape[1])),
        zip(rows, cols, data, strict=True),
        explicit_zeros=explicit_zeros,  # type: ignore[arg-type]
    )
    assert isinstance(result, CSRMatrix)
    return result


@dataclass(frozen=True, slots=True)
class ScipySolve:
    """Result of :func:`scipy_splu_solve`, for comparison only.

    Attributes:
        solution: The solution of ``A x = b`` or ``A' x = b``.
        nnz_l: Entries of SciPy's ``L``.
        nnz_u: Entries of SciPy's ``U``.
        scipy_version: ``scipy.__version__``.
        numpy_version: ``numpy.__version__``.
        transpose: Whether the transposed system was solved.

    References:
        [EQ-LINALG-SPLU-003].

    """

    solution: tuple[float, ...]
    nnz_l: int
    nnz_u: int
    scipy_version: str
    numpy_version: str
    transpose: bool


@_equation("EQ-LINALG-SPLU-003")
@_scientific_method(
    "uncertis.scipy_splu_solve", operation="numerics.linalg.sparse_direct_solve"
)
def scipy_splu_solve(
    matrix: CSRMatrix | CSCMatrix,
    rhs: Sequence[float],
    *,
    transpose: bool = False,
) -> ScipySolve:
    """Solve with ``scipy.sparse.linalg.splu`` as a comparator.

    The result is a comparison for the tests and for the reader, never the
    oracle of record of this module.

    Args:
        matrix: Square sparse matrix.
        rhs: Right-hand side.
        transpose: Solve ``A' x = rhs``.

    Returns:
        The :class:`ScipySolve`.

    Raises:
        ImportError: If SciPy is not installed.
        SparseFactorizationError: If SciPy refuses the matrix.
        ValueError: If the matrix is not square or ``rhs`` is invalid.

    References:
        [EQ-LINALG-SPLU-003].

    """
    csr = _check_matrix(matrix)
    numpy, _, linalg = _import_scipy()
    b = _check_rhs(rhs, csr.shape[0])
    csc = to_scipy_csr(csr).tocsc()
    try:
        factor = linalg.splu(csc)
    except RuntimeError as error:
        raise SparseFactorizationError(
            f"SciPy splu refused the matrix: {error}"
        ) from error
    x = factor.solve(
        numpy.array(b, dtype=numpy.float64), trans="T" if transpose else "N"
    )
    scipy = importlib.import_module("scipy")
    return ScipySolve(
        solution=tuple(float(v) for v in x),
        nnz_l=int(factor.L.nnz),
        nnz_u=int(factor.U.nnz),
        scipy_version=str(scipy.__version__),
        numpy_version=str(numpy.__version__),
        transpose=transpose,
    )
