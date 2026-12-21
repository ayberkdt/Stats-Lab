"""Sparse direct factorization with a fill-reducing ordering.

Two factorizations of a symmetric sparse matrix given as a
:class:`~uncertis.numerics.linalg.CSRMatrix` or
:class:`~uncertis.numerics.linalg.CSCMatrix`, in pure Python, with storage
``O(nnz(L) + n)`` and no ``n x n`` array:

- :func:`sparse_cholesky`: ``P A P' = L L'`` for a symmetric positive definite
  ``A``. The work is split as in the classical sparse direct methods: an
  ordering ``P`` (:func:`reverse_cuthill_mckee`,
  :func:`minimum_degree_ordering`, the natural order or a given permutation)
  [EQ-LINALG-SPCHOL-003], the elimination tree and the exact fill pattern of
  ``L`` computed BEFORE any value is read (:func:`symbolic_cholesky`,
  :func:`elimination_tree`) [EQ-LINALG-SPCHOL-001], then an up-looking numeric
  factorization on that pattern [EQ-LINALG-SPCHOL-002]. The nonzero count of
  ``L``, the fill-in and the flop count are reported, the flop count both
  predicted from the pattern and counted during the numeric phase. A pivot
  that is not above ``pivot_tolerance`` times the diagonal entry (default
  ``1e-12``, a RELATIVE rule: an exactly positive definite matrix whose pivot
  loses twelve digits is refused too) makes the result carry the status
  ``"singular"`` and no factor; ``solve`` then refuses. No diagonal shift is
  ever added.
- :func:`sparse_ldl_quasidefinite`: ``P K P' = L D L'`` (``D`` diagonal,
  ``L`` unit lower triangular) for a quasi-definite matrix
  ``K = [H A'; A -D2]`` with ``H`` and ``D2`` symmetric positive definite, in
  a STATIC ordering: every pivot of the primal block is positive and every
  pivot of the dual block negative in any symmetric permutation, so no
  numerical pivoting is needed [EQ-LINALG-SPCHOL-004]. The inertia is
  ``(n, m, 0)`` and is reported; a matrix that is not quasi-definite is
  refused with a reason, not repaired.

Main entry points:
    ``sparse_cholesky`` and ``SparseCholeskyFactorization``,
    ``sparse_ldl_quasidefinite`` and ``SparseLDLFactorization``: the
        factorizations with ``solve``, ``solve_many``, ``nnz``, ``fill_in``,
        ``flops`` and the failure fields.
    ``symbolic_cholesky`` and ``SymbolicFactorization``: the ordering, the
        elimination tree, the column counts and the pattern of ``L`` with
        the predicted flops, reusable for another matrix of the same pattern
        (``sparse_cholesky(matrix, symbolic=...)``).
    ``elimination_tree``, ``reverse_cuthill_mckee``,
    ``minimum_degree_ordering``, ``matrix_bandwidth``.

Assumptions:
    The matrix is square, finite and EXACTLY symmetric (the check is
    ``symmetry_report(tolerance=0.0)``; a matrix symmetric only to rounding
    must be symmetrized by the caller). Stored explicit zeros are ignored: the
    pattern is that of the nonzero entries, and the diagonal is always part of
    it. Permutation convention: ``permutation[k]`` is the original index
    placed at position ``k``, so the factored matrix is
    ``B[i][j] = A[permutation[i]][permutation[j]]``. Results are floating
    point; the sums of one factorization are accumulated in a fixed order
    (columns by increasing index, entries of a pattern in elimination-tree
    topological order); only ``+ - * /`` and ``sqrt`` are used, all correctly
    rounded, so no dependence on the platform math library is expected (the
    tests were run on the Python versions listed in ADR-0427).

    Sources: the algorithms are classical (Cuthill and McKee 1969; George and
    Liu 1981 and 1989; Tinney and Walker 1967; Liu 1990; Davis 2006; Vanderbei
    1995). None of them was read in this work; the code is written from the
    rules stated in the docstrings and checked against independent oracles.

Common pitfalls:
    - ``status == "converged"`` means the factorization completed; a
      factorization that failed has ``status == "singular"`` (a pivot at or
      below ``pivot_tolerance`` times the diagonal entry) or ``"nonfinite"``,
      has no factor and refuses ``solve`` with
      :class:`SparseFactorizationError`. Test the status; do not catch the
      refusal to continue.
    - A Dirichlet Poisson matrix factors, the same stencil with Neumann rows
      (singular) is refused, and a matrix whose smallest pivot ratio is near
      ``pivot_tolerance`` is accepted but ill conditioned: ``min_pivot_ratio``
      shows how close it came.
    - The fill-in of an ordering is a property of the graph, not of the
      values, and the orderings are heuristics: reverse Cuthill-McKee aims at
      a small bandwidth (it recovers bandwidth 1 for a scrambled path), the
      minimum-degree ordering has no worst-case bound, and on the
      quasi-definite saddle-point chains of the tests the natural order, with
      all dual variables last, fills far more than either (measure with
      ``symbolic_cholesky`` before a numeric run).
    - ``sparse_ldl_quasidefinite`` certifies quasi-definiteness by factoring
      the two diagonal blocks as well (``check_blocks=True``); the sign of the
      pivots alone does not prove it (``H = -1`` with ``A = 1`` and a small
      ``D2`` gives the right pivot signs in the dual-first order).
    - Pure Python: the up-looking numeric phase costs ``flops`` operations of
      the interpreter, a few million per second; no speed claim relative to a
      compiled library is made.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-SPCHOL-001], [EQ-LINALG-SPCHOL-002], [EQ-LINALG-SPCHOL-003],
    [EQ-LINALG-SPCHOL-004].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.numerics.linalg._shared import check_rhs as _check_rhs
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix

__all__ = [
    "SparseCholeskyFactorization",
    "SparseFactorizationError",
    "SparseLDLFactorization",
    "SymbolicFactorization",
    "elimination_tree",
    "matrix_bandwidth",
    "minimum_degree_ordering",
    "reverse_cuthill_mckee",
    "sparse_cholesky",
    "sparse_ldl_quasidefinite",
    "symbolic_cholesky",
]

_EPS = 2.0**-52
"""Machine epsilon of binary64."""

_DEFAULT_PIVOT_TOLERANCE = 1e-12
"""Default relative pivot threshold of the Cholesky and LDL' factorizations."""

OrderingSpec = str | Sequence[int]
"""A name (``natural``, ``rcm``, ``min_degree``) or an explicit permutation."""

_ORDERINGS = ("natural", "rcm", "min_degree")


class SparseFactorizationError(ValueError):
    """Raised when a solve is asked of a factorization that did not complete.

    It is a :class:`ValueError`; callers that must tell this refusal from an
    invalid argument catch this subclass.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """


# ---------------------------------------------------------------------------
# Input checks and graph helpers
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPCHOL-002")
def _check_matrix(matrix: object) -> CSRMatrix | CSCMatrix:
    """Return ``matrix`` if it is a square exactly symmetric sparse matrix.

    Args:
        matrix: Candidate.

    Raises:
        TypeError: If it is not a ``CSRMatrix`` or ``CSCMatrix``.
        ValueError: If it is not square or not exactly symmetric.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    if not isinstance(matrix, CSRMatrix | CSCMatrix):
        raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"matrix must be square, got shape {matrix.shape}")
    report = matrix.symmetry_report(tolerance=0.0)
    if not report.symmetric:
        raise ValueError(
            "matrix must be exactly symmetric (largest asymmetry "
            f"{report.max_asymmetry!r} at {report.worst_position})"
        )
    return matrix


@_equation("EQ-LINALG-SPCHOL-003")
def _adjacency(matrix: CSRMatrix | CSCMatrix) -> list[list[int]]:
    """Return the sorted neighbour lists of the graph of the nonzero entries.

    Args:
        matrix: A square symmetric sparse matrix.

    Returns:
        ``adjacency[i]`` lists ``j != i`` with ``A_ij != 0``, increasing.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    size = matrix.shape[0]
    indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
    result: list[list[int]] = []
    for major in range(size):
        start, stop = indptr[major], indptr[major + 1]
        result.append(
            [
                indices[p]
                for p in range(start, stop)
                if indices[p] != major and data[p] != 0.0
            ]
        )
    return result


@_equation("EQ-LINALG-SPCHOL-003")
def _resolve_ordering(
    matrix: CSRMatrix | CSCMatrix, ordering: OrderingSpec
) -> tuple[str, tuple[int, ...]]:
    """Return ``(label, permutation)`` for an ordering name or permutation.

    Args:
        matrix: The checked matrix.
        ordering: ``"natural"``, ``"rcm"``, ``"min_degree"`` or a permutation
            of ``range(n)``.

    Raises:
        ValueError: If a name is unknown or a sequence is not a permutation.
        TypeError: If an entry of a sequence is not an integer.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    size = matrix.shape[0]
    if isinstance(ordering, str):
        if ordering == "natural":
            return ordering, tuple(range(size))
        if ordering == "rcm":
            return ordering, reverse_cuthill_mckee(matrix)
        if ordering == "min_degree":
            return ordering, minimum_degree_ordering(matrix)
        raise ValueError(f"unknown ordering {ordering!r}; use one of {_ORDERINGS}")
    perm = []
    for value in ordering:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("a permutation must hold integers")
        perm.append(value)
    if sorted(perm) != list(range(size)):
        raise ValueError(f"ordering is not a permutation of range({size})")
    return "given", tuple(perm)


@_equation("EQ-LINALG-SPCHOL-003")
@_scientific_method(
    "uncertis.matrix_bandwidth", operation="numerics.linalg.measure_bandwidth"
)
def matrix_bandwidth(
    matrix: CSRMatrix | CSCMatrix, permutation: Sequence[int] | None = None
) -> int:
    """Return the half bandwidth ``max |i - j|`` over the nonzero entries.

    Args:
        matrix: A square sparse matrix.
        permutation: Optional permutation in the convention of this module
            (``permutation[k]`` is the original index at position ``k``); the
            bandwidth of ``P A P'`` is returned.

    Returns:
        The largest distance of a nonzero entry from the diagonal (``0`` for a
        diagonal or empty matrix).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square or ``permutation`` is not a
            permutation.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    if not isinstance(matrix, CSRMatrix | CSCMatrix):
        raise TypeError("matrix must be a CSRMatrix or a CSCMatrix")
    size, columns = matrix.shape
    if size != columns:
        raise ValueError("matrix must be square")
    if permutation is None:
        position = list(range(size))
    else:
        if sorted(permutation) != list(range(size)):
            raise ValueError("permutation is not a permutation of range(n)")
        position = [0] * size
        for new, old in enumerate(permutation):
            position[old] = new
    indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
    width = 0
    for major in range(size):
        for p in range(indptr[major], indptr[major + 1]):
            if data[p] != 0.0:
                width = max(width, abs(position[major] - position[indices[p]]))
    return width


# ---------------------------------------------------------------------------
# Orderings
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPCHOL-003")
def _bfs_levels(
    adjacency: Sequence[Sequence[int]], root: int
) -> tuple[list[list[int]], list[int]]:
    """Return the level sets of the breadth-first search from ``root``.

    Args:
        adjacency: Neighbour lists.
        root: Start node.

    Returns:
        ``(levels, component)``: the nodes of each level in visiting order and
        the flat list of the component.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    seen = {root}
    levels = [[root]]
    while True:
        following: list[int] = []
        for node in levels[-1]:
            for other in adjacency[node]:
                if other not in seen:
                    seen.add(other)
                    following.append(other)
        if not following:
            break
        levels.append(following)
    return levels, [node for level in levels for node in level]


@_equation("EQ-LINALG-SPCHOL-003")
def _pseudo_peripheral(adjacency: Sequence[Sequence[int]], start: int) -> int:
    """Return a pseudo-peripheral node of the component of ``start``.

    A pseudo-peripheral node iteration of the kind attributed to George and Liu
    (classical, not read): from a node ``r`` take the last level of its
    breadth-first search, pick the node of least degree (least index among
    ties), and repeat while the number of levels grows.

    Args:
        adjacency: Neighbour lists.
        start: A node of the component.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    root = start
    levels, _ = _bfs_levels(adjacency, root)
    while True:
        last = levels[-1]
        candidate = min(last, key=lambda node: (len(adjacency[node]), node))
        new_levels, _ = _bfs_levels(adjacency, candidate)
        if len(new_levels) > len(levels):
            root, levels = candidate, new_levels
        else:
            return root


@_equation("EQ-LINALG-SPCHOL-003")
@_scientific_method(
    "uncertis.reverse_cuthill_mckee",
    operation="numerics.linalg.bandwidth_reducing_ordering",
)
def reverse_cuthill_mckee(matrix: CSRMatrix | CSCMatrix) -> tuple[int, ...]:
    """Return the reverse Cuthill-McKee ordering of a symmetric pattern.

    For each connected component (taken in increasing order of its smallest
    index) a pseudo-peripheral start node is found by that iteration
    and the nodes are numbered breadth first, the unvisited neighbours of a
    node in increasing order of ``(degree, index)``; the whole sequence is then
    reversed. The result is deterministic.

    Args:
        matrix: A square symmetric sparse matrix (only the pattern of the
            nonzero entries is used).

    Returns:
        The permutation ``p`` with ``p[k]`` the original index at position
        ``k``.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If it is not square or not exactly symmetric (the ordering
            of a nonsymmetric pattern is refused, not guessed).

    References:
        [EQ-LINALG-SPCHOL-003].

    """
    matrix = _check_matrix(matrix)
    size = matrix.shape[0]
    adjacency = _adjacency(matrix)
    visited = [False] * size
    order: list[int] = []
    for first in range(size):
        if visited[first]:
            continue
        root = _pseudo_peripheral(adjacency, first)
        visited[root] = True
        queue = [root]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            fresh = [other for other in adjacency[node] if not visited[other]]
            fresh.sort(key=lambda other: (len(adjacency[other]), other))
            for other in fresh:
                visited[other] = True
            queue.extend(fresh)
        order.extend(queue)
    order.reverse()
    return tuple(order)


@_equation("EQ-LINALG-SPCHOL-003")
@_scientific_method(
    "uncertis.minimum_degree_ordering",
    operation="numerics.linalg.fill_reducing_ordering",
)
def minimum_degree_ordering(matrix: CSRMatrix | CSCMatrix) -> tuple[int, ...]:
    """Return a minimum-degree ordering by explicit graph elimination.

    The node of least current degree is eliminated (least index among ties)
    and its neighbours are joined into a clique; degrees are those of the
    elimination graph, so the number of edges added is exactly the fill-in of
    the factorization in this order. The elimination graph is stored
    explicitly (no quotient graph, no approximate degree), which keeps the
    rule auditable; the time is proportional to the sum of the squared clique
    sizes (about the LDL' flop count of the resulting ordering).

    Args:
        matrix: A square symmetric sparse matrix (only the pattern of the
            nonzero entries is used).

    Returns:
        The permutation ``p`` with ``p[k]`` the original index eliminated
        ``k``-th.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If it is not square or not exactly symmetric (the ordering
            of a nonsymmetric pattern is refused, not guessed).

    References:
        [EQ-LINALG-SPCHOL-003].

    """
    matrix = _check_matrix(matrix)
    size = matrix.shape[0]
    graph = [set(neighbours) for neighbours in _adjacency(matrix)]
    heap = [(len(graph[node]), node) for node in range(size)]
    heapq.heapify(heap)
    done = [False] * size
    order: list[int] = []
    while heap:
        degree, node = heapq.heappop(heap)
        if done[node] or degree != len(graph[node]):
            continue
        done[node] = True
        order.append(node)
        clique = graph[node]
        graph[node] = set()
        for other in clique:
            neighbours = graph[other]
            neighbours.discard(node)
            neighbours |= clique
            neighbours.discard(other)
        for other in clique:
            heapq.heappush(heap, (len(graph[other]), other))
    return tuple(order)


# ---------------------------------------------------------------------------
# Symbolic phase
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPCHOL-001")
def _permuted_upper(
    matrix: CSRMatrix | CSCMatrix, permutation: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Return the upper triangle of ``P A P'`` by columns (CSC arrays).

    Args:
        matrix: A checked symmetric matrix.
        permutation: ``p`` with ``B_ij = A_(p_i p_j)``.

    Returns:
        ``(indptr, indices, data)`` of the upper triangle including the
        diagonal; off-diagonal explicit zeros are dropped, the diagonal is kept
        as stored (a missing one reads as zero in the numeric phase).
        Row indices inside a column are NOT sorted.

    References:
        [EQ-LINALG-SPCHOL-001]. No equation is evaluated.

    """
    size = matrix.shape[0]
    position = [0] * size
    for new, old in enumerate(permutation):
        position[old] = new
    columns_rows: list[list[int]] = [[] for _ in range(size)]
    columns_data: list[list[float]] = [[] for _ in range(size)]
    indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
    for major in range(size):
        pm = position[major]
        for p in range(indptr[major], indptr[major + 1]):
            pn = position[indices[p]]
            value = data[p]
            if pn > pm or (value == 0.0 and pn != pm):
                continue
            # pn <= pm: the entry belongs to column pm of the upper triangle
            columns_rows[pm].append(pn)
            columns_data[pm].append(value)
    pointer = [0]
    flat_rows: list[int] = []
    flat_data: list[float] = []
    for k in range(size):
        flat_rows.extend(columns_rows[k])
        flat_data.extend(columns_data[k])
        pointer.append(len(flat_rows))
    return tuple(pointer), tuple(flat_rows), tuple(flat_data)


@_equation("EQ-LINALG-SPCHOL-001")
def _tree(size: int, up_ptr: Sequence[int], up_idx: Sequence[int]) -> list[int]:
    """Return the elimination tree parents by path compression.

    The algorithm is the one attributed to Liu (classical, not read).

    Args:
        size: ``n``.
        up_ptr: Column pointers of the upper triangle.
        up_idx: Row indices of the upper triangle.

    Returns:
        ``parent`` with ``-1`` at the roots.

    References:
        [EQ-LINALG-SPCHOL-001].

    """
    parent = [-1] * size
    ancestor = [-1] * size
    for k in range(size):
        for p in range(up_ptr[k], up_ptr[k + 1]):
            node = up_idx[p]
            while node != -1 and node < k:
                following = ancestor[node]
                ancestor[node] = k
                if following == -1:
                    parent[node] = k
                node = following
    return parent


@_equation("EQ-LINALG-SPCHOL-001")
def _reach(
    k: int,
    up_ptr: Sequence[int],
    up_idx: Sequence[int],
    parent: Sequence[int],
    mark: list[int],
) -> list[int]:
    """Return the row pattern of ``L`` in row ``k`` in topological order.

    The nonzero columns of row ``k`` of ``L`` are the nodes reached from the
    entries of column ``k`` of the upper triangle by climbing the elimination
    tree until a node already marked for ``k``; a node is listed after every
    one of its descendants that is listed.

    Args:
        k: Row index.
        up_ptr: Column pointers of the upper triangle.
        up_idx: Row indices of the upper triangle.
        parent: Elimination tree.
        mark: Work array (entry ``i`` equal to ``k`` means visited); updated.

    Returns:
        The columns ``i < k`` with ``L_ki != 0``, descendants first.

    References:
        [EQ-LINALG-SPCHOL-001].

    """
    mark[k] = k
    segments: list[list[int]] = []
    for p in range(up_ptr[k], up_ptr[k + 1]):
        node = up_idx[p]
        if node >= k:
            continue
        path: list[int] = []
        while mark[node] != k:
            path.append(node)
            mark[node] = k
            node = parent[node]
        if path:
            segments.append(path)
    pattern: list[int] = []
    for path in reversed(segments):
        pattern.extend(path)
    return pattern


@dataclass(frozen=True, slots=True)
class SymbolicFactorization:
    """Ordering, elimination tree and fill pattern of a Cholesky factor.

    Everything here is computed from the nonzero pattern alone, before any
    numeric value is used [EQ-LINALG-SPCHOL-001].

    Attributes:
        size: ``n``.
        ordering: Label of the ordering (``"natural"``, ``"rcm"``,
            ``"min_degree"`` or ``"given"``).
        permutation: ``p`` with ``B_ij = A_(p_i p_j)``.
        parent: Elimination tree of ``B`` (``-1`` at a root).
        column_counts: ``c_j``, the number of entries of column ``j`` of ``L``
            strictly below the diagonal.
        pattern_indptr: Column pointers of the strictly lower pattern of ``L``.
        pattern_indices: Its row indices, increasing in each column.
        nnz_lower_a: Entries of the lower triangle of ``B`` counting the
            diagonal as ``n`` (the off-diagonal ones are counted by their
            nonzero entries).
        nnz_factor: ``n + sum c_j``, the stored entries of ``L``.
        fill_in: ``nnz_factor - nnz_lower_a``.
        flops_cholesky: ``sum (c_j^2 + 2 c_j) + n``: multiplications, additions,
            subtractions, divisions and square roots of the up-looking
            algorithm; a multiply-add counts 2.
        flops_ldl: ``sum (c_j^2 + 2 c_j)``: the same without the square roots.
        upper_indptr: Column pointers of the upper triangle of ``B`` that the
            pattern was built from (the reuse check).
        upper_indices: Its row indices.

    References:
        [EQ-LINALG-SPCHOL-001], [EQ-LINALG-SPCHOL-002].

    """

    size: int
    ordering: str
    permutation: tuple[int, ...]
    parent: tuple[int, ...]
    column_counts: tuple[int, ...]
    pattern_indptr: tuple[int, ...]
    pattern_indices: tuple[int, ...]
    nnz_lower_a: int
    nnz_factor: int
    fill_in: int
    flops_cholesky: int
    flops_ldl: int
    upper_indptr: tuple[int, ...]
    upper_indices: tuple[int, ...]


@_equation("EQ-LINALG-SPCHOL-001")
def _symbolic(
    matrix: CSRMatrix | CSCMatrix, label: str, permutation: tuple[int, ...]
) -> tuple[SymbolicFactorization, tuple[float, ...]]:
    """Run the symbolic phase for an already chosen permutation.

    Args:
        matrix: A checked symmetric matrix.
        label: Ordering label.
        permutation: The permutation.

    Returns:
        The :class:`SymbolicFactorization` and the numeric values of the
        permuted upper triangle (parallel to its ``upper_indices``).

    References:
        [EQ-LINALG-SPCHOL-001].

    """
    size = matrix.shape[0]
    up_ptr, up_idx, up_val = _permuted_upper(matrix, permutation)
    parent = _tree(size, up_ptr, up_idx)
    mark = [-1] * size
    rows_of_column: list[list[int]] = [[] for _ in range(size)]
    for k in range(size):
        for i in _reach(k, up_ptr, up_idx, parent, mark):
            rows_of_column[i].append(k)
    counts = tuple(len(rows) for rows in rows_of_column)
    pointer = [0]
    flat: list[int] = []
    for rows in rows_of_column:
        flat.extend(rows)
        pointer.append(len(flat))
    off_diagonal = sum(
        1 for k in range(size) for p in range(up_ptr[k], up_ptr[k + 1]) if up_idx[p] < k
    )
    nnz_lower_a = size + off_diagonal
    nnz_factor = size + len(flat)
    ldl = sum(c * c + 2 * c for c in counts)
    symbolic = SymbolicFactorization(
        size=size,
        ordering=label,
        permutation=permutation,
        parent=tuple(parent),
        column_counts=counts,
        pattern_indptr=tuple(pointer),
        pattern_indices=tuple(flat),
        nnz_lower_a=nnz_lower_a,
        nnz_factor=nnz_factor,
        fill_in=nnz_factor - nnz_lower_a,
        flops_cholesky=ldl + size,
        flops_ldl=ldl,
        upper_indptr=up_ptr,
        upper_indices=up_idx,
    )
    return symbolic, up_val


@_equation("EQ-LINALG-SPCHOL-001")
@_scientific_method(
    "uncertis.elimination_tree", operation="numerics.linalg.symbolic_factorization"
)
def elimination_tree(
    matrix: CSRMatrix | CSCMatrix, permutation: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Return the elimination tree of ``P A P'`` (``-1`` marks a root).

    The parent of ``j`` is the smallest row index ``i > j`` with ``L_ij != 0``
    in the Cholesky factor, computed from the pattern of ``A`` alone by the
    path-compression algorithm attributed to Liu (classical, not read),
    without forming ``L``.

    Args:
        matrix: A square symmetric sparse matrix.
        permutation: Optional ordering permutation (default natural).

    Returns:
        ``parent`` as a tuple of length ``n``.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If it is not square, not exactly symmetric, or
            ``permutation`` is not a permutation.

    References:
        [EQ-LINALG-SPCHOL-001].

    """
    checked = _check_matrix(matrix)
    size = checked.shape[0]
    _, perm = _resolve_ordering(
        checked, tuple(range(size)) if permutation is None else tuple(permutation)
    )
    up_ptr, up_idx, _ = _permuted_upper(checked, perm)
    return tuple(_tree(size, up_ptr, up_idx))


@_equation("EQ-LINALG-SPCHOL-001")
@_equation("EQ-LINALG-SPCHOL-003")
@_scientific_method(
    "uncertis.symbolic_cholesky", operation="numerics.linalg.symbolic_factorization"
)
def symbolic_cholesky(
    matrix: CSRMatrix | CSCMatrix, ordering: OrderingSpec = "rcm"
) -> SymbolicFactorization:
    """Return the symbolic factorization of a symmetric sparse matrix.

    Args:
        matrix: A square, exactly symmetric sparse matrix.
        ordering: ``"natural"``, ``"rcm"`` (default), ``"min_degree"`` or a
            permutation of ``range(n)``.

    Returns:
        A :class:`SymbolicFactorization`: the exact pattern of the Cholesky
        factor (and of the unit factor of the LDL' factorization) of the
        permuted matrix, whatever the values, assuming no exact numerical
        cancellation (a value that cancels to zero stays in the pattern).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square or exactly symmetric, or the
            ordering is unknown or not a permutation.

    References:
        [EQ-LINALG-SPCHOL-001], [EQ-LINALG-SPCHOL-003].

    """
    checked = _check_matrix(matrix)
    label, perm = _resolve_ordering(checked, ordering)
    return _symbolic(checked, label, perm)[0]


# ---------------------------------------------------------------------------
# Triangular factor storage and solves
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPCHOL-002")
def _factor_layout(
    symbolic: SymbolicFactorization,
) -> tuple[list[int], list[int]]:
    """Return the column pointers and row indices of ``L`` with its diagonal.

    Args:
        symbolic: The symbolic factorization.

    Returns:
        ``(indptr, indices)``: column ``j`` holds the diagonal ``j`` first and
        then the rows of its strictly lower pattern.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    size = symbolic.size
    pattern_ptr, pattern_idx = symbolic.pattern_indptr, symbolic.pattern_indices
    pointer = [0] * (size + 1)
    index: list[int] = []
    for j in range(size):
        index.append(j)
        index.extend(pattern_idx[pattern_ptr[j] : pattern_ptr[j + 1]])
        pointer[j + 1] = len(index)
    return pointer, index


@_equation("EQ-LINALG-SPCHOL-002")
def _triangular_solve(
    size: int,
    permutation: Sequence[int],
    pointer: Sequence[int],
    index: Sequence[int],
    values: Sequence[float],
    diagonal: Sequence[float] | None,
    rhs: Sequence[float],
) -> list[float]:
    """Solve ``P' L (D) L' P x = rhs`` for a stored lower factor.

    ``L`` is stored by columns with the diagonal entry first. For a Cholesky
    factor ``diagonal`` is ``None`` and the stored diagonal is used; for the LDL'
    factor the stored diagonal is one and ``diagonal`` holds ``D``.

    Args:
        size: ``n``.
        permutation: The ordering permutation.
        pointer: Column pointers.
        index: Row indices.
        values: Entries.
        diagonal: ``D`` or ``None``.
        rhs: Right-hand side in the original ordering.

    Returns:
        The solution in the original ordering.

    References:
        [EQ-LINALG-SPCHOL-002].

    """
    y = [rhs[permutation[k]] for k in range(size)]
    for j in range(size):
        start = pointer[j]
        yj = y[j] / values[start]
        y[j] = yj
        for p in range(start + 1, pointer[j + 1]):
            y[index[p]] -= values[p] * yj
    if diagonal is not None:
        for j in range(size):
            y[j] /= diagonal[j]
    for j in range(size - 1, -1, -1):
        start = pointer[j]
        total = y[j]
        for p in range(start + 1, pointer[j + 1]):
            total -= values[p] * y[index[p]]
        y[j] = total / values[start]
    result = [0.0] * size
    for k in range(size):
        result[permutation[k]] = y[k]
    return result


@_equation("EQ-LINALG-SPCHOL-002")
def _lower_matrix(
    size: int,
    pointer: Sequence[int],
    index: Sequence[int],
    values: Sequence[float],
) -> CSCMatrix:
    """Return the stored lower factor as a :class:`CSCMatrix`.

    Args:
        size: ``n``.
        pointer: Column pointers.
        index: Row indices.
        values: Entries.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    return CSCMatrix((size, size), pointer, index, values)


# ---------------------------------------------------------------------------
# Cholesky
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SparseCholeskyFactorization:
    """Result of :func:`sparse_cholesky`: ``P A P' = L L'`` or a refusal.

    Attributes:
        status: ``"converged"`` (the factorization completed and every pivot
            was accepted), ``"singular"`` (a pivot was not above the
            threshold: the matrix is not numerically positive definite) or
            ``"nonfinite"`` (a pivot was not finite).
        converged: ``status == "converged"``.
        symbolic: The :class:`SymbolicFactorization` used.
        size: ``n``.
        nnz: Stored entries of ``L`` (diagonal included); ``0`` if failed.
        fill_in: ``nnz`` minus the lower-triangle entries of the permuted
            matrix.
        flops: Operations counted during the numeric phase (equals
            ``symbolic.flops_cholesky`` when it completed; the count up to
            the failure otherwise).
        failed_column: Position ``k`` of the first refused pivot in the
            permuted matrix, or ``-1``.
        failed_index: The original index ``permutation[k]``, or ``-1``.
        failed_pivot: The value of the refused pivot ``d_k`` (before the
            square root), or ``nan``.
        pivot_tolerance: The relative threshold used.
        min_pivot_ratio: Smallest ``d_k / A_kk`` over the accepted pivots
            (``inf`` for an empty matrix): a ratio near ``pivot_tolerance``
            warns of near singularity.
        solve_flops: Operations of one ``solve``: ``4 sum c_j + 2 n``.
        factor_indptr: Column pointers of ``L`` (empty if failed).
        factor_indices: Row indices of ``L`` (the diagonal first in each column).
        factor_data: Entries of ``L``.

    References:
        [EQ-LINALG-SPCHOL-002].

    """

    status: str
    converged: bool
    symbolic: SymbolicFactorization
    size: int
    nnz: int
    fill_in: int
    flops: int
    failed_column: int
    failed_index: int
    failed_pivot: float
    pivot_tolerance: float
    min_pivot_ratio: float
    solve_flops: int
    factor_indptr: tuple[int, ...]
    factor_indices: tuple[int, ...]
    factor_data: tuple[float, ...]

    @_equation("EQ-LINALG-SPCHOL-002")
    def lower(self) -> CSCMatrix:
        """Return ``L`` (permuted ordering) as a :class:`CSCMatrix`.

        Raises:
            SparseFactorizationError: If the factorization did not complete.

        References:
            [EQ-LINALG-SPCHOL-002].

        """
        self._require_converged()
        return _lower_matrix(
            self.size, self.factor_indptr, self.factor_indices, self.factor_data
        )

    @_equation("EQ-LINALG-SPCHOL-002")
    def _require_converged(self) -> None:
        """Raise unless the factorization completed.

        Raises:
            SparseFactorizationError: If ``status`` is not ``"converged"``.

        References:
            [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

        """
        if self.status != "converged":
            raise SparseFactorizationError(
                f"the factorization did not complete (status {self.status!r}, "
                f"pivot {self.failed_pivot!r} at original index "
                f"{self.failed_index}); the matrix is not positive definite "
                "to the pivot tolerance"
            )

    @_equation("EQ-LINALG-SPCHOL-002")
    def solve(self, rhs: Sequence[float]) -> list[float]:
        """Solve ``A x = rhs`` by a forward and a back substitution.

        Args:
            rhs: Right-hand side of length ``n``, finite.

        Returns:
            ``x`` in the original ordering.

        Raises:
            SparseFactorizationError: If the factorization did not complete.
            ValueError: If ``rhs`` has the wrong length or a nonfinite entry.

        References:
            [EQ-LINALG-SPCHOL-002].

        """
        self._require_converged()
        return _triangular_solve(
            self.size,
            self.symbolic.permutation,
            self.factor_indptr,
            self.factor_indices,
            self.factor_data,
            None,
            _check_rhs(rhs, self.size),
        )

    @_equation("EQ-LINALG-SPCHOL-002")
    def solve_many(self, columns: Sequence[Sequence[float]]) -> list[list[float]]:
        """Solve for several right-hand sides, in the given order.

        Args:
            columns: Right-hand sides, each of length ``n``.

        Returns:
            The solutions in the same order.

        Raises:
            SparseFactorizationError: If the factorization did not complete.
            ValueError: As for :meth:`solve`.

        References:
            [EQ-LINALG-SPCHOL-002].

        """
        return [self.solve(column) for column in columns]


@_equation("EQ-LINALG-SPCHOL-002")
def _numeric_cholesky(
    symbolic: SymbolicFactorization,
    up_val: Sequence[float],
    pivot_tolerance: float,
) -> SparseCholeskyFactorization:
    """Run the up-looking numeric phase on a known pattern.

    Row ``k`` of ``L`` is the solution of ``L[:k, :k] l = B[:k, k]`` restricted
    to its pattern, followed by ``L_kk = sqrt(B_kk - l'l)``.

    Args:
        symbolic: The symbolic factorization.
        up_val: Values of the permuted upper triangle, parallel to
            ``symbolic.upper_indices``.
        pivot_tolerance: Relative threshold on the pivots.

    References:
        [EQ-LINALG-SPCHOL-002].

    """
    size = symbolic.size
    pointer, index = _factor_layout(symbolic)
    values = [0.0] * len(index)
    fill = list(pointer[:size])  # next free slot of each column (diagonal first)
    parent = symbolic.parent
    up_ptr, up_idx = symbolic.upper_indptr, symbolic.upper_indices
    mark = [-1] * size
    work = [0.0] * size
    flops = 0
    min_ratio = math.inf
    status = "converged"
    failed_k = -1
    failed_d = math.nan
    for k in range(size):
        diag_entry = 0.0
        for p in range(up_ptr[k], up_ptr[k + 1]):
            if up_idx[p] == k:
                diag_entry = up_val[p]
            else:
                work[up_idx[p]] = up_val[p]
        d = diag_entry
        for i in _reach(k, up_ptr, up_idx, parent, mark):
            lki = work[i] / values[pointer[i]]
            work[i] = 0.0
            for p in range(pointer[i] + 1, fill[i]):
                work[index[p]] -= values[p] * lki
            flops += 3 + 2 * (fill[i] - pointer[i] - 1)
            d -= lki * lki
            values[fill[i]] = lki
            fill[i] += 1
        if not math.isfinite(d):
            status, failed_k, failed_d = "nonfinite", k, d
            break
        if not d > pivot_tolerance * diag_entry:
            status, failed_k, failed_d = "singular", k, d
            break
        min_ratio = min(min_ratio, d / diag_entry)
        values[fill[k]] = math.sqrt(d)
        fill[k] += 1
        flops += 1
    converged = status == "converged"
    counts_sum = sum(symbolic.column_counts)
    return SparseCholeskyFactorization(
        status=status,
        converged=converged,
        symbolic=symbolic,
        size=size,
        nnz=symbolic.nnz_factor if converged else 0,
        fill_in=symbolic.fill_in,
        flops=flops,
        failed_column=failed_k,
        failed_index=symbolic.permutation[failed_k] if failed_k >= 0 else -1,
        failed_pivot=failed_d,
        pivot_tolerance=pivot_tolerance,
        min_pivot_ratio=min_ratio,
        solve_flops=4 * counts_sum + 2 * size,
        factor_indptr=tuple(pointer) if converged else (),
        factor_indices=tuple(index) if converged else (),
        factor_data=tuple(values) if converged else (),
    )


@_equation("EQ-LINALG-SPCHOL-002")
def _check_tolerance(value: float) -> float:
    """Return ``value`` as a float in ``[0, 1)``.

    Args:
        value: The pivot tolerance.

    Raises:
        ValueError: If it is not finite or outside ``[0, 1)``.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    tol = float(value)
    if not (math.isfinite(tol) and 0.0 <= tol < 1.0):
        raise ValueError("pivot_tolerance must be finite and in [0, 1)")
    return tol


@_equation("EQ-LINALG-SPCHOL-001")
@_equation("EQ-LINALG-SPCHOL-002")
@_scientific_method(
    "uncertis.sparse_cholesky", operation="numerics.linalg.factor_sparse_symmetric"
)
def sparse_cholesky(
    matrix: CSRMatrix | CSCMatrix,
    ordering: OrderingSpec = "rcm",
    *,
    pivot_tolerance: float = _DEFAULT_PIVOT_TOLERANCE,
    symbolic: SymbolicFactorization | None = None,
) -> SparseCholeskyFactorization:
    """Factor a symmetric positive definite sparse matrix, ``P A P' = L L'``.

    The pattern of ``L`` is computed first (:func:`symbolic_cholesky`), then the
    values by an up-looking method. A pivot ``d_k = B_kk - sum_j L_kj^2`` is
    accepted when ``d_k > pivot_tolerance * B_kk``; otherwise the result has
    status ``"singular"`` (or ``"nonfinite"``) and no factor. Nothing is added
    to the diagonal.

    Args:
        matrix: A square, exactly symmetric sparse matrix.
        ordering: ``"natural"``, ``"rcm"`` (default), ``"min_degree"`` or a
            permutation. Ignored when ``symbolic`` is given.
        pivot_tolerance: Relative pivot threshold in ``[0, 1)``; ``0`` only
            demands a positive pivot. The default ``1e-12`` refuses a matrix
            whose pivot lost twelve digits to cancellation.
        symbolic: A symbolic factorization of a matrix with the same nonzero
            pattern (symbolic reuse); refused if the pattern differs.

    Returns:
        A :class:`SparseCholeskyFactorization`.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square or not exactly symmetric, the
            ordering is invalid, the tolerance is invalid or ``symbolic`` does
            not match the pattern of ``matrix``.

    References:
        [EQ-LINALG-SPCHOL-001], [EQ-LINALG-SPCHOL-002].

    """
    tol = _check_tolerance(pivot_tolerance)
    checked = _check_matrix(matrix)
    if symbolic is None:
        label, perm = _resolve_ordering(checked, ordering)
        sym, up_val = _symbolic(checked, label, perm)
    else:
        sym = symbolic
        if sym.size != checked.shape[0]:
            raise ValueError(
                f"symbolic is for a matrix of order {sym.size}, not {checked.shape[0]}"
            )
        up_ptr, up_idx, up_val = _permuted_upper(checked, sym.permutation)
        if up_ptr != sym.upper_indptr or up_idx != sym.upper_indices:
            raise ValueError("symbolic does not match the pattern of the matrix")
    return _numeric_cholesky(sym, up_val, tol)


# ---------------------------------------------------------------------------
# Quasi-definite LDL'
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SparseLDLFactorization:
    """Result of :func:`sparse_ldl_quasidefinite`: ``P K P' = L D L'``.

    Attributes:
        status: ``"converged"``, ``"invalid_structure"`` (the matrix is not
            quasi-definite: a diagonal block has a pivot that is zero,
            negative or not finite, see ``reason``), ``"singular"`` (a block
            or LDL' pivot is positive but not above the relative threshold, or
            an LDL' pivot has the wrong sign) or ``"nonfinite"``.
        converged: ``status == "converged"``.
        reason: A sentence naming the refusal (empty when converged).
        symbolic: The :class:`SymbolicFactorization` of the whole matrix.
        size: ``n + m``.
        primal_size: ``n``, the order of the block ``H``.
        inertia: ``(positive, negative, zero)`` counts of the pivots; for a
            completed factorization of a quasi-definite matrix
            ``(n, m, 0)`` (Sylvester's law of inertia).
        blocks_certified: Whether ``H`` and ``D2`` were proved positive definite
            by their own Cholesky factorizations (``check_blocks=True``).
        nnz: Stored entries of ``L`` with its unit diagonal; ``0`` if failed.
        fill_in: As for the Cholesky factorization.
        flops: Operations counted in the numeric phase.
        failed_column: Position of the refused pivot, or ``-1``.
        failed_index: Its original index, or ``-1``.
        failed_pivot: Its value, or ``nan``.
        pivot_tolerance: The relative threshold used.
        min_pivot_ratio: Smallest ``|d_k| / |K_kk|`` over the accepted pivots.
        solve_flops: Operations of one ``solve``: ``4 sum c_j + 3 n``.
        diagonal: ``D`` (permuted ordering), empty if failed.
        factor_indptr: Column pointers of ``L`` (unit diagonal first).
        factor_indices: Row indices of ``L``.
        factor_data: Entries of ``L``.

    References:
        [EQ-LINALG-SPCHOL-004].

    """

    status: str
    converged: bool
    reason: str
    symbolic: SymbolicFactorization
    size: int
    primal_size: int
    inertia: tuple[int, int, int]
    blocks_certified: bool
    nnz: int
    fill_in: int
    flops: int
    failed_column: int
    failed_index: int
    failed_pivot: float
    pivot_tolerance: float
    min_pivot_ratio: float
    solve_flops: int
    diagonal: tuple[float, ...]
    factor_indptr: tuple[int, ...]
    factor_indices: tuple[int, ...]
    factor_data: tuple[float, ...]

    @_equation("EQ-LINALG-SPCHOL-004")
    def lower(self) -> CSCMatrix:
        """Return the unit lower factor ``L`` (permuted ordering) as a CSC matrix.

        Raises:
            SparseFactorizationError: If the factorization did not complete.

        References:
            [EQ-LINALG-SPCHOL-004].

        """
        self._require_converged()
        return _lower_matrix(
            self.size, self.factor_indptr, self.factor_indices, self.factor_data
        )

    @_equation("EQ-LINALG-SPCHOL-004")
    def _require_converged(self) -> None:
        """Raise unless the factorization completed.

        Raises:
            SparseFactorizationError: If ``status`` is not ``"converged"``.

        References:
            [EQ-LINALG-SPCHOL-004]. No equation is evaluated.

        """
        if self.status != "converged":
            raise SparseFactorizationError(
                f"the factorization did not complete (status {self.status!r}): "
                f"{self.reason}"
            )

    @_equation("EQ-LINALG-SPCHOL-004")
    def solve(self, rhs: Sequence[float]) -> list[float]:
        """Solve ``K z = rhs`` (``z = (x, lambda)`` for a KKT matrix).

        Args:
            rhs: Right-hand side of length ``n + m``, finite.

        Returns:
            The solution in the original ordering.

        Raises:
            SparseFactorizationError: If the factorization did not complete.
            ValueError: If ``rhs`` has the wrong length or a nonfinite entry.

        References:
            [EQ-LINALG-SPCHOL-004].

        """
        self._require_converged()
        return _triangular_solve(
            self.size,
            self.symbolic.permutation,
            self.factor_indptr,
            self.factor_indices,
            self.factor_data,
            self.diagonal,
            _check_rhs(rhs, self.size),
        )

    @_equation("EQ-LINALG-SPCHOL-004")
    def solve_many(self, columns: Sequence[Sequence[float]]) -> list[list[float]]:
        """Solve for several right-hand sides, in the given order.

        Args:
            columns: Right-hand sides, each of length ``n + m``.

        Returns:
            The solutions in the same order.

        Raises:
            SparseFactorizationError: If the factorization did not complete.
            ValueError: As for :meth:`solve`.

        References:
            [EQ-LINALG-SPCHOL-004].

        """
        return [self.solve(column) for column in columns]


@_equation("EQ-LINALG-SPCHOL-004")
def _restrict(permutation: Sequence[int], low: int, high: int) -> tuple[int, ...]:
    """Return the order of ``permutation`` restricted to ``[low, high)``, shifted.

    Args:
        permutation: A permutation of ``range(n + m)``.
        low: First index kept.
        high: One past the last index kept.

    References:
        [EQ-LINALG-SPCHOL-004]. No equation is evaluated.

    """
    return tuple(p - low for p in permutation if low <= p < high)


@_equation("EQ-LINALG-SPCHOL-004")
def _refused(
    symbolic: SymbolicFactorization,
    primal_size: int,
    status: str,
    reason: str,
    tolerance: float,
    certified: bool,
) -> SparseLDLFactorization:
    """Build a refusal result with no factor.

    Args:
        symbolic: The symbolic factorization.
        primal_size: ``n``.
        status: The status string.
        reason: The sentence naming the refusal.
        tolerance: The pivot tolerance.
        certified: Whether the blocks were certified.

    References:
        [EQ-LINALG-SPCHOL-004]. No equation is evaluated.

    """
    return SparseLDLFactorization(
        status=status,
        converged=False,
        reason=reason,
        symbolic=symbolic,
        size=symbolic.size,
        primal_size=primal_size,
        inertia=(0, 0, 0),
        blocks_certified=certified,
        nnz=0,
        fill_in=symbolic.fill_in,
        flops=0,
        failed_column=-1,
        failed_index=-1,
        failed_pivot=math.nan,
        pivot_tolerance=tolerance,
        min_pivot_ratio=math.inf,
        solve_flops=0,
        diagonal=(),
        factor_indptr=(),
        factor_indices=(),
        factor_data=(),
    )


@_equation("EQ-LINALG-SPCHOL-004")
@_scientific_method(
    "uncertis.sparse_ldl_quasidefinite",
    operation="numerics.linalg.factor_sparse_symmetric",
)
def sparse_ldl_quasidefinite(
    matrix: CSRMatrix | CSCMatrix,
    primal_size: int,
    ordering: OrderingSpec = "rcm",
    *,
    pivot_tolerance: float = _DEFAULT_PIVOT_TOLERANCE,
    check_blocks: bool = True,
) -> SparseLDLFactorization:
    """Factor a quasi-definite matrix ``K = [H A'; A -D2]`` as ``P K P' = L D L'``.

    ``H`` (the leading ``primal_size`` block) and ``D2`` (the negative of the
    trailing block) must be symmetric positive definite; then every symmetric
    permutation of ``K`` has an ``L D L'`` factorization with ``D`` diagonal, the
    pivot of a primal variable positive and that of a dual variable negative
    [EQ-LINALG-SPCHOL-004], so the ordering is static and no pivoting happens.
    With ``check_blocks=True`` the two blocks are factored first (in the
    restriction of the same ordering) by :func:`sparse_cholesky`; a block that
    has a pivot that is zero, negative or not finite refuses the matrix with
    status ``"invalid_structure"`` (it is not positive definite); a block whose
    pivot is positive but not above ``pivot_tolerance`` times its diagonal
    entry refuses with ``"singular"`` and a reason naming the tolerance and the
    index. A pivot of the LDL' of the wrong sign or below
    ``pivot_tolerance * |K_kk|`` also refuses with ``"singular"``; with
    certified blocks this can only come from rounding, so in practice it is seen
    with ``check_blocks=False``.

    Args:
        matrix: A square, exactly symmetric sparse matrix.
        primal_size: ``n``, the order of ``H`` (``0 <= n <= size``).
        ordering: ``"natural"``, ``"rcm"`` (default), ``"min_degree"`` or a
            permutation of ``range(n + m)``.
        pivot_tolerance: Relative pivot threshold in ``[0, 1)``.
        check_blocks: Certify ``H`` and ``D2`` by their Cholesky factors.

    Returns:
        A :class:`SparseLDLFactorization`; its ``inertia`` is ``(n, m, 0)`` when
        it completed.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix or ``primal_size`` is not
            an integer.
        ValueError: If the matrix is not square or exactly symmetric,
            ``primal_size`` is out of range, the ordering or tolerance is
            invalid.

    References:
        [EQ-LINALG-SPCHOL-004].

    """
    tol = _check_tolerance(pivot_tolerance)
    checked = _check_matrix(matrix)
    size = checked.shape[0]
    if isinstance(primal_size, bool) or not isinstance(primal_size, int):
        raise TypeError("primal_size must be an integer")
    if not 0 <= primal_size <= size:
        raise ValueError(f"primal_size must lie in [0, {size}]")
    label, perm = _resolve_ordering(checked, ordering)
    sym, up_val = _symbolic(checked, label, perm)
    certified = False
    if check_blocks:
        primal_ids = tuple(range(primal_size))
        dual_ids = tuple(range(primal_size, size))
        blocks = (
            ("primal block H", checked.submatrix(primal_ids, primal_ids), 0),
            (
                "dual block D2",
                checked.submatrix(dual_ids, dual_ids).scale(-1.0),
                primal_size,
            ),
        )
        for name, block, low in blocks:
            block_size = block.shape[0]
            restricted = _restrict(perm, low, low + block_size)
            result = sparse_cholesky(block, restricted, pivot_tolerance=tol)
            if not result.converged:
                original = result.failed_index + low
                if result.status == "singular" and result.failed_pivot > 0.0:
                    # positive but below the relative threshold: not a proof
                    # of indefiniteness
                    return _refused(
                        sym,
                        primal_size,
                        "singular",
                        f"the {name} failed the pivot test: the pivot "
                        f"{result.failed_pivot!r} at original index {original} "
                        f"is positive but not above pivot_tolerance={tol!r} "
                        "times the diagonal entry; not quasi-definite to the "
                        "pivot tolerance",
                        tol,
                        False,
                    )
                return _refused(
                    sym,
                    primal_size,
                    "invalid_structure",
                    f"not quasi-definite: the {name} is not positive definite "
                    f"(Cholesky status {result.status!r}, pivot "
                    f"{result.failed_pivot!r} at original index {original})",
                    tol,
                    False,
                )
        certified = True
    return _numeric_ldl(sym, up_val, primal_size, tol, certified)


@_equation("EQ-LINALG-SPCHOL-004")
def _numeric_ldl(
    symbolic: SymbolicFactorization,
    up_val: Sequence[float],
    primal_size: int,
    pivot_tolerance: float,
    certified: bool,
) -> SparseLDLFactorization:
    """Run the up-looking ``L D L'`` numeric phase with known pivot signs.

    Args:
        symbolic: The symbolic factorization.
        up_val: Values of the permuted upper triangle.
        primal_size: ``n``; the original index ``< n`` is a primal variable.
        pivot_tolerance: Relative threshold on ``|d_k|``.
        certified: Whether the blocks were certified.

    References:
        [EQ-LINALG-SPCHOL-004].

    """
    size = symbolic.size
    pointer, index = _factor_layout(symbolic)
    values = [0.0] * len(index)
    for j in range(size):
        values[pointer[j]] = 1.0
    fill = [pointer[j] + 1 for j in range(size)]
    diagonal = [0.0] * size
    parent = symbolic.parent
    up_ptr, up_idx = symbolic.upper_indptr, symbolic.upper_indices
    mark = [-1] * size
    work = [0.0] * size
    flops = 0
    min_ratio = math.inf
    status, reason = "converged", ""
    failed_k, failed_d = -1, math.nan
    positive = negative = 0
    for k in range(size):
        diag_entry = 0.0
        for p in range(up_ptr[k], up_ptr[k + 1]):
            if up_idx[p] == k:
                diag_entry = up_val[p]
            else:
                work[up_idx[p]] = up_val[p]
        d = diag_entry
        for i in _reach(k, up_ptr, up_idx, parent, mark):
            yi = work[i]
            work[i] = 0.0
            for p in range(pointer[i] + 1, fill[i]):
                work[index[p]] -= values[p] * yi
            flops += 3 + 2 * (fill[i] - pointer[i] - 1)
            lki = yi / diagonal[i]
            d -= lki * yi
            values[fill[i]] = lki
            fill[i] += 1
        sign = 1.0 if symbolic.permutation[k] < primal_size else -1.0
        if not math.isfinite(d):
            status, failed_k, failed_d = "nonfinite", k, d
            reason = "a pivot is not finite"
            break
        if not sign * d > pivot_tolerance * abs(diag_entry):
            status, failed_k, failed_d = "singular", k, d
            reason = (
                f"the pivot {d!r} of a {'primal' if sign > 0 else 'dual'} variable "
                "has the wrong sign or is below the threshold; the matrix is not "
                "quasi-definite to the pivot tolerance"
            )
            break
        if diag_entry != 0.0:
            min_ratio = min(min_ratio, abs(d) / abs(diag_entry))
        diagonal[k] = d
        if d > 0.0:
            positive += 1
        else:
            negative += 1
    converged = status == "converged"
    counts_sum = sum(symbolic.column_counts)
    return SparseLDLFactorization(
        status=status,
        converged=converged,
        reason=reason,
        symbolic=symbolic,
        size=size,
        primal_size=primal_size,
        inertia=(positive, negative, 0) if converged else (0, 0, 0),
        blocks_certified=certified,
        nnz=symbolic.nnz_factor if converged else 0,
        fill_in=symbolic.fill_in,
        flops=flops,
        failed_column=failed_k,
        failed_index=symbolic.permutation[failed_k] if failed_k >= 0 else -1,
        failed_pivot=failed_d,
        pivot_tolerance=pivot_tolerance,
        min_pivot_ratio=min_ratio,
        solve_flops=4 * counts_sum + 3 * size,
        diagonal=tuple(diagonal) if converged else (),
        factor_indptr=tuple(pointer) if converged else (),
        factor_indices=tuple(index) if converged else (),
        factor_data=tuple(values) if converged else (),
    )
