"""Smoothed-aggregation algebraic multigrid preconditioner on CSR matrices.

For a symmetric positive-definite sparse matrix ``A`` the function
:func:`smoothed_aggregation_amg` builds a hierarchy ``A_0 = A, A_1, ...`` and
returns an operator whose ``matvec`` applies ONE symmetric V-cycle to a
right-hand side from a zero initial guess, which is the action of a
symmetric positive-definite preconditioner ``M^-1`` [EQ-LINALG-AMG-003]. The
setup has the four classical parts of a smoothed-aggregation method:

1. strength of connection [EQ-LINALG-AMG-001]: ``j`` is a strong neighbour of
   ``i`` when ``|a_ij| >= theta sqrt(a_ii a_jj)``;
2. aggregation [EQ-LINALG-AMG-001]: a greedy partition of the nodes into
   aggregates (a root with all its strong neighbours, then leftovers joined
   to the strongest neighbouring aggregate, then the rest);
3. a smoothed prolongator [EQ-LINALG-AMG-002]: the piecewise-constant
   tentative prolongator ``P0`` (one entry ``1`` per row, in the column of the
   aggregate of the node) is smoothed by one damped-Jacobi step on the
   filtered matrix, ``P = (I - omega D_F^-1 A_F) P0``, where ``A_F`` is ``A``
   with the weak connections lumped onto the diagonal (so the row sums of
   ``A`` are kept) and ``omega = 4 / (3 rho)`` for an upper bound ``rho`` of
   the spectral radius of ``D_F^-1 A_F`` (the Gershgorin row-sum bound, which
   is an upper bound and not an estimate);
4. Galerkin coarse operators [EQ-LINALG-AMG-002]: ``A_{l+1} = P' A_l P``,
   symmetrized and with entries below a tiny relative threshold dropped.

The cycle uses ``sweeps`` forward Gauss-Seidel sweeps before and the same
number of backward sweeps after the coarse correction, which makes the
operator symmetric; on the coarsest level a dense Cholesky solve is used when
its size is at most ``max_coarse_size`` (at most ``MAX_COARSE_LIMIT``), else
one forward and one backward Gauss-Seidel sweep [EQ-LINALG-AMG-003]. The only
dense matrix of the module is the one of the coarsest level.

The result carries the conventions of the incomplete factorizations of
:mod:`uncertis.numerics.linalg.incomplete_factorization`: ``declared_property``
(``"spd"``), counters of forward and transposed applications, and the setup
cost as operation counts (:class:`AMGSetupCost`).

Common pitfalls:
    - The action is a solve, ``M^-1 r``. ``amg.matvec(r)`` is not ``M r``.
    - The matrix must be symmetric with a positive diagonal; both are checked.
      Positive definiteness of ``A`` is not checked and is not needed for the
      operator to be symmetric positive definite: in exact arithmetic every
      hierarchy that the setup accepts gives an SPD ``M^-1`` (every level
      matrix exactly symmetric with a positive diagonal, SPD coarsest solve;
      derivation in EQ-LINALG-AMG-003). The setup refuses a hierarchy whose
      coarse matrix has a non-positive diagonal (``ValueError`` naming the
      level) or whose coarsest matrix is not positive definite (dense
      Cholesky fails). For an indefinite ``A`` that passes, the operator is
      SPD but can be extremely ill-conditioned (condition numbers beyond
      1e20 were seen), so it is useless as a preconditioner.
    - If the hierarchy stops with a coarsest order above ``max_coarse_size``
      (stalled aggregation, a strength threshold that is too high, or
      ``max_levels``), the coarsest level is only smoothed: ``stalled`` is
      true and a ``RuntimeWarning`` is issued. With a stalled fine level the
      operator is plain symmetric Gauss-Seidel.
    - ``drop_tolerance`` above rounding level changes the coarse matrices;
      dropped pairs are compensated on the diagonal so that ``B <= A^-1``
      survives, at the price of a worse coarse operator.
    - The aggregation is greedy and depends on the node numbering, so two
      numberings of the same graph give different hierarchies.
    - Only scalar problems with the constant vector as the near-null space
      are supported: the prolongator reproduces the constant vector at the
      nodes where the row sum of ``A`` is zero and nowhere else. Elasticity
      (rigid-body modes) or convection-dominated problems are not covered.
    - The operator complexity (``sum nnz(A_l) / nnz(A_0)``) can grow on
      matrices with dense rows; read ``levels`` and ``setup_cost``.
    - The counts are operation counts of the declared algorithm, not
      timings.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002], [EQ-LINALG-AMG-003],
    [REF-GOLUB-VANLOAN-2013, Chapter 11] (classical, not read). The paper of
    Vanek, Mandel and Brezina (1996) on smoothed aggregation was not read.

"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real as _real
from uncertis.core._checks import known_number
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    cholesky,
    solve_lower,
    solve_upper,
    transpose,
)
from uncertis.numerics.linalg.operators import OperatorBase
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix

__all__ = [
    "MAX_COARSE_LIMIT",
    "AMGLevel",
    "AMGPreconditioner",
    "AMGSetupCost",
    "amg_aggregate",
    "amg_strength_of_connection",
    "smoothed_aggregation_amg",
]

MAX_COARSE_LIMIT = 1000
"""Largest allowed ``max_coarse_size``: the dense coarsest matrix has at most
``MAX_COARSE_LIMIT ** 2`` entries."""

_MIN_FILTERED_FRACTION = 0.1
"""A lumped diagonal not above this fraction of ``a_ii`` is replaced by ``a_ii``."""

_Rows = list[list[tuple[int, float]]]
"""A sparse matrix as a list of rows of ``(column, value)`` pairs."""


@dataclass(frozen=True, slots=True)
class AMGLevel:
    """Facts about one level of the hierarchy.

    Attributes:
        level: Level number, ``0`` for the fine matrix.
        size: Order ``n_l`` of ``A_l``.
        nnz: Stored entries of ``A_l``.
        strong_entries: Stored strong off-diagonal entries of ``A_l`` (``0``
            on the coarsest level, where no strength is computed).
        coarse_size: Number of aggregates (the order of ``A_{l+1}``), ``None``
            on the coarsest level.
        prolongator_nnz: Stored entries of ``P_l`` (``0`` on the coarsest
            level).
        omega: Damping ``omega`` of the prolongator smoother (``None`` on the
            coarsest level or when the prolongator is not smoothed).
        spectral_bound: The upper bound ``rho`` of the spectral radius of
            ``D_F^-1 A_F`` used for ``omega`` (``None`` as for ``omega``).
        unsmoothed_rows: Rows of ``P_l`` left as the tentative rows because
            the node has no strong neighbour.
        galerkin_multiply_adds: Multiply-adds of ``P' A P`` on this level.
        fallback_rows: Smoothed rows whose lumped (filtered) diagonal was
            below ``0.1 a_ii`` (the weak entries add up to nearly or more
            than the diagonal, as happens on coarse levels of graph
            Laplacians), so the unlumped ``a_ii`` was used for that row.

    References:
        [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002]. No equation is evaluated.

    """

    level: int
    size: int
    nnz: int
    strong_entries: int
    coarse_size: int | None
    prolongator_nnz: int
    omega: float | None
    spectral_bound: float | None
    unsmoothed_rows: int
    galerkin_multiply_adds: int
    fallback_rows: int = 0


@dataclass(frozen=True, slots=True)
class AMGSetupCost:
    """Operation counts of building and applying the AMG preconditioner.

    The field names are those of
    :class:`~uncertis.numerics.linalg.incomplete_factorization.IncompleteSetupCost`;
    what is counted is stated for each field (the counts are of the declared
    algorithm and are not timings).

    Attributes:
        stored_entries: Entries held by all matrices ``A_l`` and ``P_l``.
        multiply_adds: Multiplications of the setup: two per tested stored
            off-diagonal nonzero in the strength test, one per entry of the
            smoothed prolongator rows, the Galerkin products, two per
            Galerkin entry tested by a positive ``drop_tolerance``, and the
            dense Cholesky of the coarsest level.
        divisions: Divisions of the setup: the reciprocals ``1 / a_ii`` of
            every level, the divisions of the prolongator smoother (two per
            smoothed row and one for ``omega``) and those of the dense
            Cholesky.
        square_roots: One per tested stored off-diagonal nonzero in the
            strength test, one per Galerkin entry tested by a positive
            ``drop_tolerance``, and ``n_c`` of the dense Cholesky.
        attempts: Always ``1`` (there is no shift or retry).
        apply_multiply_adds: Multiplications of one application (one V-cycle):
            per level but the coarsest ``2 nu (nnz(A_l) + n_l)`` for the
            sweeps (each sweep multiplies every stored entry and the
            reciprocal diagonal once per row), ``nnz(A_l)`` for the residual
            and ``2 nnz(P_l)`` for restriction and prolongation; on the
            coarsest level ``n_c (n_c + 1)`` for the two dense triangular
            solves (each division counted as one operation) or
            ``2 (nnz(A_c) + n_c)`` when it is smoothed.
        index_probes: Stored entries scanned by the strength and aggregation
            passes (the strength pass scans ``nnz(A_l)`` entries, the
            aggregation passes the strong entries once per pass that visits
            them).
        levels: Number of levels.
        operator_complexity: ``sum_l nnz(A_l) / nnz(A_0)``.
        grid_complexity: ``sum_l n_l / n_0``.

    References:
        Project work-accounting policy [REF-UNCERTIS-API]. No mathematical
        equation is evaluated.

    """

    stored_entries: int
    multiply_adds: int
    divisions: int
    square_roots: int
    attempts: int
    apply_multiply_adds: int
    index_probes: int
    levels: int
    operator_complexity: float
    grid_complexity: float


@dataclass(slots=True)
class _Counts:
    """Mutable operation counters used while building the hierarchy.

    References:
        Project work-accounting policy [REF-UNCERTIS-API]. No equation is
        evaluated.

    """

    mads: int = 0
    divs: int = 0
    sqrts: int = 0
    probes: int = 0


class _LevelData:
    """The arrays of one level that the V-cycle reads.

    Attributes:
        rows: The rows of ``A_l`` as ``(column, value)`` pairs, diagonal
            included.
        inv_diag: ``1 / a_ii``.
        p_rows: The rows of ``P_l`` as ``(aggregate, value)`` pairs (empty on
            the coarsest level).
        coarse_size: Order of the next level (``0`` on the coarsest level).

    References:
        [EQ-LINALG-AMG-003]. No equation is evaluated.

    """

    __slots__ = ("coarse_size", "inv_diag", "p_rows", "rows")

    @_equation("EQ-LINALG-AMG-003")
    def __init__(
        self,
        rows: tuple[tuple[tuple[int, float], ...], ...],
        inv_diag: tuple[float, ...],
        p_rows: tuple[tuple[tuple[int, float], ...], ...],
        coarse_size: int,
    ) -> None:
        """Store the arrays.

        Args:
            rows: Rows of ``A_l``.
            inv_diag: Reciprocal diagonal.
            p_rows: Rows of ``P_l``.
            coarse_size: Order of the next level.

        References:
            [EQ-LINALG-AMG-003]. No equation is evaluated.

        """
        self.rows = rows
        self.inv_diag = inv_diag
        self.p_rows = p_rows
        self.coarse_size = coarse_size


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _csr(matrix: object, name: str) -> CSRMatrix:
    """Return a square non-empty CSR matrix or raise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(matrix, CSCMatrix):
        matrix = matrix.to_csr()
    if not isinstance(matrix, CSRMatrix):
        raise TypeError(f"{name} must be a CSRMatrix or a CSCMatrix")
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"{name} must be square, got shape {matrix.shape}")
    if rows == 0:
        raise ValueError(f"{name} must be non-empty")
    return matrix


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _integer(value: object, name: str, low: int, high: int | None = None) -> int:
    """Return an integer in ``[low, high]`` or raise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < low or (high is not None and value > high):
        bound = f">= {low}" if high is None else f"in [{low}, {high}]"
        raise ValueError(f"{name} must be {bound}, got {value}")
    return value


@_equation("EQ-LINALG-SPARSE-001")
def _rows_of(matrix: CSRMatrix) -> _Rows:
    """Return the rows of a CSR matrix as lists of ``(column, value)``.

    References:
        [EQ-LINALG-SPARSE-001]. No equation is evaluated.

    """
    ptr, ind, val = matrix.indptr, matrix.indices, matrix.data
    return [
        [(ind[p], val[p]) for p in range(ptr[i], ptr[i + 1])]
        for i in range(matrix.shape[0])
    ]


@_equation("EQ-LINALG-SPARSE-001")
def _to_csr(rows: Sequence[Sequence[tuple[int, float]]], columns: int) -> CSRMatrix:
    """Build a CSR matrix from rows of ``(column, value)`` pairs.

    References:
        [EQ-LINALG-SPARSE-001]. No equation is evaluated.

    """
    pointer = [0]
    index: list[int] = []
    data: list[float] = []
    for row in rows:
        for j, v in sorted(row):
            index.append(j)
            data.append(v)
        pointer.append(len(index))
    return CSRMatrix((len(rows), columns), pointer, index, data)


@_equation("EQ-LINALG-AMG-001")
def _diagonal(rows: _Rows, level: int) -> list[float]:
    """Return the diagonal of a matrix given by rows, which must be positive.

    References:
        [EQ-LINALG-AMG-001]. No equation is evaluated.

    """
    diag: list[float] = []
    for i, row in enumerate(rows):
        d = 0.0
        for j, v in row:
            if j == i:
                d = v
        if not d > 0.0:
            raise ValueError(
                f"AMG needs a positive stored diagonal; row {i} of level "
                f"{level} has {d!r}"
            )
        diag.append(d)
    return diag


# ---------------------------------------------------------------------------
# Strength of connection and aggregation
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-AMG-001")
def _strong_rows(
    rows: _Rows, diag: Sequence[float], theta: float, counts: _Counts | None
) -> list[list[int]]:
    """Return the strong neighbours of every node (columns ascending).

    References:
        [EQ-LINALG-AMG-001]. No equation is evaluated beyond the strength test.

    """
    strong: list[list[int]] = []
    for i, row in enumerate(rows):
        di = diag[i]
        mine: list[int] = []
        for j, v in row:
            if j != i and v != 0.0:
                if counts is not None:
                    counts.sqrts += 1
                    counts.mads += 2
                if abs(v) >= theta * math.sqrt(di * diag[j]):
                    mine.append(j)
        if counts is not None:
            counts.probes += len(row)
        strong.append(mine)
    return strong


@_equation("EQ-LINALG-AMG-001")
@_scientific_method(
    "uncertis.amg_strength_of_connection", operation="numerics.linalg.amg_coarsening"
)
def amg_strength_of_connection(
    matrix: CSRMatrix | CSCMatrix, strength_threshold: float = 0.08
) -> tuple[tuple[int, ...], ...]:
    """Return the strong off-diagonal neighbours of every node.

    The node ``j != i`` is a strong neighbour of ``i`` when
    ``a_ij != 0`` and ``|a_ij| >= theta sqrt(a_ii a_jj)``
    [EQ-LINALG-AMG-001]. For a symmetric matrix the relation is symmetric.

    Args:
        matrix: Square CSR (or CSC, converted) matrix with a positive stored
            diagonal.
        strength_threshold: ``theta`` in ``[0, 1)``; ``0`` makes every stored
            nonzero off-diagonal entry strong (same name as in
            :func:`smoothed_aggregation_amg`).

    Returns:
        For each row the ascending tuple of its strong neighbours.

    Raises:
        TypeError: If ``matrix`` is not sparse or ``strength_threshold`` is
            not real.
        ValueError: If the matrix is not square or non-empty, the diagonal is
            not positive, or ``strength_threshold`` is outside ``[0, 1)``.

    Equation:
        [EQ-LINALG-AMG-001].

    References:
        [EQ-LINALG-AMG-001]; Vanek, Mandel and Brezina (1996), not read.

    """
    a = _csr(matrix, "matrix")
    theta = _real(strength_threshold, "strength_threshold")
    if not 0.0 <= theta < 1.0:
        raise ValueError("strength_threshold must lie in [0, 1)")
    rows = _rows_of(a)
    return tuple(tuple(r) for r in _strong_rows(rows, _diagonal(rows, 0), theta, None))


@_equation("EQ-LINALG-AMG-001")
def _aggregate(
    rows: _Rows, strong: Sequence[Sequence[int]], counts: _Counts | None
) -> list[int]:
    """Greedy aggregation; returns the aggregate number of every node.

    References:
        [EQ-LINALG-AMG-001]. No equation is evaluated.

    """
    n = len(rows)
    agg = [-1] * n
    count = 0
    # Phase 1: a root whose strong neighbours are all free takes them all.
    for i in range(n):
        if agg[i] >= 0:
            continue
        if counts is not None:
            counts.probes += len(strong[i])
        if all(agg[j] < 0 for j in strong[i]):
            agg[i] = count
            for j in strong[i]:
                agg[j] = count
            count += 1
    # Phase 2: a free node joins the strongest neighbouring aggregate of phase 1.
    snapshot = list(agg)
    for i in range(n):
        if agg[i] >= 0:
            continue
        if counts is not None:
            counts.probes += len(strong[i])
        best = -1
        best_value = 0.0
        strength = dict(rows[i])
        for j in strong[i]:
            if snapshot[j] >= 0 and abs(strength[j]) > best_value:
                best_value = abs(strength[j])
                best = snapshot[j]
        if best >= 0:
            agg[i] = best
    # Phase 3: what is left forms aggregates among themselves.
    for i in range(n):
        if agg[i] >= 0:
            continue
        agg[i] = count
        for j in strong[i]:
            if agg[j] < 0:
                agg[j] = count
        count += 1
    return agg


@_equation("EQ-LINALG-AMG-001")
@_scientific_method(
    "uncertis.amg_aggregate", operation="numerics.linalg.amg_coarsening"
)
def amg_aggregate(
    matrix: CSRMatrix | CSCMatrix,
    strong: Sequence[Sequence[int]] | None = None,
    *,
    strength_threshold: float = 0.08,
) -> tuple[int, ...]:
    """Partition the nodes into aggregates by the greedy rule.

    Phase 1 visits the nodes in order; a node that is free and whose strong
    neighbours are all free becomes the root of a new aggregate holding itself
    and those neighbours. Phase 2 attaches every node still free to the
    aggregate (as of the end of phase 1) of the strong neighbour with the
    largest ``|a_ij|`` (the first one on ties). Phase 3 turns the remaining
    nodes into aggregates of their own (a node and its free strong neighbours)
    [EQ-LINALG-AMG-001]. A node without strong neighbour is a singleton
    aggregate. Aggregates are numbered in order of creation.

    Args:
        matrix: Square CSR (or CSC, converted) matrix with a positive stored
            diagonal.
        strong: The strong neighbours as returned by
            :func:`amg_strength_of_connection` (computed from
            ``strength_threshold`` when ``None``). Every neighbour of ``i``
            must be an integer in ``[0, n)``, different from ``i`` and stored
            in row ``i`` of ``matrix``.
        strength_threshold: Strength threshold used when ``strong`` is
            ``None``.

    Returns:
        The aggregate number of every node; every number from ``0`` to the
        largest is used.

    Raises:
        TypeError: If ``matrix`` is not sparse.
        ValueError: If the matrix is invalid, ``strong`` has the wrong length
            or lists an invalid neighbour (out of range, the node itself or
            not stored in its row).

    Equation:
        [EQ-LINALG-AMG-001].

    References:
        [EQ-LINALG-AMG-001]; Vanek, Mandel and Brezina (1996), not read.

    """
    known_number(strength_threshold, "strength_threshold")
    a = _csr(matrix, "matrix")
    rows = _rows_of(a)
    if strong is None:
        theta = _real(strength_threshold, "strength_threshold")
        if not 0.0 <= theta < 1.0:
            raise ValueError("strength_threshold must lie in [0, 1)")
        strong = _strong_rows(rows, _diagonal(rows, 0), theta, None)
    if len(strong) != len(rows):
        raise ValueError("strong must have one entry per row")
    for i, neighbours in enumerate(strong):
        stored = {j for j, _ in rows[i]}
        for j in neighbours:
            if isinstance(j, bool) or not isinstance(j, int):
                raise ValueError(f"strong[{i}] holds a non-integer {j!r}")
            if j == i or j not in stored:
                raise ValueError(
                    f"strong[{i}] lists {j}, which is out of range, the node "
                    "itself or not stored in that row"
                )
    return tuple(_aggregate(rows, strong, None))


# ---------------------------------------------------------------------------
# Prolongator and Galerkin product
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-AMG-002")
def _prolongator(
    rows: _Rows,
    diag: Sequence[float],
    strong: Sequence[Sequence[int]],
    agg: Sequence[int],
    smooth: bool,
    omega: float | None,
    counts: _Counts,
) -> tuple[_Rows, float | None, float | None, int, int]:
    """Return ``(P rows, omega, bound, unsmoothed rows, fallback rows)``.

    A smoothed row whose lumped diagonal is not above ``0.1 a_ii`` uses the
    unlumped ``a_ii`` instead (counted in the last item).

    References:
        [EQ-LINALG-AMG-002]. No equation is evaluated beyond the definition.

    """
    n = len(rows)
    if not smooth:
        return [[(agg[i], 1.0)] for i in range(n)], None, None, 0, 0
    # The filtered matrix: weak entries are added to the diagonal.
    acc: list[dict[int, float]] = []
    filtered_diag: list[float] = []
    bound = 0.0
    fallback = 0
    for i in range(n):
        strong_set = set(strong[i])
        lumped = diag[i]
        row_abs = 0.0
        entries: dict[int, float] = {}
        for j, v in rows[i]:
            if j == i:
                continue
            if j in strong_set:
                entries[agg[j]] = entries.get(agg[j], 0.0) + v
                row_abs += abs(v)
            else:
                lumped += v
        if strong_set and not lumped > _MIN_FILTERED_FRACTION * diag[i]:
            lumped = diag[i]
            fallback += 1
        entries[agg[i]] = entries.get(agg[i], 0.0) + lumped
        acc.append(entries)
        filtered_diag.append(lumped)
        if strong_set:
            bound = max(bound, (row_abs + lumped) / lumped)
            counts.divs += 1
    if omega is None:
        if bound == 0.0:
            damping = 0.0
        else:
            damping = 4.0 / (3.0 * bound)
            counts.divs += 1
    else:
        damping = omega
    p_rows: _Rows = []
    unsmoothed = 0
    for i in range(n):
        if not strong[i]:
            p_rows.append([(agg[i], 1.0)])
            unsmoothed += 1
            continue
        weight = damping / filtered_diag[i]
        counts.divs += 1
        out: dict[int, float] = {agg[i]: 1.0}
        for c, v in acc[i].items():
            out[c] = out.get(c, 0.0) - weight * v
            counts.mads += 1
        p_rows.append([(c, v) for c, v in out.items() if v != 0.0])
    return p_rows, damping, bound, unsmoothed, fallback


@_equation("EQ-LINALG-AMG-002")
def _galerkin(
    rows: _Rows,
    p_rows: _Rows,
    coarse_size: int,
    drop_tolerance: float,
    counts: _Counts,
) -> tuple[_Rows, int]:
    """Return ``P' A P`` (symmetrized, tiny entries dropped) and its mads.

    References:
        [EQ-LINALG-AMG-002]. No equation is evaluated beyond the product.

    """
    mads = 0
    ap: list[dict[int, float]] = []
    for row in rows:
        acc: dict[int, float] = {}
        for k, a_ik in row:
            for c, p_kc in p_rows[k]:
                acc[c] = acc.get(c, 0.0) + a_ik * p_kc
                mads += 1
        ap.append(acc)
    coarse: list[dict[int, float]] = [{} for _ in range(coarse_size)]
    for i, p_row in enumerate(p_rows):
        for c, p_ic in p_row:
            target = coarse[c]
            for d, v in ap[i].items():
                target[d] = target.get(d, 0.0) + p_ic * v
                mads += 1
    sym: list[dict[int, float]] = [{} for _ in range(coarse_size)]
    for c in range(coarse_size):
        for d, v in coarse[c].items():
            half = 0.5 * v
            sym[c][d] = sym[c].get(d, 0.0) + half
            sym[d][c] = sym[d].get(c, 0.0) + half
    diag = [sym[c].get(c, 0.0) for c in range(coarse_size)]
    extra = [0.0] * coarse_size
    dropped: set[tuple[int, int]] = set()
    if drop_tolerance > 0.0:
        for c in range(coarse_size):
            for d, v in sym[c].items():
                if d <= c or v == 0.0:
                    continue
                counts.sqrts += 1
                counts.mads += 2
                if abs(v) <= drop_tolerance * math.sqrt(abs(diag[c] * diag[d])):
                    # |v| on both diagonals keeps A~ - P'AP positive
                    # semidefinite, so B <= A^-1 survives the drop.
                    extra[c] += abs(v)
                    extra[d] += abs(v)
                    dropped.add((c, d))
    out: _Rows = []
    for c in range(coarse_size):
        keep: list[tuple[int, float]] = []
        for d, v in sym[c].items():
            if (min(c, d), max(c, d)) in dropped or (d != c and v == 0.0):
                continue
            keep.append((d, v + extra[c] if d == c else v))
        out.append(keep)
    counts.mads += mads
    return out, mads


# ---------------------------------------------------------------------------
# The operator
# ---------------------------------------------------------------------------


class AMGPreconditioner(OperatorBase):
    """Operator ``M^-1`` of one symmetric V-cycle of a smoothed-aggregation AMG.

    ``matvec(r)`` returns the result of one V-cycle for ``A x = r`` from
    ``x = 0``: ``sweeps`` forward Gauss-Seidel sweeps, the coarse correction
    ``x += P e`` with ``e`` the (recursive) V-cycle for the Galerkin system
    ``A_c e = P' (r - A x)``, then ``sweeps`` backward Gauss-Seidel sweeps. The
    operator is symmetric positive definite [EQ-LINALG-AMG-003], so
    ``rmatvec`` runs the same cycle and is counted separately.

    Attributes:
        declared_property: ``"spd"``.
        setup_cost: The :class:`AMGSetupCost` of the construction.
        applications: Number of ``matvec`` cycles made so far.
        transpose_applications: Number of ``rmatvec`` cycles made so far.
        levels: One :class:`AMGLevel` per level.
        coarse_solver: ``"dense_cholesky"`` or ``"symmetric_gauss_seidel"``.
        coarsest_size: Order of the coarsest matrix (the only dense one when
            the solver is dense).
        sweeps: Gauss-Seidel sweeps before and after the correction.
        strength_threshold: The threshold ``theta``.
        smoothed: Whether the prolongators are smoothed.
        symmetrized: Whether the given matrix was replaced by ``(A + A') / 2``
            because it was symmetric only within the tolerance.
        stalled: Whether the coarsest order exceeds ``max_coarse_size``, so
            the coarsest level is only smoothed (a ``RuntimeWarning`` is
            issued at construction).

    References:
        [EQ-LINALG-AMG-003].

    """

    __slots__ = (
        "_coarse_lower",
        "_coarse_upper",
        "_data",
        "_matrices",
        "_prolongators",
        "applications",
        "coarse_solver",
        "coarsest_size",
        "declared_property",
        "levels",
        "setup_cost",
        "smoothed",
        "stalled",
        "strength_threshold",
        "sweeps",
        "symmetrized",
        "transpose_applications",
    )

    @_equation("EQ-LINALG-AMG-003")
    def __init__(
        self,
        data: tuple[_LevelData, ...],
        matrices: tuple[CSRMatrix, ...],
        prolongators: tuple[CSRMatrix, ...],
        levels: tuple[AMGLevel, ...],
        cost: AMGSetupCost,
        coarse_lower: Matrix | None,
        sweeps: int,
        theta: float,
        smoothed: bool,
        symmetrized: bool,
        stalled: bool,
    ) -> None:
        """Store the hierarchy.

        Args:
            data: Cycle arrays of every level.
            matrices: ``A_l`` as CSR matrices.
            prolongators: ``P_l`` as CSR matrices (one fewer than levels).
            levels: Level facts.
            cost: The setup cost.
            coarse_lower: Dense Cholesky factor of the coarsest matrix, or
                ``None`` when the coarsest level uses Gauss-Seidel.
            sweeps: Smoothing sweeps per side.
            theta: Strength threshold used.
            smoothed: Whether the prolongators are smoothed.
            symmetrized: Whether the fine matrix was symmetrized.
            stalled: Whether the coarsest order exceeds ``max_coarse_size``.

        References:
            [EQ-LINALG-AMG-003]. No equation is evaluated here.

        """
        n = matrices[0].shape[0]
        super().__init__(n, n, name="smoothed-aggregation AMG V-cycle")
        self._data = data
        self._matrices = matrices
        self._prolongators = prolongators
        self.levels = levels
        self.setup_cost = cost
        self._coarse_lower = coarse_lower
        self._coarse_upper = None if coarse_lower is None else transpose(coarse_lower)
        self.coarse_solver = (
            "dense_cholesky" if coarse_lower is not None else "symmetric_gauss_seidel"
        )
        self.coarsest_size = matrices[-1].shape[0]
        self.sweeps = sweeps
        self.strength_threshold = theta
        self.smoothed = smoothed
        self.symmetrized = symmetrized
        self.stalled = stalled
        self.declared_property = "spd"
        self.applications = 0
        self.transpose_applications = 0

    @_equation("EQ-LINALG-AMG-002")
    def operator_at(self, level: int) -> CSRMatrix:
        """Return the matrix ``A_l`` of a level (``A_0`` is the fine matrix).

        Args:
            level: Level number.

        Returns:
            The CSR matrix.

        Raises:
            ValueError: If the level does not exist.

        References:
            [EQ-LINALG-AMG-002]. No equation is evaluated.

        """
        if not 0 <= level < len(self._matrices):
            raise ValueError(f"level must be in [0, {len(self._matrices) - 1}]")
        return self._matrices[level]

    @_equation("EQ-LINALG-AMG-002")
    def prolongator_at(self, level: int) -> CSRMatrix:
        """Return the prolongator ``P_l`` from level ``l + 1`` to level ``l``.

        Args:
            level: Level number, below the coarsest.

        Returns:
            The ``n_l x n_{l+1}`` CSR matrix.

        Raises:
            ValueError: If there is no prolongator at that level.

        References:
            [EQ-LINALG-AMG-002]. No equation is evaluated.

        """
        if not 0 <= level < len(self._prolongators):
            raise ValueError(f"level must be in [0, {len(self._prolongators) - 1}]")
        return self._prolongators[level]

    @_equation("EQ-LINALG-AMG-003")
    def _smooth(
        self, data: _LevelData, x: list[float], b: Sequence[float], forward: bool
    ) -> None:
        """One Gauss-Seidel sweep ``x_i += (b_i - (A x)_i) / a_ii``, in place.

        References:
            [EQ-LINALG-AMG-003].

        """
        rows, inv = data.rows, data.inv_diag
        order = range(len(rows)) if forward else range(len(rows) - 1, -1, -1)
        for i in order:
            s = b[i]
            for j, v in rows[i]:
                s -= v * x[j]
            x[i] += s * inv[i]

    @_equation("EQ-LINALG-AMG-003")
    def _cycle(self, level: int, b: Sequence[float]) -> list[float]:
        """Return one V-cycle for ``A_l x = b`` from ``x = 0``.

        References:
            [EQ-LINALG-AMG-003].

        """
        data = self._data[level]
        n = len(data.rows)
        if data.coarse_size == 0:
            if self._coarse_lower is not None and self._coarse_upper is not None:
                return list(
                    solve_upper(
                        self._coarse_upper, solve_lower(self._coarse_lower, tuple(b))
                    )
                )
            x = [0.0] * n
            self._smooth(data, x, b, True)
            self._smooth(data, x, b, False)
            return x
        x = [0.0] * n
        for _ in range(self.sweeps):
            self._smooth(data, x, b, True)
        residual = [b[i] - sum(v * x[j] for j, v in data.rows[i]) for i in range(n)]
        coarse_rhs = [0.0] * data.coarse_size
        for i, p_row in enumerate(data.p_rows):
            r = residual[i]
            for c, v in p_row:
                coarse_rhs[c] += v * r
        correction = self._cycle(level + 1, coarse_rhs)
        for i, p_row in enumerate(data.p_rows):
            x[i] += sum(v * correction[c] for c, v in p_row)
        for _ in range(self.sweeps):
            self._smooth(data, x, b, False)
        return x

    @_equation("EQ-LINALG-AMG-003")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Apply one V-cycle (the action of ``M^-1``).

        References:
            [EQ-LINALG-AMG-003].

        """
        self.applications += 1
        return self._cycle(0, vector)

    @_equation("EQ-LINALG-AMG-003")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Apply the transpose of ``M^-1``, which is ``M^-1`` itself.

        References:
            [EQ-LINALG-AMG-003].

        """
        self.transpose_applications += 1
        return self._cycle(0, vector)


@_equation("EQ-LINALG-AMG-003")
def _apply_cost(
    sizes: Sequence[int],
    nnz: Sequence[int],
    p_nnz: Sequence[int],
    sweeps: int,
    coarse_dense: bool,
) -> int:
    """Return the multiplications of one V-cycle (see :class:`AMGSetupCost`).

    References:
        [EQ-LINALG-AMG-003]. No equation is evaluated.

    """
    total = 0
    last = len(sizes) - 1
    for level in range(last):
        total += (
            2 * sweeps * (nnz[level] + sizes[level]) + nnz[level] + 2 * p_nnz[level]
        )
    if coarse_dense:
        total += sizes[last] * (sizes[last] + 1)
    else:
        total += 2 * (nnz[last] + sizes[last])
    return total


@_equation("EQ-LINALG-AMG-001")
@_equation("EQ-LINALG-AMG-002")
@_equation("EQ-LINALG-AMG-003")
@_scientific_method(
    "uncertis.smoothed_aggregation_amg",
    operation="numerics.linalg.multilevel_preconditioner",
)
def smoothed_aggregation_amg(
    matrix: CSRMatrix | CSCMatrix,
    *,
    strength_threshold: float = 0.08,
    sweeps: int = 1,
    max_coarse_size: int = 100,
    max_levels: int = 25,
    smooth_prolongator: bool = True,
    omega: float | None = None,
    symmetry_tolerance: float = 0.0,
    drop_tolerance: float = 1e-14,
) -> AMGPreconditioner:
    """Build the smoothed-aggregation AMG preconditioner of an SPD CSR matrix.

    Levels are added while the current order exceeds ``max_coarse_size``,
    fewer than ``max_levels`` levels exist and the aggregation reduces the
    order. The coarsest matrix is factored densely (Cholesky) when its order
    is at most ``max_coarse_size``; if the hierarchy stopped earlier (stalled
    aggregation or ``max_levels``), the coarsest level is treated by one
    forward and one backward Gauss-Seidel sweep instead and no dense matrix
    is formed, which is reported in ``coarse_solver``. A dense matrix is
    never formed on any other level, and ``max_coarse_size`` is at most
    :data:`MAX_COARSE_LIMIT`.

    One application costs, in multiplications, ``2 nu (nnz(A_l) + n_l) +
    nnz(A_l) + 2 nnz(P_l)`` on every level but the coarsest (sweeps, residual,
    restriction and prolongation) plus ``n_c (n_c + 1)`` for the dense
    triangular solves of the coarsest level (``2 (nnz(A_c) + n_c)`` if it is
    smoothed) [EQ-LINALG-AMG-003].

    Notes:
        A smoothed row whose lumped (filtered) diagonal is not above
        ``0.1 a_ii`` uses the unlumped ``a_ii`` instead; this happens on
        coarse levels of graph Laplacians whose many weak entries add up to
        the diagonal, and is counted per level in ``AMGLevel.fallback_rows``.
        If the hierarchy stops with a coarsest order above
        ``max_coarse_size`` the coarsest level is only smoothed, ``stalled``
        is true and a ``RuntimeWarning`` is issued.

    Args:
        matrix: Symmetric CSR (or CSC, converted) matrix with a positive
            stored diagonal.
        strength_threshold: Strength threshold ``theta`` in ``[0, 1)``.
        sweeps: Gauss-Seidel sweeps before and after the coarse correction
            (the same number on both sides keeps the operator symmetric).
        max_coarse_size: Largest order of the dense coarsest matrix, in
            ``[1, MAX_COARSE_LIMIT]``.
        max_levels: Largest number of levels, at least 1.
        smooth_prolongator: ``False`` uses the tentative (piecewise-constant)
            prolongator, i.e. plain aggregation.
        omega: Damping of the prolongator smoother; ``None`` takes
            ``4 / (3 rho)`` with the Gershgorin bound ``rho`` of the spectral
            radius of ``D_F^-1 A_F``.
        symmetry_tolerance: Relative tolerance of the symmetry test; a matrix
            symmetric only within it is replaced by ``(A + A') / 2``
            (recorded in ``symmetrized``). The default demands exact symmetry.
        drop_tolerance: Galerkin entries ``(c, d)`` with
            ``|v| <= drop_tolerance sqrt(|a_cc a_dd|)`` are dropped, and
            ``|v|`` is added to both ``a_cc`` and ``a_dd`` so that the dropped
            matrix stays above ``P' A P`` (this keeps ``B <= A^-1``); ``0``
            keeps everything except exact zeros. The default removes only
            rounding-level entries.

    Returns:
        An :class:`AMGPreconditioner` declared ``"spd"``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the matrix is not square, not symmetric within the
            tolerance, a parameter is out of range, a level matrix (the fine
            one or a coarse one) has a non-positive diagonal (the message
            names the level), or the coarsest matrix is not positive
            definite (dense Cholesky fails; the message names the level).

    Warns:
        RuntimeWarning: If the hierarchy stalls (``stalled``): the coarsest
            order exceeds ``max_coarse_size``.

    Equation:
        [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002], [EQ-LINALG-AMG-003].

    References:
        [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002], [EQ-LINALG-AMG-003];
        Vanek, Mandel and Brezina (1996), not read.

    """
    a = _csr(matrix, "matrix")
    theta = _real(strength_threshold, "strength_threshold")
    if not 0.0 <= theta < 1.0:
        raise ValueError("strength_threshold must lie in [0, 1)")
    nu = _integer(sweeps, "sweeps", 1)
    coarse_limit = _integer(max_coarse_size, "max_coarse_size", 1, MAX_COARSE_LIMIT)
    level_limit = _integer(max_levels, "max_levels", 1)
    if not isinstance(smooth_prolongator, bool):
        raise TypeError("smooth_prolongator must be a bool")
    damping = None if omega is None else _real(omega, "omega")
    if damping is not None and damping <= 0.0:
        raise ValueError("omega must be positive")
    drop = _real(drop_tolerance, "drop_tolerance")
    if drop < 0.0:
        raise ValueError("drop_tolerance must be nonnegative")
    report = a.symmetry_report(
        tolerance=_real(symmetry_tolerance, "symmetry_tolerance")
    )
    if not report.symmetric:
        raise ValueError(
            "AMG needs a symmetric matrix; the largest asymmetry is "
            f"{report.max_asymmetry!r} at {report.worst_position!r}"
        )
    symmetrized = report.max_asymmetry != 0.0
    rows = _rows_of(a)
    if symmetrized:
        mirrored: list[dict[int, float]] = [{} for _ in rows]
        for i, row in enumerate(rows):
            for j, v in row:
                mirrored[i][j] = mirrored[i].get(j, 0.0) + 0.5 * v
                mirrored[j][i] = mirrored[j].get(i, 0.0) + 0.5 * v
        rows = [list(m.items()) for m in mirrored]
    counts = _Counts()
    all_rows: list[_Rows] = [rows]
    p_all: list[_Rows] = []
    infos: list[AMGLevel] = []
    while True:
        level = len(all_rows) - 1
        current = all_rows[level]
        n = len(current)
        diag = _diagonal(current, level)
        nnz = sum(len(r) for r in current)
        if n <= coarse_limit or level + 1 >= level_limit:
            infos.append(AMGLevel(level, n, nnz, 0, None, 0, None, None, 0, 0))
            break
        strong = _strong_rows(current, diag, theta, counts)
        agg = _aggregate(current, strong, counts)
        coarse_size = max(agg) + 1
        if coarse_size >= n:
            infos.append(AMGLevel(level, n, nnz, 0, None, 0, None, None, 0, 0))
            break
        p_rows, used, bound, unsmoothed, fallback = _prolongator(
            current, diag, strong, agg, smooth_prolongator, damping, counts
        )
        coarse_rows, g_mads = _galerkin(current, p_rows, coarse_size, drop, counts)
        infos.append(
            AMGLevel(
                level,
                n,
                nnz,
                sum(len(s) for s in strong),
                coarse_size,
                sum(len(r) for r in p_rows),
                used,
                bound,
                unsmoothed,
                g_mads,
                fallback,
            )
        )
        p_all.append(p_rows)
        all_rows.append(coarse_rows)
    coarsest = all_rows[-1]
    coarsest_n = len(coarsest)
    lower: Matrix | None = None
    if coarsest_n <= coarse_limit:
        dense = [[0.0] * coarsest_n for _ in range(coarsest_n)]
        for i, row in enumerate(coarsest):
            for j, v in row:
                dense[i][j] = v
        try:
            lower = cholesky(tuple(tuple(r) for r in dense))
        except ValueError as error:
            raise ValueError(
                f"the coarsest matrix (level {len(all_rows) - 1}, order "
                f"{coarsest_n}) is not positive definite: {error}"
            ) from error
        counts.mads += (coarsest_n - 1) * coarsest_n * (coarsest_n + 1) // 6
        counts.divs += coarsest_n * (coarsest_n - 1) // 2
        counts.sqrts += coarsest_n
    # Cycle data and public matrices.
    data: list[_LevelData] = []
    matrices: list[CSRMatrix] = []
    prolongators: list[CSRMatrix] = []
    for index, current in enumerate(all_rows):
        diag = _diagonal(current, index)
        counts.divs += len(diag)
        p_rows = p_all[index] if index < len(p_all) else []
        data.append(
            _LevelData(
                tuple(tuple(sorted(r)) for r in current),
                tuple(1.0 / d for d in diag),
                tuple(tuple(sorted(r)) for r in p_rows),
                len(all_rows[index + 1]) if index < len(p_all) else 0,
            )
        )
        matrices.append(_to_csr(current, len(current)))
        if index < len(p_all):
            prolongators.append(_to_csr(p_rows, len(all_rows[index + 1])))
    stalled = coarsest_n > coarse_limit
    if stalled:
        warnings.warn(
            f"AMG hierarchy stopped at level {len(all_rows) - 1} with order "
            f"{coarsest_n} above max_coarse_size={coarse_limit} (stalled "
            "aggregation, a high strength_threshold or max_levels); the "
            "coarsest level is only smoothed"
            + (
                ", so the operator is plain symmetric Gauss-Seidel"
                if len(all_rows) == 1
                else ""
            ),
            RuntimeWarning,
            stacklevel=2,
        )
    sizes = [len(r) for r in all_rows]
    nnzs = [m.nnz for m in matrices]
    p_nnzs = [p.nnz for p in prolongators]
    cost = AMGSetupCost(
        stored_entries=sum(nnzs) + sum(p_nnzs),
        multiply_adds=counts.mads,
        divisions=counts.divs,
        square_roots=counts.sqrts,
        attempts=1,
        apply_multiply_adds=_apply_cost(sizes, nnzs, p_nnzs, nu, lower is not None),
        index_probes=counts.probes,
        levels=len(all_rows),
        operator_complexity=sum(nnzs) / nnzs[0],
        grid_complexity=sum(sizes) / sizes[0],
    )
    return AMGPreconditioner(
        tuple(data),
        tuple(matrices),
        tuple(prolongators),
        tuple(infos),
        cost,
        lower,
        nu,
        theta,
        smooth_prolongator,
        symmetrized,
        stalled,
    )
