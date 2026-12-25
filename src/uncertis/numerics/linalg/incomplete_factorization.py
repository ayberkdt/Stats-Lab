"""Incomplete factorization and SSOR preconditioners on CSR matrices.

Three classical preconditioners are built from a
:class:`~uncertis.numerics.linalg.CSRMatrix` ``A``. Each one is an operator whose
``matvec`` SOLVES ``M z = r`` (it is the action of ``M^-1``, not a product with ``M``)
and whose ``rmatvec`` solves the transposed system ``M' z = r``:

- :func:`ilu0`: the incomplete LU factorization with zero fill, ``M = L U``
  with the sparsity pattern of ``A`` (``L`` unit lower triangular, ``U`` upper
  triangular), for a general matrix [EQ-LINALG-ILU-001]. The defining
  property is ``(L U)_ij = a_ij`` at every stored position ``(i, j)`` of
  ``A``; fill-in outside the pattern is dropped.
- :func:`ic0`: the incomplete Cholesky factorization with zero fill,
  ``M = L L'`` with the lower pattern of a symmetric ``A`` with a positive
  diagonal [EQ-LINALG-ILU-002]. When a pivot is not positive the factorization
  of the exact matrix does not exist; the policy ``shift="manteuffel"`` then
  factors ``A + alpha diag(A)`` for a growing ``alpha`` and REPORTS every
  attempt (``shift``, ``shift_attempts``) and emits a ``RuntimeWarning`` when
  a positive shift is applied. ``shift="none"`` refuses instead.
- :func:`ssor`: the symmetric successive over-relaxation splitting
  ``M = (D + w L) D^-1 (D + w U) / (w (2 - w))`` for ``0 < w < 2``
  [EQ-LINALG-ILU-003], which needs no factorization.

Every preconditioner carries a declared property (``"spd"`` or
``"general"``), the setup cost as operation counts
(:class:`IncompleteSetupCost`), and counters of forward and transposed
applications. :func:`preconditioned_cg` and :func:`preconditioned_minres`
refuse a preconditioner that is not declared SPD (an ILU factorization of a
symmetric matrix need not be positive definite), and
:func:`preconditioned_gmres` accepts any of them (right preconditioning, as
:func:`~uncertis.numerics.linalg.gmres` does). :func:`preconditioner_study` runs the
solvers over a list of preconditioners and returns counts and true residuals;
it measures and does not rank.

Common pitfalls:
    - The action is a solve with ``M``. ``ilu0(A).matvec(r)`` is NOT
      ``L U r``.
    - ILU(0) of a symmetric matrix is not declared SPD: ``L U = L D L'`` can
      have a negative entry in ``D``. Use :func:`ic0` or :func:`ssor` for CG
      and MINRES.
    - IC(0) can fail on a symmetric positive-definite matrix that is not an
      M-matrix or an H-matrix (the pivot becomes non-positive although the
      exact Cholesky factorization exists). Read ``shift_attempts`` before
      trusting the quality of a shifted factor; a large ``shift`` makes ``M``
      close to a scaled diagonal.
    - ILU(0) refuses a missing diagonal entry and a PIVOT (after elimination)
      that is not finite or not above ``pivot_tolerance`` times the row
      scale, with the row named; a stored zero on the diagonal is accepted
      when elimination makes the pivot nonzero, and a pivot is never
      replaced. IC(0) and SSOR refuse a stored zero or negative diagonal.
    - Success of ``ic0`` says nothing about ``A`` being positive definite: for
      a large enough shift ``A + alpha diag(A)`` is diagonally dominant, so an
      indefinite symmetric matrix with a positive diagonal also gets a
      (heavily shifted) factor, and CG then breaks down.
    - The setup of ILU(0) and IC(0) costs ``sum nnz(row k)`` over the stored
      pairs ``(i, k)``, ``k < i`` (``index_probes``), which is ``O(nnz)``
      only for bounded row lengths; a dense row and column make it
      quadratic.
    - The counts are operation counts of the declared algorithm, not
      timings.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-ILU-001], [EQ-LINALG-ILU-002], [EQ-LINALG-ILU-003],
    [REF-GOLUB-VANLOAN-2013, Chapter 11] (classical, not read).

"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core._checks import strict_positive_real as _finite_positive
from uncertis.core._dense import euclidean_norm as _norm2
from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.gmres import GMRESResult, gmres
from uncertis.numerics.linalg.krylov import KrylovResult, conjugate_gradient
from uncertis.numerics.linalg.minres import minres
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    IdentityOperator,
    LinearOperator,
    OperatorBase,
)
from uncertis.numerics.linalg.preconditioners import (
    BlockJacobiPreconditioner,
    JacobiPreconditioner,
)
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix, from_triplets

__all__ = [
    "IC0Preconditioner",
    "ILU0Preconditioner",
    "IncompleteFactorizationError",
    "IncompleteSetupCost",
    "PreconditionerStudyRow",
    "SSORPreconditioner",
    "ShiftAttempt",
    "declared_property",
    "ic0",
    "ilu0",
    "preconditioned_cg",
    "preconditioned_gmres",
    "preconditioned_minres",
    "preconditioner_study",
    "sparse_convection_diffusion_2d",
    "ssor",
]

_EPS = 2.220446049250313e-16
"""Double-precision machine epsilon."""

_PIVOT_TOLERANCE = 8.0 * _EPS
"""Default relative size below which an ILU(0) pivot is refused."""


@dataclass(frozen=True, slots=True)
class IncompleteSetupCost:
    """Operation counts of building and applying an incomplete preconditioner.

    Attributes:
        stored_entries: Entries held by the factors (or by the splitting for
            SSOR).
        multiply_adds: Multiply-add operations of the setup, summed over all
            attempts.
        divisions: Divisions of the setup.
        square_roots: Square roots of the setup (``0`` unless IC(0)).
        attempts: Factorization attempts (``1`` unless IC(0) shifted).
        apply_multiply_adds: Multiply-adds of one application (one solve with
            the two triangular factors).
        index_probes: Entries of earlier rows scanned by the setup (updates
            that are skipped because the position is outside the pattern are
            counted here and not in ``multiply_adds``); ``0`` for SSOR.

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
    index_probes: int = 0


class IncompleteFactorizationError(ValueError):
    """An IC(0) factorization failed for every shift that was allowed.

    Attributes:
        attempts: The :class:`ShiftAttempt` records of the shifts tried.

    References:
        [EQ-LINALG-ILU-002]. No equation is evaluated here.

    """

    @_equation("EQ-LINALG-ILU-002")
    def __init__(self, message: str, attempts: tuple[ShiftAttempt, ...]) -> None:
        """Store the message and the attempts.

        Args:
            message: Description of the failure.
            attempts: The attempts made.

        References:
            [EQ-LINALG-ILU-002]. No equation is evaluated here.

        """
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class ShiftAttempt:
    """One factorization attempt of :func:`ic0`.

    Attributes:
        shift: The relative diagonal shift ``alpha`` of the attempt (the
            matrix factored is ``A + alpha diag(A)``).
        failed_row: Row of the first pivot that was not acceptable, or
            ``None`` if the attempt succeeded.
        pivot: The value of that pivot (``None`` on success).

    References:
        [EQ-LINALG-ILU-002]. No equation is evaluated here.

    """

    shift: float
    failed_row: int | None
    pivot: float | None


class _IncompleteBase(OperatorBase):
    """Shared state of the incomplete preconditioners.

    Attributes:
        declared_property: ``"spd"`` or ``"general"``.
        setup_cost: :class:`IncompleteSetupCost` of the construction.
        applications: Number of forward solves ``M z = r`` made so far.
        transpose_applications: Number of transposed solves ``M' z = r``.

    References:
        [EQ-LINALG-ILU-001].

    """

    __slots__ = (
        "applications",
        "declared_property",
        "setup_cost",
        "transpose_applications",
    )

    @_equation("EQ-LINALG-ILU-001")
    def __init__(
        self,
        size: int,
        name: str,
        declared: str,
        cost: IncompleteSetupCost,
    ) -> None:
        """Store the size, the declared property and the setup cost.

        Args:
            size: Order ``n`` of the square operator.
            name: Description used in messages.
            declared: ``"spd"`` or ``"general"``.
            cost: The setup cost.

        References:
            [EQ-LINALG-ILU-001]. No equation is evaluated here.

        """
        super().__init__(size, size, name=name)
        self.declared_property = declared
        self.setup_cost = cost
        self.applications = 0
        self.transpose_applications = 0


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _as_csr(matrix: CSRMatrix | CSCMatrix, name: str) -> CSRMatrix:
    """Return a square CSR matrix or raise.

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


# ---------------------------------------------------------------------------
# ILU(0)
# ---------------------------------------------------------------------------


class ILU0Preconditioner(_IncompleteBase):
    """Operator ``M^-1`` for ``M = L U``, the ILU(0) factors of a CSR matrix.

    ``L`` is unit lower triangular and ``U`` upper triangular; both are stored
    in one array with the pattern of ``A``. ``matvec`` solves ``L U z = r``,
    ``rmatvec`` solves ``U' L' z = r``.

    Attributes:
        pivot_tolerance: The relative pivot tolerance used.
        min_abs_pivot: Smallest ``|u_ii|``.

    References:
        [EQ-LINALG-ILU-001].

    """

    __slots__ = (
        "_diagonal",
        "_indices",
        "_indptr",
        "_values",
        "min_abs_pivot",
        "pivot_tolerance",
    )

    @_equation("EQ-LINALG-ILU-001")
    def __init__(
        self,
        indptr: tuple[int, ...],
        indices: tuple[int, ...],
        values: tuple[float, ...],
        diagonal: tuple[int, ...],
        pivot_tolerance: float,
        cost: IncompleteSetupCost,
    ) -> None:
        """Store the combined factor arrays.

        Args:
            indptr: Row pointer of the pattern of ``A``.
            indices: Column indices of the pattern.
            values: Entries ``l_ij`` (``j < i``) and ``u_ij`` (``j >= i``).
            diagonal: Position of the diagonal entry in every row.
            pivot_tolerance: The relative pivot tolerance used.
            cost: The setup cost.

        References:
            [EQ-LINALG-ILU-001]. No equation is evaluated here.

        """
        super().__init__(len(indptr) - 1, "ILU(0) preconditioner", "general", cost)
        self._indptr = indptr
        self._indices = indices
        self._values = values
        self._diagonal = diagonal
        self.pivot_tolerance = pivot_tolerance
        self.min_abs_pivot = min(abs(values[p]) for p in diagonal)

    @property
    @_equation("EQ-LINALG-ILU-001")
    def lower_factor(self) -> CSRMatrix:
        """Return ``L`` (unit diagonal included) as a CSR matrix.

        References:
            [EQ-LINALG-ILU-001].

        """
        return self._split(lower=True)

    @property
    @_equation("EQ-LINALG-ILU-001")
    def upper_factor(self) -> CSRMatrix:
        """Return ``U`` (diagonal included) as a CSR matrix.

        References:
            [EQ-LINALG-ILU-001].

        """
        return self._split(lower=False)

    @_equation("EQ-LINALG-ILU-001")
    def _split(self, *, lower: bool) -> CSRMatrix:
        """Build one factor from the combined arrays.

        References:
            [EQ-LINALG-ILU-001].

        """
        n = self.shape[0]
        pointer = [0]
        index: list[int] = []
        data: list[float] = []
        for i in range(n):
            start, end = self._indptr[i], self._indptr[i + 1]
            diag = self._diagonal[i]
            if lower:
                index.extend(self._indices[start:diag])
                data.extend(self._values[start:diag])
                index.append(i)
                data.append(1.0)
            else:
                index.extend(self._indices[diag:end])
                data.extend(self._values[diag:end])
            pointer.append(len(index))
        return CSRMatrix((n, n), pointer, index, data)

    @_equation("EQ-LINALG-ILU-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Solve ``L y = r`` forward, then ``U z = y`` backward.

        References:
            [EQ-LINALG-ILU-001].

        """
        self.applications += 1
        n = self.shape[0]
        ptr, ind, val, dia = self._indptr, self._indices, self._values, self._diagonal
        y = [0.0] * n
        for i in range(n):
            s = vector[i]
            for p in range(ptr[i], dia[i]):
                s -= val[p] * y[ind[p]]
            y[i] = s
        for i in range(n - 1, -1, -1):
            s = y[i]
            for p in range(dia[i] + 1, ptr[i + 1]):
                s -= val[p] * y[ind[p]]
            y[i] = s / val[dia[i]]
        return y

    @_equation("EQ-LINALG-ILU-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Solve ``U' w = r`` forward, then ``L' z = w`` backward.

        References:
            [EQ-LINALG-ILU-001].

        """
        self.transpose_applications += 1
        n = self.shape[0]
        ptr, ind, val, dia = self._indptr, self._indices, self._values, self._diagonal
        acc = list(vector)
        for i in range(n):
            acc[i] /= val[dia[i]]
            wi = acc[i]
            for p in range(dia[i] + 1, ptr[i + 1]):
                acc[ind[p]] -= val[p] * wi
        for i in range(n - 1, -1, -1):
            zi = acc[i]
            for p in range(ptr[i], dia[i]):
                acc[ind[p]] -= val[p] * zi
        return acc


@_equation("EQ-LINALG-ILU-001")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5, pp. 650-669",
    review="locator_checked",
    relation="background",
    note=(
        "Supports incomplete sparse factorization as preconditioning. The CSR "
        "zero-fill elimination and pivot policy are local."
    ),
)
@_scientific_method(
    "uncertis.ilu0", operation="numerics.linalg.sparse_preconditioner_setup"
)
def ilu0(
    matrix: CSRMatrix | CSCMatrix, *, pivot_tolerance: float = _PIVOT_TOLERANCE
) -> ILU0Preconditioner:
    """Compute the ILU(0) factors of a square CSR matrix.

    The rows are processed in order (the IKJ form): for row ``i`` and every
    stored ``k < i`` in increasing order, ``a_ik <- a_ik / a_kk`` and, for
    every stored ``j > k`` of row ``k`` that is also stored in row ``i``,
    ``a_ij <- a_ij - a_ik a_kj``; entries outside the pattern are never
    created [EQ-LINALG-ILU-001]. After the sweep ``(L U)_ij = a_ij`` at every
    stored position, with ``L`` unit lower and ``U`` upper triangular. For a
    tridiagonal matrix no fill exists and the result is the exact LU
    factorization without pivoting.

    Args:
        matrix: Square CSR (or CSC, converted) matrix; every row needs a
            stored diagonal entry.
        pivot_tolerance: A pivot with ``|u_ii| <= pivot_tolerance`` times the
            largest ``|a_ij|`` of the original row, or not finite, is refused.

    Returns:
        An :class:`ILU0Preconditioner` (declared ``"general"``).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square or is empty, a row has no
            stored diagonal entry, the tolerance is invalid, or a pivot is
            refused (the message names the row).

    Equation:
        [EQ-LINALG-ILU-001].

    References:
        [EQ-LINALG-ILU-001], [REF-GOLUB-VANLOAN-2013, Chapter 11] (classical,
        not read).

    """
    a = _as_csr(matrix, "matrix")
    tol = _finite_positive(pivot_tolerance, "pivot_tolerance")
    n = a.shape[0]
    ptr, ind = a.indptr, a.indices
    val = list(a.data)
    dia: list[int] = []
    for i in range(n):
        position = -1
        for p in range(ptr[i], ptr[i + 1]):
            if ind[p] == i:
                position = p
                break
        if position < 0:
            raise ValueError(f"row {i} has no stored diagonal entry")
        dia.append(position)
    scale = [
        max((abs(v) for v in val[ptr[i] : ptr[i + 1]]), default=0.0) for i in range(n)
    ]
    mads = 0
    divs = 0
    probes = 0
    for i in range(n):
        where = {ind[p]: p for p in range(ptr[i], ptr[i + 1])}
        for p in range(ptr[i], dia[i]):
            k = ind[p]
            factor = val[p] / val[dia[k]]
            divs += 1
            val[p] = factor
            probes += ptr[k + 1] - dia[k] - 1
            for q in range(dia[k] + 1, ptr[k + 1]):
                target = where.get(ind[q])
                if target is not None:
                    val[target] -= factor * val[q]
                    mads += 1
        pivot = val[dia[i]]
        if not math.isfinite(pivot) or abs(pivot) <= tol * scale[i]:
            raise ValueError(
                f"ILU(0) pivot of row {i} is {pivot!r}, not above "
                f"{tol!r} times the row scale {scale[i]!r}; the pivot is not "
                "replaced"
            )
        if not all(math.isfinite(v) for v in val[ptr[i] : ptr[i + 1]]):
            raise ValueError(f"ILU(0) produced a non-finite entry in row {i}")
    apply_cost = len(val)  # one multiply-add per stored off-diagonal + diagonal
    cost = IncompleteSetupCost(
        stored_entries=len(val),
        multiply_adds=mads,
        divisions=divs,
        square_roots=0,
        attempts=1,
        apply_multiply_adds=apply_cost,
        index_probes=probes,
    )
    return ILU0Preconditioner(ptr, ind, tuple(val), tuple(dia), tol, cost)


# ---------------------------------------------------------------------------
# IC(0)
# ---------------------------------------------------------------------------


class IC0Preconditioner(_IncompleteBase):
    """Operator ``M^-1`` for ``M = L L'``, the IC(0) factor of a SPD matrix.

    The factor ``L`` has the lower pattern of ``A`` and a positive diagonal,
    so ``M`` is symmetric positive definite whenever the factorization
    succeeded (declared ``"spd"``). ``M`` is the incomplete factorization of
    ``A + shift diag(A)``.

    Attributes:
        shift: The relative diagonal shift ``alpha`` of the accepted factor
            (``0.0`` if the exact matrix factored).
        shift_attempts: Every attempt in order, the last one successful.
        shifted: Whether ``shift > 0``.

    References:
        [EQ-LINALG-ILU-002].

    """

    __slots__ = (
        "_cols",
        "_diag",
        "_ptr",
        "_vals",
        "shift",
        "shift_attempts",
    )

    @_equation("EQ-LINALG-ILU-002")
    def __init__(
        self,
        pointer: list[int],
        columns: list[int],
        values: list[float],
        diagonal: list[float],
        shift: float,
        attempts: tuple[ShiftAttempt, ...],
        cost: IncompleteSetupCost,
    ) -> None:
        """Store the factor ``L`` (strictly lower part and diagonal).

        Args:
            pointer: Row pointer of the strictly lower part.
            columns: Column indices of the strictly lower part.
            values: Entries of the strictly lower part.
            diagonal: Diagonal of ``L`` (positive).
            shift: The accepted shift.
            attempts: Every attempt.
            cost: The setup cost.

        References:
            [EQ-LINALG-ILU-002]. No equation is evaluated here.

        """
        super().__init__(len(diagonal), "IC(0) preconditioner", "spd", cost)
        self._ptr = tuple(pointer)
        self._cols = tuple(columns)
        self._vals = tuple(values)
        self._diag = tuple(diagonal)
        self.shift = shift
        self.shift_attempts = attempts

    @property
    @_equation("EQ-LINALG-ILU-002")
    def shifted(self) -> bool:
        """Return whether a positive shift was needed.

        References:
            [EQ-LINALG-ILU-002]. No equation is evaluated.

        """
        return self.shift > 0.0

    @property
    @_equation("EQ-LINALG-ILU-002")
    def factor(self) -> CSRMatrix:
        """Return ``L`` (diagonal included) as a CSR matrix.

        References:
            [EQ-LINALG-ILU-002].

        """
        n = self.shape[0]
        pointer = [0]
        index: list[int] = []
        data: list[float] = []
        for i in range(n):
            index.extend(self._cols[self._ptr[i] : self._ptr[i + 1]])
            data.extend(self._vals[self._ptr[i] : self._ptr[i + 1]])
            index.append(i)
            data.append(self._diag[i])
            pointer.append(len(index))
        return CSRMatrix((n, n), pointer, index, data)

    @_equation("EQ-LINALG-ILU-002")
    def _solve(self, vector: Vector) -> list[float]:
        """Solve ``L y = r`` forward, then ``L' z = y`` backward.

        References:
            [EQ-LINALG-ILU-002].

        """
        n = self.shape[0]
        ptr, col, val, dia = self._ptr, self._cols, self._vals, self._diag
        y = [0.0] * n
        for i in range(n):
            s = vector[i]
            for p in range(ptr[i], ptr[i + 1]):
                s -= val[p] * y[col[p]]
            y[i] = s / dia[i]
        for i in range(n - 1, -1, -1):
            y[i] /= dia[i]
            zi = y[i]
            for p in range(ptr[i], ptr[i + 1]):
                y[col[p]] -= val[p] * zi
        return y

    @_equation("EQ-LINALG-ILU-002")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Solve ``L L' z = r``.

        References:
            [EQ-LINALG-ILU-002].

        """
        self.applications += 1
        return self._solve(vector)

    @_equation("EQ-LINALG-ILU-002")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Solve ``(L L')' z = r``, the same system (``M`` is symmetric).

        References:
            [EQ-LINALG-ILU-002].

        """
        self.transpose_applications += 1
        return self._solve(vector)


@dataclass(slots=True)
class _IcCounts:
    """Mutable operation counters of an IC(0) run.

    References:
        Project work-accounting policy [REF-UNCERTIS-API]. No equation is
        evaluated.

    """

    multiply_adds: int = 0
    divisions: int = 0
    square_roots: int = 0
    index_probes: int = 0


@_equation("EQ-LINALG-ILU-002")
def _ic_attempt(
    lower: list[list[tuple[int, float]]],
    diagonal: list[float],
    alpha: float,
    floor: float,
    counts: _IcCounts,
) -> (
    tuple[list[int], list[int], list[float], list[float]]
    | tuple[int, float, None, None]
):
    """Factor ``A + alpha diag(A)`` on the lower pattern, or report the failure.

    Returns:
        ``(pointer, columns, values, diagonal)`` of ``L`` on success, else
        ``(row, pivot, None, None)``.

    References:
        [EQ-LINALG-ILU-002].

    """
    n = len(diagonal)
    pointer = [0]
    columns: list[int] = []
    values: list[float] = []
    ldiag: list[float] = []
    row_cols: list[list[int]] = []
    row_vals: list[list[float]] = []
    for i in range(n):
        computed: dict[int, float] = {}
        cols_i: list[int] = []
        vals_i: list[float] = []
        for j, a_ij in lower[i]:
            s = a_ij
            cj, vj = row_cols[j], row_vals[j]
            counts.index_probes += len(cj)
            for t, k in enumerate(cj):
                known = computed.get(k)
                if known is not None:
                    s -= known * vj[t]
                    counts.multiply_adds += 1
            entry = s / ldiag[j]
            counts.divisions += 1
            if not math.isfinite(entry):
                return i, entry, None, None
            computed[j] = entry
            cols_i.append(j)
            vals_i.append(entry)
        shifted = diagonal[i] * (1.0 + alpha)
        pivot = shifted
        for v in vals_i:
            pivot -= v * v
            counts.multiply_adds += 1
        if not (pivot > floor * shifted) or not math.isfinite(pivot):
            return i, pivot, None, None
        counts.square_roots += 1
        ldiag.append(math.sqrt(pivot))
        row_cols.append(cols_i)
        row_vals.append(vals_i)
        columns.extend(cols_i)
        values.extend(vals_i)
        pointer.append(len(columns))
    return pointer, columns, values, ldiag


@_equation("EQ-LINALG-ILU-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5.8, Eqs. (11.5.6)-(11.5.9)",
    review="equation_read",
    relation="background",
    note=(
        "Gives incomplete Cholesky for a prescribed zero pattern, here chosen "
        "from the input lower triangle."
    ),
)
@_scientific_method(
    "uncertis.ic0", operation="numerics.linalg.preconditioner_factorization"
)
def ic0(
    matrix: CSRMatrix | CSCMatrix,
    *,
    shift: Literal["manteuffel", "none"] = "manteuffel",
    symmetry_tolerance: float = 0.0,
    pivot_floor: float = 1e-12,
    initial_shift: float = 1e-3,
    growth: float = 2.0,
    max_attempts: int = 40,
) -> IC0Preconditioner:
    """Compute the IC(0) factor of a symmetric matrix with a positive diagonal.

    Only the lower triangle is read. Row by row,
    ``l_ij = (a_ij - sum_k l_ik l_jk) / l_jj`` over the stored ``j < i`` (the
    sum runs over the ``k`` stored in both rows) and
    ``l_ii = sqrt(a_ii - sum_k l_ik^2)`` [EQ-LINALG-ILU-002]. When the radicand
    is not above ``pivot_floor`` times the (shifted) diagonal the factor of
    that matrix does not exist, and the policy decides: ``"none"`` raises;
    ``"manteuffel"`` factors ``A + alpha diag(A)`` for
    ``alpha = 0, initial_shift, initial_shift * growth, ...`` until an
    attempt succeeds, a Manteuffel-type shift (the shift of the diagonally
    scaled matrix, classical, not read), and records every attempt. For a
    symmetric matrix that is an H-matrix with a positive diagonal the
    factorization of ``A + alpha diag(A)`` exists for large enough ``alpha``,
    so the loop ends; if ``max_attempts`` is exhausted the function raises.
    For a tridiagonal matrix there is no fill and ``L`` is the exact
    Cholesky factor.

    Args:
        matrix: Square CSR (or CSC, converted) matrix, symmetric within
            ``symmetry_tolerance`` with a stored positive diagonal.
        shift: ``"manteuffel"`` (default) or ``"none"``.
        symmetry_tolerance: Relative tolerance of the symmetry check
            (default ``0.0``: exact).
        pivot_floor: Relative floor of an acceptable radicand, ``>= 0``.
        initial_shift: First nonzero ``alpha``, ``> 0``.
        growth: Factor ``> 1`` between consecutive shifts.
        max_attempts: Most attempts including the unshifted one.

    Returns:
        An :class:`IC0Preconditioner` (declared ``"spd"``).

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square, not symmetric within the
            tolerance, has a non-positive or missing diagonal entry, an
            option is invalid, a pivot fails with ``shift="none"`` (the
            message names the row and the value), or no attempt succeeds.

    Equation:
        [EQ-LINALG-ILU-002].

    References:
        [EQ-LINALG-ILU-002], [REF-GOLUB-VANLOAN-2013, Chapter 11] (classical,
        not read).

    """
    a = _as_csr(matrix, "matrix")
    if shift not in ("manteuffel", "none"):
        raise ValueError("shift must be 'manteuffel' or 'none'")
    floor = float(pivot_floor)
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("pivot_floor must be finite and non-negative")
    first = _finite_positive(initial_shift, "initial_shift")
    ratio = _finite_positive(growth, "growth")
    if ratio <= 1.0:
        raise ValueError("growth must exceed 1")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise TypeError("max_attempts must be an integer")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    report = a.symmetry_report(tolerance=symmetry_tolerance)
    if not report.symmetric:
        raise ValueError(
            "matrix is not symmetric: the largest asymmetry is "
            f"{report.max_asymmetry!r} at {report.worst_position}"
        )
    n = a.shape[0]
    ptr, ind, val = a.indptr, a.indices, a.data
    lower: list[list[tuple[int, float]]] = []
    diagonal: list[float] = []
    for i in range(n):
        entries: list[tuple[int, float]] = []
        d: float | None = None
        for p in range(ptr[i], ptr[i + 1]):
            if ind[p] < i:
                entries.append((ind[p], val[p]))
            elif ind[p] == i:
                d = val[p]
        if d is None:
            raise ValueError(f"row {i} has no stored diagonal entry")
        if not d > 0.0:
            raise ValueError(f"IC(0) needs a positive diagonal; entry {i} is {d!r}")
        lower.append(entries)
        diagonal.append(d)
    counts = _IcCounts()
    attempts: list[ShiftAttempt] = []
    alpha = 0.0
    for attempt in range(max_attempts):
        outcome = _ic_attempt(lower, diagonal, alpha, floor, counts)
        if outcome[2] is None:
            row, pivot = outcome[0], outcome[1]
            assert isinstance(row, int)
            attempts.append(ShiftAttempt(alpha, row, float(pivot)))
            if shift == "none":
                raise IncompleteFactorizationError(
                    f"IC(0) pivot of row {row} is {pivot!r}, not above "
                    f"{floor!r} times the diagonal; the factor does not exist "
                    "for this matrix and shift='none' forbids a shift",
                    tuple(attempts),
                )
            alpha = first if attempt == 0 else alpha * ratio
            continue
        pointer, columns, values, ldiag = outcome
        assert isinstance(pointer, list) and ldiag is not None
        assert isinstance(columns, list) and isinstance(values, list)
        attempts.append(ShiftAttempt(alpha, None, None))
        cost = IncompleteSetupCost(
            stored_entries=len(values) + n,
            multiply_adds=counts.multiply_adds,
            divisions=counts.divisions,
            square_roots=counts.square_roots,
            attempts=len(attempts),
            apply_multiply_adds=2 * len(values) + 2 * n,
            index_probes=counts.index_probes,
        )
        if alpha > 0.0:
            warnings.warn(
                f"IC(0) needed a diagonal shift alpha = {alpha!r} after "
                f"{len(attempts) - 1} failed attempts; the factor is that of "
                "A + alpha diag(A), and success does not show that A is "
                "positive definite",
                RuntimeWarning,
                stacklevel=2,
            )
        return IC0Preconditioner(
            pointer, columns, values, ldiag, alpha, tuple(attempts), cost
        )
    raise IncompleteFactorizationError(
        f"IC(0) failed for all {len(attempts)} shifts tried, "
        f"{attempts[0].shift!r} to {attempts[-1].shift!r}; the shifted matrix "
        "still has a non-positive pivot (the matrix may be indefinite, or "
        "max_attempts is too small)",
        tuple(attempts),
    )


# ---------------------------------------------------------------------------
# SSOR
# ---------------------------------------------------------------------------


class SSORPreconditioner(_IncompleteBase):
    """Operator ``M^-1`` for the SSOR splitting of a CSR matrix.

    ``M = (D + w L) D^-1 (D + w U) / (w (2 - w))`` with ``A = L + D + U`` the
    splitting into strictly lower, diagonal and strictly upper parts. If the
    matrix is symmetric (within the tolerance given) and its diagonal is
    positive, the upper part is taken as ``L'`` (the lower triangle is read)
    and the operator is declared ``"spd"``; otherwise it is declared
    ``"general"``.

    Attributes:
        omega: The relaxation parameter ``w``.

    References:
        [EQ-LINALG-ILU-003].

    """

    __slots__ = ("_diag", "_lower", "_upper", "omega")

    @_equation("EQ-LINALG-ILU-003")
    def __init__(
        self,
        lower: tuple[tuple[tuple[int, float], ...], ...],
        upper: tuple[tuple[tuple[int, float], ...], ...],
        diagonal: tuple[float, ...],
        omega: float,
        declared: str,
        cost: IncompleteSetupCost,
    ) -> None:
        """Store the splitting.

        Args:
            lower: Strictly lower entries ``(j, a_ij)`` of every row.
            upper: Strictly upper entries of every row.
            diagonal: The diagonal ``d`` (nonzero).
            omega: The relaxation parameter.
            declared: ``"spd"`` or ``"general"``.
            cost: The setup cost.

        References:
            [EQ-LINALG-ILU-003]. No equation is evaluated here.

        """
        super().__init__(len(diagonal), "SSOR preconditioner", declared, cost)
        self._lower = lower
        self._upper = upper
        self._diag = diagonal
        self.omega = omega

    @_equation("EQ-LINALG-ILU-003")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Solve ``(D + w L) y = w (2 - w) r``, then ``(D + w U) z = D y``.

        References:
            [EQ-LINALG-ILU-003].

        """
        self.applications += 1
        w = self.omega
        n = self.shape[0]
        d = self._diag
        c = w * (2.0 - w)
        y = [0.0] * n
        for i in range(n):
            s = c * vector[i]
            for j, a in self._lower[i]:
                s -= w * a * y[j]
            y[i] = s / d[i]
        z = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = y[i]
            for j, a in self._upper[i]:
                s -= (w / d[i]) * a * z[j]
            z[i] = s
        return z

    @_equation("EQ-LINALG-ILU-003")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Solve ``(D + w U)' s = w (2 - w) r``, then ``(D + w L)' z = D s``.

        References:
            [EQ-LINALG-ILU-003].

        """
        self.transpose_applications += 1
        w = self.omega
        n = self.shape[0]
        d = self._diag
        c = w * (2.0 - w)
        acc = [c * v for v in vector]
        s = [0.0] * n
        for i in range(n):
            s[i] = acc[i] / d[i]
            for j, a in self._upper[i]:
                acc[j] -= w * a * s[i]
        acc = [d[i] * s[i] for i in range(n)]
        z = [0.0] * n
        for i in range(n - 1, -1, -1):
            z[i] = acc[i] / d[i]
            for j, a in self._lower[i]:
                acc[j] -= w * a * z[i]
        return z


@_equation("EQ-LINALG-ILU-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5.3, p. 653",
    review="equation_read",
    relation="background",
    note=(
        "Gives the symmetric SOR split preconditioner, subject to the "
        "implementation's sign convention and normalization."
    ),
)
@_scientific_method(
    "uncertis.ssor", operation="numerics.linalg.sparse_preconditioner_setup"
)
def ssor(
    matrix: CSRMatrix | CSCMatrix,
    *,
    omega: float = 1.0,
    symmetry_tolerance: float = 0.0,
) -> SSORPreconditioner:
    """Build the SSOR preconditioner of a square CSR matrix.

    ``M = (D + w L) D^-1 (D + w U) / (w (2 - w))`` for ``0 < w < 2``
    [EQ-LINALG-ILU-003]; ``w = 1`` is the symmetric Gauss-Seidel
    preconditioner. For a symmetric ``A`` with a positive diagonal ``M`` is
    symmetric positive definite for every ``w`` in ``(0, 2)``, whether or not
    ``A`` is positive definite (``D + w L`` is nonsingular and ``M = C C'``
    with ``C = (D + w L) D^(-1/2) / sqrt(w (2 - w))``). No factorization is
    made: the setup only splits the matrix.

    Args:
        matrix: Square CSR (or CSC, converted) matrix with a stored nonzero
            diagonal.
        omega: Relaxation parameter, strictly between 0 and 2.
        symmetry_tolerance: Relative tolerance of the symmetry test that
            decides the declared property (default ``0.0``: exact).

    Returns:
        An :class:`SSORPreconditioner`.

    Raises:
        TypeError: If ``matrix`` is not a sparse matrix.
        ValueError: If the matrix is not square, ``omega`` is outside
            ``(0, 2)``, or a diagonal entry is missing, zero or not finite.

    Equation:
        [EQ-LINALG-ILU-003].

    References:
        [EQ-LINALG-ILU-003], [REF-GOLUB-VANLOAN-2013, Chapter 11] (classical,
        not read).

    """
    a = _as_csr(matrix, "matrix")
    if isinstance(omega, bool) or not isinstance(omega, (int, float)):
        raise TypeError("omega must be a real number")
    w = float(omega)
    if not (math.isfinite(w) and 0.0 < w < 2.0):
        raise ValueError("omega must lie strictly between 0 and 2")
    n = a.shape[0]
    ptr, ind, val = a.indptr, a.indices, a.data
    lower: list[list[tuple[int, float]]] = []
    upper: list[list[tuple[int, float]]] = []
    diagonal: list[float] = []
    for i in range(n):
        low: list[tuple[int, float]] = []
        up: list[tuple[int, float]] = []
        d: float | None = None
        for p in range(ptr[i], ptr[i + 1]):
            if ind[p] < i:
                low.append((ind[p], val[p]))
            elif ind[p] > i:
                up.append((ind[p], val[p]))
            else:
                d = val[p]
        if d is None or d == 0.0:
            raise ValueError(f"SSOR needs a nonzero stored diagonal; row {i} has none")
        lower.append(low)
        upper.append(up)
        diagonal.append(d)
    report = a.symmetry_report(tolerance=symmetry_tolerance)
    spd = report.symmetric and all(d > 0.0 for d in diagonal)
    if spd:
        mirrored: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for i in range(n):
            for j, v in lower[i]:
                mirrored[j].append((i, v))
        upper = mirrored
    entries = sum(map(len, lower)) + sum(map(len, upper)) + n
    cost = IncompleteSetupCost(
        stored_entries=entries,
        multiply_adds=0,
        divisions=0,
        square_roots=0,
        attempts=1,
        apply_multiply_adds=entries + n,
    )
    return SSORPreconditioner(
        tuple(tuple(r) for r in lower),
        tuple(tuple(r) for r in upper),
        tuple(diagonal),
        w,
        "spd" if spd else "general",
        cost,
    )


# ---------------------------------------------------------------------------
# Plugging into the Krylov solvers
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-ILU-001")
@_scientific_method(
    "uncertis.declared_property",
    operation="numerics.linalg.preconditioner_property_query",
)
def declared_property(preconditioner: LinearOperator) -> str | None:
    """Return the declared property of a preconditioner operator.

    The value of the ``declared_property`` attribute (``"spd"`` or
    ``"general"``) of the operator, also through
    :class:`~uncertis.numerics.linalg.CountingOperator` wrappers, so a user operator may
    carry one. The Jacobi and block-Jacobi preconditioners and the identity
    are ``"spd"`` by construction. Any other operator, whose property is
    unknown, gives ``None``.

    Args:
        preconditioner: A preconditioner operator.

    Returns:
        The property string or ``None``.

    References:
        [EQ-LINALG-ILU-001]. No equation is evaluated.

    """
    inner: object = preconditioner
    while isinstance(inner, CountingOperator):
        inner = inner.base
    declared = getattr(inner, "declared_property", None)
    if declared in ("spd", "general"):
        return str(declared)
    if isinstance(
        inner,
        (JacobiPreconditioner, BlockJacobiPreconditioner, IdentityOperator),
    ):
        return "spd"
    return None


@_equation("EQ-LINALG-ILU-001")
def _require_spd(preconditioner: LinearOperator, method: str, assume_spd: bool) -> None:
    """Refuse a preconditioner that is not declared SPD.

    References:
        [EQ-LINALG-ILU-001]. No equation is evaluated.

    """
    declared = declared_property(preconditioner)
    if declared != "spd" and not (assume_spd and declared is None):
        raise ValueError(
            f"{method} needs a preconditioner declared SPD; this one is "
            f"declared {declared!r}; for an operator of unknown property that "
            "you know to be SPD pass assume_spd=True"
        )


@_equation("EQ-LINALG-ILU-001")
@_equation("EQ-LINALG-KRY-011")
@_scientific_method(
    "uncertis.preconditioned_cg", operation="numerics.linalg.spd_linear_solve"
)
def preconditioned_cg(
    operator: LinearOperator,
    data: Sequence[float],
    preconditioner: LinearOperator,
    *,
    assume_spd: bool = False,
    **options: object,
) -> KrylovResult:
    """Run conjugate gradient with a declared SPD preconditioner ``M``.

    Delegates to :func:`~uncertis.numerics.linalg.conjugate_gradient`.

    Args:
        operator: Symmetric positive-definite operator.
        data: Right-hand side.
        preconditioner: Operator applying ``M^-1`` declared SPD (see
            :func:`declared_property`).
        assume_spd: Accept an operator of unknown property (one without a
            ``declared_property``) on the caller's word; an operator declared
            ``"general"`` is still refused.
        **options: Keyword options of ``conjugate_gradient``.

    Returns:
        The result of ``conjugate_gradient``.

    Raises:
        ValueError: If the preconditioner is not declared SPD.

    References:
        [EQ-LINALG-ILU-001], [EQ-LINALG-KRY-011].

    """
    _require_spd(preconditioner, "conjugate gradients", assume_spd)
    return conjugate_gradient(
        operator,
        data,
        preconditioner=preconditioner,
        **options,  # type: ignore[arg-type]
    )


@_equation("EQ-LINALG-ILU-001")
@_equation("EQ-LINALG-PMR-001")
@_scientific_method(
    "uncertis.preconditioned_minres", operation="numerics.linalg.symmetric_linear_solve"
)
def preconditioned_minres(
    operator: LinearOperator,
    data: Sequence[float],
    preconditioner: LinearOperator,
    *,
    assume_spd: bool = False,
    **options: object,
) -> KrylovResult:
    """Run :func:`~uncertis.numerics.linalg.minres` with a declared SPD ``M``.

    Args:
        operator: Symmetric operator.
        data: Right-hand side.
        preconditioner: Operator applying ``M^-1`` declared SPD; a general
            ILU(0) preconditioner is refused.
        assume_spd: Accept an operator of unknown property on the caller's
            word; an operator declared ``"general"`` is still refused.
        **options: Keyword options of ``minres``.

    Returns:
        The result of ``minres``.

    Raises:
        ValueError: If the preconditioner is not declared SPD.

    References:
        [EQ-LINALG-ILU-001], [EQ-LINALG-PMR-001].

    """
    _require_spd(preconditioner, "MINRES", assume_spd)
    return minres(
        operator,
        data,
        preconditioner=preconditioner,
        **options,  # type: ignore[arg-type]
    )


@_equation("EQ-LINALG-GMRES-001")
@_equation("EQ-LINALG-ILU-001")
@_scientific_method(
    "uncertis.preconditioned_gmres",
    operation="numerics.linalg.nonsymmetric_linear_solve",
)
def preconditioned_gmres(
    operator: LinearOperator,
    data: Sequence[float],
    preconditioner: LinearOperator,
    **options: object,
) -> GMRESResult:
    """Run :func:`~uncertis.numerics.linalg.gmres` with right preconditioning.

    Any of the operators of this module is accepted (the solver minimizes the
    unpreconditioned residual, so no symmetry is needed).

    Args:
        operator: Square operator.
        data: Right-hand side.
        preconditioner: Operator applying ``M^-1``.
        **options: Keyword options of ``gmres``.

    Returns:
        The result of ``gmres``.

    References:
        [EQ-LINALG-ILU-001], [EQ-LINALG-GMRES-001].

    """
    return gmres(
        operator,
        data,
        preconditioner=preconditioner,
        **options,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Measured study
# ---------------------------------------------------------------------------


@_equation("EQ-LINALG-SPARSE-004")
def sparse_convection_diffusion_2d(
    nx: int, ny: int | None = None, *, convection: float = 0.0
) -> CSRMatrix:
    """Return the five-point central-difference convection-diffusion matrix.

    ``-Laplace(u) + c u_x`` on a unit-square grid with Dirichlet values
    eliminated, scaled by ``h^2``: ``4`` on the diagonal, ``-1 - b / 2`` for
    the west neighbour and ``-1 + b / 2`` for the east one (``b = convection``
    is the cell Peclet number ``c h``), ``-1`` north and south. The unknown
    ``(ix, iy)`` has number ``ix + nx iy``. ``convection = 0`` is the
    Poisson matrix of :func:`~uncertis.numerics.linalg.sparse_poisson_2d`; ``b != 0``
    makes the matrix nonsymmetric, and ``|b| < 2`` keeps it an M-matrix.

    Args:
        nx: Interior points in the fast direction, ``>= 1``.
        ny: Interior points in the slow direction (default ``nx``).
        convection: The cell Peclet number ``b``.

    Returns:
        The ``nx ny x nx ny`` CSR matrix.

    Raises:
        ValueError: If a count is below 1 or ``convection`` is not finite.

    References:
        [EQ-LINALG-SPARSE-004] (``convection = 0`` is the Poisson matrix of
        that record); the central-difference stencil is classical, not read.

    """
    ny_value = nx if ny is None else ny
    if nx < 1 or ny_value < 1:
        raise ValueError("the grid needs at least one point per direction")
    b = float(convection)
    if not math.isfinite(b):
        raise ValueError("convection must be finite")
    triplets: list[tuple[int, int, float]] = []
    for iy in range(ny_value):
        for ix in range(nx):
            row = ix + nx * iy
            triplets.append((row, row, 4.0))
            if ix > 0:
                triplets.append((row, row - 1, -1.0 - 0.5 * b))
            if ix < nx - 1:
                triplets.append((row, row + 1, -1.0 + 0.5 * b))
            if iy > 0:
                triplets.append((row, row - nx, -1.0))
            if iy < ny_value - 1:
                triplets.append((row, row + nx, -1.0))
    size = nx * ny_value
    return from_triplets((size, size), triplets).to_csr()


@dataclass(frozen=True, slots=True)
class PreconditionerStudyRow:
    """One measured run of :func:`preconditioner_study`.

    Attributes:
        method: ``"cg"``, ``"minres"`` or ``"gmres"``.
        preconditioner: Label of the preconditioner.
        declared: Its declared property.
        outcome: ``"refused"`` when the method needs an SPD preconditioner
            and this one is not declared SPD (nothing was run), otherwise
            the solver ``status``.
        converged: Whether the solver reported success.
        iterations: Iterations (inner steps for GMRES); ``0`` if refused.
        operator_products: Products with ``A`` counted by the solver,
            including its final check.
        preconditioner_applications: Applications of ``M^-1`` counted around
            the preconditioner.
        setup_multiply_adds: Multiply-adds of the setup (``0`` for the
            identity and for Jacobi, whose setup is a diagonal read).
        relative_residual: ``||b - A x|| / ||b||`` recomputed here from the
            returned iterate (``nan`` if refused).
        relative_error: ``||x - x_true|| / ||x_true||`` when a reference
            solution was given, else ``nan``.
        shift: The relative diagonal shift of an IC(0) preconditioner (``0.0``
            for every other one).

    References:
        [EQ-LINALG-ILU-001]. No equation is evaluated.

    """

    method: str
    preconditioner: str
    declared: str
    outcome: str
    converged: bool
    iterations: int
    operator_products: int
    preconditioner_applications: int
    setup_multiply_adds: int
    relative_residual: float
    relative_error: float
    shift: float = 0.0


@_equation("EQ-LINALG-ILU-001")
@_scientific_method(
    "uncertis.preconditioner_study",
    operation="numerics.linalg.preconditioner_comparison",
)
def preconditioner_study(
    matrix: CSRMatrix,
    rhs: Sequence[float],
    preconditioners: Sequence[tuple[str, LinearOperator]],
    *,
    methods: Sequence[str] = ("cg", "gmres"),
    tolerance: float = 1e-8,
    max_iterations: int | None = None,
    restart: int | None = None,
    reference: Sequence[float] | None = None,
) -> tuple[PreconditionerStudyRow, ...]:
    """Run the Krylov solvers over a list of preconditioners and record counts.

    For every method and every ``(label, M)`` the solver is run with ``M`` as
    the preconditioner; a method that needs an SPD preconditioner records the
    row ``"refused"`` for a preconditioner that is not declared SPD. The true
    relative residual is recomputed here from ``A.matvec``. The table reports
    what happened on the given matrix; it supports no claim about other
    matrices, sizes or tolerances.

    Args:
        matrix: Square CSR matrix (symmetric positive definite for ``"cg"``
            and ``"minres"`` to be meaningful).
        rhs: Right-hand side ``b``.
        preconditioners: Pairs ``(label, operator applying M^-1)``.
        methods: Any of ``"cg"``, ``"minres"``, ``"gmres"``.
        tolerance: Relative residual tolerance of every solver.
        max_iterations: Iteration cap passed on (solver default if ``None``).
        restart: GMRES restart length (solver default if ``None``).
        reference: Optional exact solution for ``relative_error``.

    Returns:
        One :class:`PreconditionerStudyRow` per method and preconditioner,
        methods in the order given.

    Raises:
        ValueError: If a method name is unknown.

    References:
        [EQ-LINALG-ILU-001].

    """
    if restart is not None:
        integer_at_least(restart, "restart", 0)
    a = _as_csr(matrix, "matrix")
    b = list(rhs)
    bnorm = _norm2(b)
    rows: list[PreconditionerStudyRow] = []
    for method in methods:
        if method not in ("cg", "minres", "gmres"):
            raise ValueError(f"unknown method {method!r}")
        for label, op in preconditioners:
            declared = declared_property(op) or "unknown"
            setup = (
                op.setup_cost.multiply_adds if isinstance(op, _IncompleteBase) else 0
            )
            shift = op.shift if isinstance(op, IC0Preconditioner) else 0.0
            if method in ("cg", "minres") and declared != "spd":
                rows.append(
                    PreconditionerStudyRow(
                        method,
                        label,
                        declared,
                        "refused",
                        False,
                        0,
                        0,
                        0,
                        setup,
                        math.nan,
                        math.nan,
                        shift,
                    )
                )
                continue
            counted = CountingOperator(op)
            options: dict[str, object] = {"tolerance": tolerance}
            if max_iterations is not None:
                options["max_iterations"] = max_iterations
            if method == "gmres":
                if restart is not None:
                    options["restart"] = restart
                result: KrylovResult = gmres(
                    a,
                    b,
                    preconditioner=counted,
                    **options,  # type: ignore[arg-type]
                )
                outcome = result.status
            elif method == "cg":
                result = conjugate_gradient(
                    a,
                    b,
                    preconditioner=counted,
                    **options,  # type: ignore[arg-type]
                )
                outcome = result.status
            else:
                result = minres(
                    a,
                    b,
                    preconditioner=counted,
                    **options,  # type: ignore[arg-type]
                )
                outcome = result.status
            x = result.solution
            residual = [bi - ai for bi, ai in zip(b, a.matvec(x), strict=True)]
            relative = _norm2(residual) / bnorm if bnorm > 0.0 else _norm2(residual)
            error = math.nan
            if reference is not None:
                scale = _norm2(reference)
                gap = _norm2([u - v for u, v in zip(x, reference, strict=True)])
                error = gap / scale if scale > 0.0 else gap
            rows.append(
                PreconditionerStudyRow(
                    method,
                    label,
                    declared,
                    outcome,
                    result.status == "converged",
                    result.iterations,
                    result.counts.forward,
                    counted.counts.forward,
                    setup,
                    relative,
                    error,
                    shift,
                )
            )
    return tuple(rows)
