"""Selectable dense-kernel backends behind one tuple-in, tuple-out boundary.

The dense consumers whose cost grows as ``n^3`` (Gaussian-process fitting
and prediction, multivariate-normal densities and sampling) reach their
factorizations and solves through a :class:`DenseBackend`. Two backends are
provided:

* :class:`PythonBackend`, the default reference backend, wraps the
  dependency-free routines of :mod:`uncertis.numerics.linalg.dense` unchanged, so
  results are bit-identical to calling those functions directly;
* :class:`NumPyBackend` delegates to NumPy's LAPACK-backed ``cholesky``,
  ``eigh``, and BLAS matrix products. NumPy is imported only when this
  backend is constructed, which happens only on explicit selection
  (``set_backend("numpy")`` or ``use_backend("numpy")``); it is an optional
  extra (``pip install uncertis[numerics]``).

Both backends accept and return immutable tuples (``Vector`` and
``Matrix``); arrays never cross the boundary, so the public API is the same
whichever backend is active. Both apply the same jitter policy: the
diagonal shift ``delta`` of a factorization is an explicit argument, zero
by default, never chosen or enlarged by the backend [EQ-LINALG-010]. A
matrix that is not positive definite after the requested shift raises
``ValueError`` in both backends.

Both factorizations read only the lower triangle. An opt-in
``symmetry_tolerance`` keyword on ``cholesky``, ``factorize`` and
``solve_spd`` refuses an asymmetric matrix before factorizing
[EQ-LINALG-FACT-002]; the default ``None`` keeps the lower-triangle
behaviour that existing callers rely on. The keyword is on the concrete
backends and on :class:`SymmetryGuardedBackend`, not on :class:`DenseBackend`,
so that a backend written against the older protocol still conforms to it
statically. A retained factorization also
offers ``solve_many`` (``k`` right-hand sides against one factor) and
``scaled_residual`` (the normwise backward error of a computed solution,
[EQ-LINALG-FACT-001]); both are declared by
:class:`ReusableCholeskyFactorization`, which extends
:class:`CholeskyFactorization` without changing it, so a factorization object
written against the older protocol stays valid.

The active backend is process-wide state. :func:`use_backend` restores the
previous backend on exit, also when the body raises; it does not isolate
threads that run concurrently.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Protocol, runtime_checkable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import dense
from uncertis.numerics.linalg.dense import Matrix, ScaledResidual, Vector

PYTHON_BACKEND = "python"
"""Name of the dependency-free reference backend (the default)."""

NUMPY_BACKEND = "numpy"
"""Name of the optional NumPy backend."""

_NUMPY_HINT = (
    "the 'numpy' dense backend requires NumPy; install it with "
    "'pip install uncertis[numerics]' or keep the default 'python' "
    "backend"
)


@_equation("EQ-LINALG-010")
@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_jitter(jitter: float) -> float:
    """Validate an explicit diagonal shift ``delta >= 0``.

    Args:
        jitter: Requested shift.

    Returns:
        The shift as a finite float.

    Raises:
        TypeError: If ``jitter`` is not real.
        ValueError: If it is negative or non-finite.

    References:
        [EQ-LINALG-010], project validation policy [REF-UNCERTIS-VALIDATION].

    """
    shift = require_finite_real(jitter, name="jitter")
    if shift < 0.0:
        raise ValueError("jitter must be non-negative")
    return shift


@_equation("EQ-LINALG-010")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def _shifted(matrix: Matrix, shift: float) -> Matrix:
    """Return ``A + delta I`` for a square tuple matrix.

    Args:
        matrix: Square matrix.
        shift: Diagonal shift ``delta``.

    Returns:
        The shifted matrix.

    Equation:
        [EQ-LINALG-010].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    return tuple(
        tuple(
            value + shift if row == column else value
            for column, value in enumerate(values)
        )
        for row, values in enumerate(matrix)
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
)
def _lower_times(lower: Matrix, vector: Vector) -> Vector:
    """Return ``L z`` reading only the lower triangle, with ``math.fsum`` sums.

    Args:
        lower: Lower-triangular matrix.
        vector: Vector of matching length.

    Returns:
        Product ``L z``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1], [REF-PYTHON-MATH].
        No named equation is needed.

    """
    return tuple(
        math.fsum(lower[row][column] * vector[column] for column in range(row + 1))
        for row in range(len(lower))
    )


@_equation("EQ-LINALG-002")
def _check_columns(rhs_columns: Sequence[Vector], size: int) -> tuple[Vector, ...]:
    """Return the right-hand-side columns as tuples after a shape check.

    Args:
        rhs_columns: Sequence of ``k >= 1`` columns, each of length ``size``.
        size: Order ``n`` of the factorized matrix.

    Returns:
        The columns as a tuple of tuples.

    Raises:
        ValueError: If there is no column or a column has the wrong length.

    References:
        [EQ-LINALG-002]. No further equation is evaluated.

    """
    columns = tuple(tuple(column) for column in rhs_columns)
    if not columns:
        raise ValueError("at least one right-hand-side column is required")
    if any(len(column) != size for column in columns):
        raise ValueError("every right-hand-side column must match the matrix")
    return columns


@runtime_checkable
class CholeskyFactorization(Protocol):
    """A retained factorization ``A + delta I = L L'`` and its solves.

    A factorization keeps the backend's native storage, so repeated solves
    against one matrix (predictions, density evaluations, samples) do not
    convert the factor again. Every method returns tuples.

    References:
        [EQ-LINALG-001], [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """

    @property
    @_equation("EQ-LINALG-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def lower(self) -> Matrix:
        """Lower factor ``L`` as a square tuple matrix (zeros above the diagonal).

        References:
            [EQ-LINALG-001], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @property
    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def jitter(self) -> float:
        """Diagonal shift ``delta`` that was added before factorizing.

        References:
            [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_lower(self, right_hand_side: Vector) -> Vector:
        """Return ``L^-1 b`` by forward substitution.

        References:
            [EQ-LINALG-002], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        ...

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve(self, right_hand_side: Vector) -> Vector:
        """Return ``(L L')^-1 b`` by forward and back substitution.

        References:
            [EQ-LINALG-002], [EQ-LINALG-003], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        ...

    @_equation("EQ-DIST-MVN-005")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def multiply_lower(self, vector: Vector) -> Vector:
        """Return ``L z`` (the Gaussian sampling transform).

        References:
            [EQ-DIST-MVN-005], [REF-GOLUB-VANLOAN-2013, Section 1.1].

        """
        ...

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def log_det(self) -> float:
        """Return ``log det (L L') = 2 sum_i log L_ii``.

        References:
            [EQ-LINALG-006], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @_equation("EQ-LINALG-011")
    @_source("REF-HIGHAM-2002", where="Chapter 14", relation="background")
    def inverse(self) -> Matrix:
        """Return the symmetrized inverse ``L^-T L^-1``.

        References:
            [EQ-LINALG-011], [REF-HIGHAM-2002, Chapter 14].

        """
        ...


@runtime_checkable
class ReusableCholeskyFactorization(CholeskyFactorization, Protocol):
    """A :class:`CholeskyFactorization` that also solves many columns at once.

    This is a separate protocol so that factorization objects written
    against :class:`CholeskyFactorization` alone remain valid instances of
    it. Both factorizations returned by :class:`PythonBackend` and
    :class:`NumPyBackend` satisfy this one.

    References:
        [EQ-LINALG-FACT-001], [EQ-LINALG-002], [EQ-LINALG-003].

    """

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    def solve_many(self, rhs_columns: Sequence[Vector]) -> tuple[Vector, ...]:
        """Return ``(L L')^-1 b_j`` for every column ``b_j``.

        References:
            [EQ-LINALG-002], [EQ-LINALG-003].

        """
        ...

    @_equation("EQ-LINALG-FACT-001")
    def scaled_residual(
        self,
        matrix: Matrix,
        solution: Vector,
        right_hand_side: Vector,
        *,
        norm: str = "inf",
    ) -> ScaledResidual:
        """Return the normwise backward error of ``solution``.

        References:
            [EQ-LINALG-FACT-001].

        """
        ...


@runtime_checkable
class WhiteningCholeskyFactorization(CholeskyFactorization, Protocol):
    """A :class:`CholeskyFactorization` that whitens many columns at once.

    It is a separate protocol so that objects written against
    :class:`CholeskyFactorization` alone stay valid instances of it. Both
    factorizations returned by :class:`PythonBackend` and
    :class:`NumPyBackend` satisfy this one (ADR-0358).

    References:
        [EQ-LINALG-002], [EQ-DIST-MVN-008].

    """

    @_equation("EQ-DIST-MVN-008")
    @_equation("EQ-LINALG-002")
    def whitened_squared_norms(
        self, centered_columns: Sequence[Vector]
    ) -> tuple[float, ...]:
        """Return ``|L^-1 c_j|^2`` for every column ``c_j``.

        References:
            [EQ-LINALG-002], [EQ-DIST-MVN-008].

        """
        ...


@runtime_checkable
class DenseBackend(Protocol):
    """The dense kernels that the ``n^3`` consumers of the library need.

    An implementation accepts and returns tuple vectors and matrices only,
    raises ``ValueError`` for a matrix that is not positive definite (after
    the explicit ``jitter`` shift) or a singular triangular matrix, and never
    regularizes silently.

    References:
        [EQ-LINALG-001], [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Chapters 1-4],
        [REF-LAPACK-1999, Chapter 2].

    """

    @property
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def name(self) -> str:
        """Registry name of the backend.

        References:
            [REF-LAPACK-1999, Chapter 2]. No equation is evaluated.

        """
        ...

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def cholesky(self, matrix: Matrix, *, jitter: float = 0.0) -> Matrix:
        """Return the lower factor of ``A + delta I``.

        References:
            [EQ-LINALG-001], [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def factorize(
        self, matrix: Matrix, *, jitter: float = 0.0
    ) -> CholeskyFactorization:
        """Return a retained factorization of ``A + delta I``.

        References:
            [EQ-LINALG-001], [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_lower(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L x = b`` by forward substitution.

        References:
            [EQ-LINALG-002], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        ...

    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_upper(self, upper: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``U x = b`` by back substitution.

        References:
            [EQ-LINALG-003], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        ...

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def cholesky_solve(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L L' x = b`` from a lower factor.

        References:
            [EQ-LINALG-002], [EQ-LINALG-003], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        ...

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Sections 3.1 and 4.2",
        relation="background",
    )
    def solve_spd(self, matrix: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``A x = b`` for symmetric positive-definite ``A``.

        References:
            [EQ-LINALG-001], [EQ-LINALG-002], [EQ-LINALG-003],
            [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

        """
        ...

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def log_det_spd(self, matrix: Matrix) -> float:
        """Return ``log det A`` for symmetric positive-definite ``A``.

        References:
            [EQ-LINALG-006], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        ...

    @_equation("EQ-LINALG-011")
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Sections 3.1 and 4.2",
        relation="background",
    )
    def inverse_spd(self, matrix: Matrix) -> Matrix:
        """Return the symmetrized inverse of symmetric positive-definite ``A``.

        References:
            [EQ-LINALG-011], [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

        """
        ...

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def matmul(self, left: Matrix, right: Matrix) -> Matrix:
        """Return the product ``A B``.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

        """
        ...

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def matvec(self, matrix: Matrix, vector: Vector) -> Vector:
        """Return the product ``A x``.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

        """
        ...

    @_equation("EQ-LINALG-005")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
    def symmetric_eigen(self, matrix: Matrix) -> tuple[Vector, Matrix]:
        """Return ascending eigenvalues and eigenvector columns of symmetric ``A``.

        References:
            [EQ-LINALG-005], [REF-GOLUB-VANLOAN-2013, Section 8.5].

        """
        ...


class SymmetryGuardedBackend(DenseBackend, Protocol):
    """A :class:`DenseBackend` whose factorizations accept ``symmetry_tolerance``.

    This is a separate protocol so that a backend written against
    :class:`DenseBackend` before the keyword existed still conforms to
    :class:`DenseBackend` under static checking. ``isinstance`` accepts it (the
    runtime check is inherited from :class:`DenseBackend`) but tests method
    names only, so it returns ``True`` for any :class:`DenseBackend` and cannot
    tell whether the keyword is accepted; only a type checker can.
    :class:`PythonBackend` and :class:`NumPyBackend` conform to it.

    References:
        [EQ-LINALG-FACT-002].

    """

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-FACT-002")
    def cholesky(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> Matrix:
        """Return the lower factor, refusing an asymmetric matrix on request.

        References:
            [EQ-LINALG-001], [EQ-LINALG-FACT-002].

        """
        ...

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-FACT-002")
    def factorize(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> CholeskyFactorization:
        """Return a retained factorization, refusing asymmetry on request.

        References:
            [EQ-LINALG-001], [EQ-LINALG-FACT-002].

        """
        ...

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-FACT-002")
    def solve_spd(
        self,
        matrix: Matrix,
        right_hand_side: Vector,
        *,
        symmetry_tolerance: float | None = None,
    ) -> Vector:
        """Solve ``A x = b``, refusing an asymmetric matrix on request.

        References:
            [EQ-LINALG-001], [EQ-LINALG-FACT-002].

        """
        ...


class _PythonCholesky:
    """Reference factorization holding a tuple factor.

    References:
        [EQ-LINALG-001], [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """

    __slots__ = ("_jitter", "_lower")

    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def __init__(self, lower: Matrix, jitter: float) -> None:
        """Store the factor and the shift that produced it.

        Args:
            lower: Lower Cholesky factor.
            jitter: Diagonal shift ``delta``.

        References:
            [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        self._lower = lower
        self._jitter = jitter

    @property
    @_equation("EQ-LINALG-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def lower(self) -> Matrix:
        """Lower factor ``L``.

        References:
            [EQ-LINALG-001], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return self._lower

    @property
    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def jitter(self) -> float:
        """Diagonal shift ``delta``.

        References:
            [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return self._jitter

    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_lower(self, right_hand_side: Vector) -> Vector:
        """Return ``L^-1 b`` through :func:`uncertis.numerics.linalg.solve_lower`.

        References:
            [EQ-LINALG-002], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        return dense.solve_lower(self._lower, right_hand_side)

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve(self, right_hand_side: Vector) -> Vector:
        """Return ``(L L')^-1 b``.

        Delegates to :func:`uncertis.numerics.linalg.cholesky_solve`.

        References:
            [EQ-LINALG-002], [EQ-LINALG-003], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        return dense.cholesky_solve(self._lower, right_hand_side)

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_many(self, rhs_columns: Sequence[Vector]) -> tuple[Vector, ...]:
        """Return ``(L L')^-1 b_j`` for each column, transposing ``L`` once.

        Every column goes through the same forward and back substitution as
        :meth:`solve`, so column ``j`` equals ``solve(b_j)`` bit for bit; the
        saving over ``k`` calls of :meth:`solve` is the ``k - 1`` repeated
        transposes of ``L``.

        Args:
            rhs_columns: ``k >= 1`` columns, each of length ``n``.

        Returns:
            ``k`` solution vectors, in the order of the columns.

        Raises:
            ValueError: If there is no column or a length is wrong.

        Equation:
            [EQ-LINALG-002], [EQ-LINALG-003].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        columns = _check_columns(rhs_columns, len(self._lower))
        upper = dense.transpose(self._lower)
        return tuple(
            dense.solve_upper(upper, dense.solve_lower(self._lower, column))
            for column in columns
        )

    @_equation("EQ-DIST-MVN-008")
    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def whitened_squared_norms(
        self, centered_columns: Sequence[Vector]
    ) -> tuple[float, ...]:
        """Return ``|L^-1 c_j|^2`` for every column, each by forward substitution.

        Column ``j`` goes through :func:`uncertis.numerics.linalg.solve_lower` and its
        squared components are added with :func:`math.fsum`, exactly as
        ``MultivariateNormal.mahalanobis_squared`` does, so the value is bit
        for bit that of one call per point.

        Args:
            centered_columns: ``k >= 1`` columns ``c_j`` of length ``n``.

        Returns:
            ``k`` non-negative squared norms, in the order of the columns.

        Raises:
            ValueError: If there is no column or a length is wrong.

        Equation:
            [EQ-LINALG-002], [EQ-DIST-MVN-008].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        columns = _check_columns(centered_columns, len(self._lower))
        return tuple(
            math.fsum(
                component * component
                for component in dense.solve_lower(self._lower, column)
            )
            for column in columns
        )

    @_equation("EQ-LINALG-FACT-001")
    def scaled_residual(
        self,
        matrix: Matrix,
        solution: Vector,
        right_hand_side: Vector,
        *,
        norm: str = "inf",
    ) -> ScaledResidual:
        """Return the backward error of ``solution`` for ``A + delta I``.

        Args:
            matrix: The matrix that was factorized (without the shift).
            solution: Computed solution.
            right_hand_side: Right-hand side.
            norm: ``"inf"``, ``"1"`` or ``"fro"``.

        Returns:
            The :class:`~uncertis.numerics.linalg.ScaledResidual` of
            :func:`uncertis.numerics.linalg.scaled_residual` with this factorization's
            recorded shift.

        Equation:
            [EQ-LINALG-FACT-001].

        References:
            [EQ-LINALG-FACT-001].

        """
        return dense.scaled_residual(
            matrix, solution, right_hand_side, jitter=self._jitter, norm=norm
        )

    @_equation("EQ-DIST-MVN-005")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def multiply_lower(self, vector: Vector) -> Vector:
        """Return ``L z`` over the lower triangle with ``math.fsum`` sums.

        References:
            [EQ-DIST-MVN-005], [REF-GOLUB-VANLOAN-2013, Section 1.1].

        """
        return _lower_times(self._lower, vector)

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def log_det(self) -> float:
        """Return ``2 sum_i log L_ii`` with a ``math.fsum`` sum.

        References:
            [EQ-LINALG-006], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return 2.0 * math.fsum(
            math.log(self._lower[i][i]) for i in range(len(self._lower))
        )

    @_equation("EQ-LINALG-011")
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Sections 3.1 and 4.2",
        relation="background",
    )
    def inverse(self) -> Matrix:
        """Return ``(L L')^-1`` by unit-vector Cholesky solves.

        References:
            [EQ-LINALG-011], [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

        """
        return dense._inverse_from_cholesky(self._lower)


class PythonBackend:
    """Dependency-free reference backend (the default).

    Every method calls the routine of the same name in
    :mod:`uncertis.numerics.linalg.dense`, so results are bit-identical to calling
    that routine directly; a zero ``jitter`` passes the matrix through
    unchanged.

    References:
        [EQ-LINALG-001], [REF-GOLUB-VANLOAN-2013, Chapters 1-4 and 8].

    """

    __slots__ = ()

    @property
    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def name(self) -> str:
        """Registry name ``"python"``.

        References:
            [REF-PYTHON-MATH]. No equation is evaluated.

        """
        return PYTHON_BACKEND

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return ``PythonBackend()``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return "PythonBackend()"

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def cholesky(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> Matrix:
        """Return the lower factor of ``A + delta I`` via :func:`linalg.cholesky`.

        Args:
            matrix: Symmetric positive-definite matrix (lower triangle read).
            jitter: Explicit diagonal shift ``delta >= 0``.
            symmetry_tolerance: ``None`` (default) reads the lower triangle
                without a check; a finite ``tol >= 0`` refuses a matrix with
                some ``|a_ij - a_ji| > tol * max|a|``, before the shift is
                added and before factorizing.

        Returns:
            Lower factor as a tuple matrix.

        Raises:
            ValueError: If ``A + delta I`` is not positive definite, the
                shift is negative, or the matrix is asymmetric beyond a
                requested tolerance.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-010], [EQ-LINALG-FACT-002].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        shift = _check_jitter(jitter)
        if symmetry_tolerance is not None:
            dense.check_symmetric(matrix, symmetry_tolerance)
        return dense.cholesky(_shifted(matrix, shift) if shift else matrix)

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def factorize(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> CholeskyFactorization:
        """Return a retained reference factorization of ``A + delta I``.

        Args:
            matrix: Symmetric positive-definite matrix.
            jitter: Explicit diagonal shift ``delta >= 0``.
            symmetry_tolerance: As in :meth:`cholesky`.

        Returns:
            Factorization with tuple results; it also provides
            ``solve_many`` and ``scaled_residual``
            (:class:`ReusableCholeskyFactorization`).

        Raises:
            ValueError: If ``A + delta I`` is not positive definite or the
                matrix is asymmetric beyond a requested tolerance.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-010], [EQ-LINALG-FACT-002].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        shift = _check_jitter(jitter)
        lower = self.cholesky(
            matrix, jitter=shift, symmetry_tolerance=symmetry_tolerance
        )
        return _PythonCholesky(lower, shift)

    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_lower(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L x = b`` via :func:`uncertis.numerics.linalg.solve_lower`.

        Equation:
            [EQ-LINALG-002].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        return dense.solve_lower(lower, right_hand_side)

    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def solve_upper(self, upper: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``U x = b`` via :func:`uncertis.numerics.linalg.solve_upper`.

        Equation:
            [EQ-LINALG-003].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        return dense.solve_upper(upper, right_hand_side)

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    def cholesky_solve(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L L' x = b`` via :func:`uncertis.numerics.linalg.cholesky_solve`.

        Equation:
            [EQ-LINALG-002], [EQ-LINALG-003].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        return dense.cholesky_solve(lower, right_hand_side)

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_equation("EQ-LINALG-FACT-002")
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Sections 3.1 and 4.2",
        relation="background",
    )
    def solve_spd(
        self,
        matrix: Matrix,
        right_hand_side: Vector,
        *,
        symmetry_tolerance: float | None = None,
    ) -> Vector:
        """Solve ``A x = b`` via :func:`uncertis.numerics.linalg.solve_spd`.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-002], [EQ-LINALG-003],
            [EQ-LINALG-FACT-002].

        References:
            [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

        """
        return dense.solve_spd(
            matrix, right_hand_side, symmetry_tolerance=symmetry_tolerance
        )

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def log_det_spd(self, matrix: Matrix) -> float:
        """Return ``log det A`` via :func:`uncertis.numerics.linalg.log_det_spd`.

        Equation:
            [EQ-LINALG-006].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return dense.log_det_spd(matrix)

    @_equation("EQ-LINALG-011")
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Sections 3.1 and 4.2",
        relation="background",
    )
    def inverse_spd(self, matrix: Matrix) -> Matrix:
        """Return ``A^-1`` via :func:`uncertis.numerics.linalg.inverse_spd`.

        Equation:
            [EQ-LINALG-011].

        References:
            [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

        """
        return dense.inverse_spd(matrix)

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def matmul(self, left: Matrix, right: Matrix) -> Matrix:
        """Return ``A B`` via :func:`uncertis.numerics.linalg.matmul`.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

        """
        return dense.matmul(left, right)

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def matvec(self, matrix: Matrix, vector: Vector) -> Vector:
        """Return ``A x`` via :func:`uncertis.numerics.linalg.matvec`.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

        """
        return dense.matvec(matrix, vector)

    @_equation("EQ-LINALG-005")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
    def symmetric_eigen(self, matrix: Matrix) -> tuple[Vector, Matrix]:
        """Diagonalize via :func:`uncertis.numerics.linalg.symmetric_eigen` (Jacobi).

        Equation:
            [EQ-LINALG-005].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 8.5].

        """
        return dense.symmetric_eigen(matrix)


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
def _import_numpy() -> Any:
    """Import NumPy on demand and return the module.

    Returns:
        The ``numpy`` module, typed ``Any`` so that type checking does not
        depend on whether NumPy is installed.

    Raises:
        ImportError: If NumPy cannot be imported, with installation advice.

    References:
        [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    try:
        return importlib.import_module("numpy")
    except ImportError as error:
        raise ImportError(_NUMPY_HINT) from error


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
def _matrix_from(array: Any) -> Matrix:
    """Convert a two-dimensional float array to a tuple matrix.

    References:
        [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    rows: list[list[float]] = array.tolist()
    return tuple(tuple(row) for row in rows)


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
def _vector_from(array: Any) -> Vector:
    """Convert a one-dimensional float array to a tuple vector.

    References:
        [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    values: list[float] = array.tolist()
    return tuple(values)


class _NumPyKernels:
    """Array-level kernels shared by the NumPy backend and its factorization.

    References:
        [REF-HARRIS-ETAL-2020], [REF-LAPACK-1999, Chapter 2].

    """

    __slots__ = ()

    @property
    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def np(self) -> Any:
        """The NumPy module, looked up in ``sys.modules`` on each access.

        Holding no module reference keeps factorizations picklable and
        copyable.

        References:
            [REF-HARRIS-ETAL-2020]. No equation is evaluated.

        """
        return _import_numpy()

    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def square(self, matrix: Matrix | Sequence[Sequence[float]]) -> Any:
        """Return a square ``float64`` array or raise ``ValueError``.

        References:
            [REF-HARRIS-ETAL-2020]. No equation is evaluated.

        """
        array = self.np.asarray(matrix, dtype=self.np.float64)
        if array.ndim != 2 or array.shape[0] != array.shape[1] or array.size == 0:
            raise ValueError("matrix must be non-empty and square")
        return array

    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def vector(self, values: Vector, size: int) -> Any:
        """Return a ``float64`` right-hand side of length ``size``.

        References:
            [REF-HARRIS-ETAL-2020]. No equation is evaluated.

        """
        array = self.np.asarray(values, dtype=self.np.float64)
        if array.ndim != 1 or array.shape[0] != size:
            raise ValueError("right-hand side length must match the matrix")
        return array

    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def check_symmetric(self, array: Any, tolerance: float) -> None:
        """Refuse a square array with ``|a_ij - a_ji| > tol * max|a|`` anywhere.

        An array with a non-finite entry is refused first, with the message
        of :func:`uncertis.numerics.linalg.check_symmetric`, so the outcome does not
        depend on the backend. The array is only read.

        Raises:
            TypeError: If ``tolerance`` is not a real number.
            ValueError: If ``tolerance`` is negative or non-finite, the array
                has a non-finite entry, or it is asymmetric beyond the
                allowance.

        Equation:
            [EQ-LINALG-FACT-002].

        References:
            [EQ-LINALG-FACT-002], [REF-HARRIS-ETAL-2020].

        """
        np = self.np
        bound = require_finite_real(tolerance, name="symmetry_tolerance")
        if bound < 0.0:
            raise ValueError("symmetry_tolerance must be non-negative")
        if not bool(np.isfinite(array).all()):
            raise ValueError(dense.SYMMETRY_NONFINITE_MESSAGE)
        limit = bound * float(np.abs(array).max())
        with np.errstate(over="ignore"):
            difference = np.abs(array - array.T)
        if not bool((difference <= limit).all()):
            raise ValueError(dense.SYMMETRY_ASYMMETRIC_MESSAGE)

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-HIGHAM-2002", where="Chapter 10", relation="background")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def cholesky(
        self,
        matrix: Matrix,
        shift: float,
        symmetry_tolerance: float | None = None,
    ) -> Any:
        """Return the LAPACK lower factor of ``A + delta I`` as an array.

        Raises:
            ValueError: If the shifted matrix is not positive definite, the
                factor is not finite, or a requested symmetry check fails.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-010], [EQ-LINALG-FACT-002].

        References:
            [REF-LAPACK-1999, Chapter 2], [REF-HIGHAM-2002, Chapter 10].

        """
        np = self.np
        array = self.square(matrix)
        if symmetry_tolerance is not None:
            self.check_symmetric(array, symmetry_tolerance)
        if shift:
            array = array + shift * np.eye(array.shape[0])
        try:
            lower = np.linalg.cholesky(array)
        except np.linalg.LinAlgError as error:
            raise ValueError("matrix must be positive definite") from error
        if not np.isfinite(lower).all():
            raise ValueError("matrix must be positive definite")
        return np.tril(lower)

    @_equation("EQ-LINALG-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def forward(self, lower: Any, right_hand_side: Any) -> Any:
        """Solve ``L X = B`` row by row (one vector product per row).

        ``B`` may be a vector or a matrix of right-hand sides; the result has
        its shape.

        Raises:
            ValueError: If a diagonal entry is zero.

        Equation:
            [EQ-LINALG-002].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1], [REF-HIGHAM-2002, Chapter 8].

        """
        np = self.np
        diagonal = np.diagonal(lower)
        if (diagonal == 0.0).any():
            raise ValueError("triangular matrix is singular")
        solution = np.zeros(right_hand_side.shape, dtype=np.float64)
        for row in range(lower.shape[0]):
            solution[row] = (
                right_hand_side[row] - lower[row, :row] @ solution[:row]
            ) / diagonal[row]
        return solution

    @_equation("EQ-LINALG-003")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def backward(self, upper: Any, right_hand_side: Any) -> Any:
        """Solve ``U X = B`` row by row from the last row upward.

        Raises:
            ValueError: If a diagonal entry is zero.

        Equation:
            [EQ-LINALG-003].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.1], [REF-HIGHAM-2002, Chapter 8].

        """
        np = self.np
        diagonal = np.diagonal(upper)
        if (diagonal == 0.0).any():
            raise ValueError("triangular matrix is singular")
        size = upper.shape[0]
        solution = np.zeros(right_hand_side.shape, dtype=np.float64)
        for row in range(size - 1, -1, -1):
            solution[row] = (
                right_hand_side[row] - upper[row, row + 1 :] @ solution[row + 1 :]
            ) / diagonal[row]
        return solution

    @_equation("EQ-LINALG-011")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
    @_source("REF-HIGHAM-2002", where="Chapter 14", relation="background")
    def inverse(self, lower: Any) -> Any:
        """Return ``L^-T L^-1``, symmetrized, from a lower factor array.

        Equation:
            [EQ-LINALG-011].

        References:
            [REF-HIGHAM-2002, Chapter 14], [REF-GOLUB-VANLOAN-2013, Section 3.1].

        """
        np = self.np
        inverse_lower = self.forward(lower, np.eye(lower.shape[0]))
        product = inverse_lower.T @ inverse_lower
        return 0.5 * (product + product.T)

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    @_source(
        "REF-PYTHON-MATH",
        where="Python 3.12 math: math.fsum",
        review="locator_checked",
        relation="background",
        note="Documented behavior of directly called math primitives.",
    )
    def log_det(self, lower: Any) -> float:
        """Return ``2 sum_i log L_ii`` with a ``math.fsum`` sum.

        Equation:
            [EQ-LINALG-006].

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.2], [REF-PYTHON-MATH].

        """
        diagonal: list[float] = self.np.log(self.np.diagonal(lower)).tolist()
        return 2.0 * math.fsum(diagonal)


class _NumPyCholesky:
    """NumPy factorization keeping the factor as an array.

    References:
        [EQ-LINALG-001], [REF-LAPACK-1999, Chapter 2].

    """

    __slots__ = ("_array", "_jitter", "_kernels", "_lower")

    @_equation("EQ-LINALG-010")
    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def __init__(self, kernels: _NumPyKernels, array: Any, jitter: float) -> None:
        """Store the array factor and its tuple view.

        References:
            [EQ-LINALG-010], [REF-HARRIS-ETAL-2020].

        """
        self._kernels = kernels
        self._array = array
        self._jitter = jitter
        self._lower = _matrix_from(array)

    @property
    @_equation("EQ-LINALG-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def lower(self) -> Matrix:
        """Lower factor ``L`` as a tuple matrix.

        References:
            [EQ-LINALG-001], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return self._lower

    @property
    @_equation("EQ-LINALG-010")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def jitter(self) -> float:
        """Diagonal shift ``delta``.

        References:
            [EQ-LINALG-010], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return self._jitter

    @_equation("EQ-LINALG-002")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def solve_lower(self, right_hand_side: Vector) -> Vector:
        """Return ``L^-1 b`` by row-wise forward substitution.

        References:
            [EQ-LINALG-002], [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        target = kernels.vector(right_hand_side, self._array.shape[0])
        return _vector_from(kernels.forward(self._array, target))

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def solve(self, right_hand_side: Vector) -> Vector:
        """Return ``(L L')^-1 b`` by forward and back substitution.

        References:
            [EQ-LINALG-002], [EQ-LINALG-003], [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        target = kernels.vector(right_hand_side, self._array.shape[0])
        forward = kernels.forward(self._array, target)
        return _vector_from(kernels.backward(self._array.T, forward))

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def solve_many(self, rhs_columns: Sequence[Vector]) -> tuple[Vector, ...]:
        """Return ``(L L')^-1 b_j`` for all columns in one pair of sweeps.

        The ``k`` columns are stacked into an ``n x k`` array, so the ``n``
        interpreter steps of the forward sweep and of the back sweep are paid
        once, each step being a matrix product that handles all columns.

        Args:
            rhs_columns: ``k >= 1`` columns, each of length ``n``.

        Returns:
            ``k`` solution vectors, in the order of the columns.

        Raises:
            ValueError: If there is no column or a length is wrong.

        Equation:
            [EQ-LINALG-002], [EQ-LINALG-003].

        References:
            [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        np = kernels.np
        columns = _check_columns(rhs_columns, self._array.shape[0])
        block = np.ascontiguousarray(np.asarray(columns, dtype=np.float64).T)
        forward = kernels.forward(self._array, block)
        solution = kernels.backward(self._array.T, forward)
        return _matrix_from(solution.T)

    @_equation("EQ-DIST-MVN-008")
    @_equation("EQ-LINALG-002")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def whitened_squared_norms(
        self, centered_columns: Sequence[Vector]
    ) -> tuple[float, ...]:
        """Return ``|L^-1 c_j|^2`` for all columns, one block forward sweep.

        The ``k`` columns are stacked into an ``n x k`` array and the
        row-wise forward sweep runs once on the block. Each squared component
        is rounded once and the squares of a column are added with
        :func:`math.fsum`, so the sum is exactly rounded for the rounded
        squares. The whitened columns are never converted to tuples.

        Args:
            centered_columns: ``k >= 1`` columns ``c_j`` of length ``n``.

        Returns:
            ``k`` non-negative squared norms, in the order of the columns.

        Raises:
            ValueError: If there is no column or a length is wrong.

        Equation:
            [EQ-LINALG-002], [EQ-DIST-MVN-008].

        References:
            [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        np = kernels.np
        columns = _check_columns(centered_columns, self._array.shape[0])
        block = np.ascontiguousarray(np.asarray(columns, dtype=np.float64).T)
        whitened = kernels.forward(self._array, block)
        with np.errstate(over="ignore"):
            squares = (whitened * whitened).T.tolist()
        return tuple(math.fsum(column) for column in squares)

    @_equation("EQ-LINALG-FACT-001")
    def scaled_residual(
        self,
        matrix: Matrix,
        solution: Vector,
        right_hand_side: Vector,
        *,
        norm: str = "inf",
    ) -> ScaledResidual:
        """Return the backward error of ``solution`` for ``A + delta I``.

        The residual is evaluated by the reference routine
        :func:`uncertis.numerics.linalg.scaled_residual`, not by NumPy, so that both
        backends report the same quantity.

        Equation:
            [EQ-LINALG-FACT-001].

        References:
            [EQ-LINALG-FACT-001].

        """
        return dense.scaled_residual(
            matrix, solution, right_hand_side, jitter=self._jitter, norm=norm
        )

    @_equation("EQ-DIST-MVN-005")
    @_source("REF-HIGHAM-2002", where="Chapter 3", relation="background")
    def multiply_lower(self, vector: Vector) -> Vector:
        """Return ``L z`` by one BLAS matrix-vector product.

        References:
            [EQ-DIST-MVN-005], [REF-HIGHAM-2002, Chapter 3].

        """
        kernels = self._kernels
        return _vector_from(self._array @ kernels.vector(vector, self._array.shape[0]))

    @_equation("EQ-LINALG-006")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def log_det(self) -> float:
        """Return ``2 sum_i log L_ii``.

        References:
            [EQ-LINALG-006], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        return self._kernels.log_det(self._array)

    @_equation("EQ-LINALG-011")
    @_source("REF-HIGHAM-2002", where="Chapter 14", relation="background")
    def inverse(self) -> Matrix:
        """Return ``L^-T L^-1`` from one triangular inversion.

        References:
            [EQ-LINALG-011], [REF-HIGHAM-2002, Chapter 14].

        """
        return _matrix_from(self._kernels.inverse(self._array))


class NumPyBackend:
    """Optional backend on NumPy's LAPACK and BLAS kernels.

    Cholesky factorization calls ``numpy.linalg.cholesky`` (LAPACK
    ``potrf`` reading the lower triangle) and symmetric eigendecomposition
    ``numpy.linalg.eigh``; matrix products use BLAS. NumPy has no
    triangular solver, so forward and back substitution run one row at a
    time with a vector product per row: the same backward-stable algorithm
    as the reference backend [REF-HIGHAM-2002, Chapter 8], with ``n``
    interpreter steps instead of ``n^2``. Inputs and outputs are tuples;
    eigenvectors may differ from the reference backend in sign.

    Raises:
        ImportError: On construction, if NumPy is not installed.

    References:
        [REF-HARRIS-ETAL-2020], [REF-LAPACK-1999, Chapter 2],
        [REF-HIGHAM-2002, Chapters 3, 8, and 10].

    """

    __slots__ = ("_kernels",)

    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def __init__(self) -> None:
        """Import NumPy now; fail with installation advice if it is absent.

        Raises:
            ImportError: If NumPy cannot be imported.

        References:
            [REF-HARRIS-ETAL-2020]. No equation is evaluated.

        """
        _import_numpy()
        self._kernels = _NumPyKernels()

    @property
    @_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
    def name(self) -> str:
        """Registry name ``"numpy"``.

        References:
            [REF-HARRIS-ETAL-2020]. No equation is evaluated.

        """
        return NUMPY_BACKEND

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return ``NumPyBackend()``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return "NumPyBackend()"

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def cholesky(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> Matrix:
        """Return the lower factor of ``A + delta I`` via LAPACK.

        Args:
            matrix: Symmetric positive-definite matrix (lower triangle read).
            jitter: Explicit diagonal shift ``delta >= 0``.
            symmetry_tolerance: ``None`` (default) reads the lower triangle
                without a check; a finite ``tol >= 0`` refuses a matrix with
                some ``|a_ij - a_ji| > tol * max|a|`` before factorizing.

        Returns:
            Lower factor as a tuple matrix.

        Raises:
            ValueError: If ``A + delta I`` is not positive definite, the
                matrix is not square, the shift is negative, or the matrix
                is asymmetric beyond a requested tolerance.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-010], [EQ-LINALG-FACT-002].

        References:
            [REF-LAPACK-1999, Chapter 2].

        """
        shift = _check_jitter(jitter)
        return _matrix_from(self._kernels.cholesky(matrix, shift, symmetry_tolerance))

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-010")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def factorize(
        self,
        matrix: Matrix,
        *,
        jitter: float = 0.0,
        symmetry_tolerance: float | None = None,
    ) -> CholeskyFactorization:
        """Return a retained LAPACK factorization of ``A + delta I``.

        Args:
            matrix: Symmetric positive-definite matrix.
            jitter: Explicit diagonal shift ``delta >= 0``.
            symmetry_tolerance: As in :meth:`cholesky`.

        Returns:
            Factorization that keeps the array factor; it also provides
            ``solve_many`` and ``scaled_residual``
            (:class:`ReusableCholeskyFactorization`).

        Raises:
            ValueError: If ``A + delta I`` is not positive definite or the
                matrix is asymmetric beyond a requested tolerance.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-010], [EQ-LINALG-FACT-002].

        References:
            [REF-LAPACK-1999, Chapter 2].

        """
        shift = _check_jitter(jitter)
        kernels = self._kernels
        return _NumPyCholesky(
            kernels, kernels.cholesky(matrix, shift, symmetry_tolerance), shift
        )

    @_equation("EQ-LINALG-002")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def solve_lower(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L x = b`` by row-wise forward substitution.

        Equation:
            [EQ-LINALG-002].

        References:
            [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        array = kernels.square(lower)
        target = kernels.vector(right_hand_side, array.shape[0])
        return _vector_from(kernels.forward(kernels.np.tril(array), target))

    @_equation("EQ-LINALG-003")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def solve_upper(self, upper: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``U x = b`` by row-wise back substitution.

        Equation:
            [EQ-LINALG-003].

        References:
            [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        array = kernels.square(upper)
        target = kernels.vector(right_hand_side, array.shape[0])
        return _vector_from(kernels.backward(kernels.np.triu(array), target))

    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_source("REF-HIGHAM-2002", where="Chapter 8", relation="background")
    def cholesky_solve(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve ``L L' x = b`` by forward and back substitution.

        Equation:
            [EQ-LINALG-002], [EQ-LINALG-003].

        References:
            [REF-HIGHAM-2002, Chapter 8].

        """
        kernels = self._kernels
        array = kernels.np.tril(kernels.square(lower))
        target = kernels.vector(right_hand_side, array.shape[0])
        return _vector_from(kernels.backward(array.T, kernels.forward(array, target)))

    @_equation("EQ-LINALG-001")
    @_equation("EQ-LINALG-002")
    @_equation("EQ-LINALG-003")
    @_equation("EQ-LINALG-FACT-002")
    @_source("REF-HIGHAM-2002", where="Chapter 10", relation="background")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def solve_spd(
        self,
        matrix: Matrix,
        right_hand_side: Vector,
        *,
        symmetry_tolerance: float | None = None,
    ) -> Vector:
        """Solve ``A x = b`` through a LAPACK Cholesky factor.

        Raises:
            ValueError: If the matrix is not positive definite, or is
                asymmetric beyond a requested ``symmetry_tolerance``.

        Equation:
            [EQ-LINALG-001], [EQ-LINALG-002], [EQ-LINALG-003],
            [EQ-LINALG-FACT-002].

        References:
            [REF-LAPACK-1999, Chapter 2], [REF-HIGHAM-2002, Chapter 10].

        """
        return self.factorize(matrix, symmetry_tolerance=symmetry_tolerance).solve(
            right_hand_side
        )

    @_equation("EQ-LINALG-006")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def log_det_spd(self, matrix: Matrix) -> float:
        """Return ``log det A`` from a LAPACK Cholesky factor.

        Raises:
            ValueError: If the matrix is not positive definite.

        Equation:
            [EQ-LINALG-006].

        References:
            [REF-LAPACK-1999, Chapter 2].

        """
        kernels = self._kernels
        return kernels.log_det(kernels.cholesky(matrix, 0.0))

    @_equation("EQ-LINALG-011")
    @_source("REF-HIGHAM-2002", where="Chapter 14", relation="background")
    def inverse_spd(self, matrix: Matrix) -> Matrix:
        """Return ``A^-1 = L^-T L^-1`` from a LAPACK Cholesky factor.

        Raises:
            ValueError: If the matrix is not positive definite.

        Equation:
            [EQ-LINALG-011].

        References:
            [REF-HIGHAM-2002, Chapter 14].

        """
        kernels = self._kernels
        return _matrix_from(kernels.inverse(kernels.cholesky(matrix, 0.0)))

    @_source("REF-HIGHAM-2002", where="Chapter 3", relation="background")
    def matmul(self, left: Matrix, right: Matrix) -> Matrix:
        """Return ``A B`` by one BLAS matrix product.

        Raises:
            ValueError: If the inner dimensions disagree.

        References:
            [REF-HIGHAM-2002, Chapter 3]. No named equation is needed.

        """
        np = self._kernels.np
        first = np.asarray(left, dtype=np.float64)
        second = np.asarray(right, dtype=np.float64)
        if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[0]:
            raise ValueError("inner matrix dimensions must agree")
        return _matrix_from(first @ second)

    @_source("REF-HIGHAM-2002", where="Chapter 3", relation="background")
    def matvec(self, matrix: Matrix, vector: Vector) -> Vector:
        """Return ``A x`` by one BLAS matrix-vector product.

        Raises:
            ValueError: If the dimensions disagree.

        References:
            [REF-HIGHAM-2002, Chapter 3]. No named equation is needed.

        """
        np = self._kernels.np
        array = np.asarray(matrix, dtype=np.float64)
        values = np.asarray(vector, dtype=np.float64)
        if array.ndim != 2 or values.ndim != 1 or array.shape[1] != values.shape[0]:
            raise ValueError("vectors must have equal length")
        return _vector_from(array @ values)

    @_equation("EQ-LINALG-005")
    @_source("REF-GOLUB-VANLOAN-2013", where="Chapter 8", relation="background")
    @_source("REF-LAPACK-1999", where="Chapter 2", relation="background")
    def symmetric_eigen(self, matrix: Matrix) -> tuple[Vector, Matrix]:
        """Diagonalize a symmetric matrix by LAPACK through ``numpy.linalg.eigh``.

        Returns:
            Ascending eigenvalues and a matrix whose columns are the
            orthonormal eigenvectors (signs may differ from Jacobi).

        Equation:
            [EQ-LINALG-005].

        References:
            [REF-LAPACK-1999, Chapter 2], [REF-GOLUB-VANLOAN-2013, Chapter 8].

        """
        kernels = self._kernels
        values, vectors = kernels.np.linalg.eigh(kernels.square(matrix))
        return _vector_from(values), _matrix_from(vectors)


_FACTORIES: dict[str, type[PythonBackend] | type[NumPyBackend]] = {
    PYTHON_BACKEND: PythonBackend,
    NUMPY_BACKEND: NumPyBackend,
}

_active: list[DenseBackend] = [PythonBackend()]


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
@_scientific_method(
    "uncertis.available_backends", operation="numerics.linalg.backend_selection"
)
def available_backends() -> tuple[str, ...]:
    """Return the registered backend names (not a check that NumPy imports).

    Returns:
        ``("python", "numpy")``.

    References:
        [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    return tuple(_FACTORIES)


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@_scientific_method(
    "uncertis.get_backend", operation="numerics.linalg.backend_selection"
)
def get_backend() -> DenseBackend:
    """Return the active dense backend (initially :class:`PythonBackend`).

    Returns:
        The backend that dense consumers use now.

    References:
        [REF-UNCERTIS-API]. No equation is evaluated.

    """
    return _active[0]


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _resolve(backend: str | DenseBackend) -> DenseBackend:
    """Return a backend instance for a registry name or a backend object.

    Raises:
        ImportError: If ``"numpy"`` is requested and NumPy is absent.
        TypeError: If ``backend`` is neither a name nor a backend.
        ValueError: If the name is not registered.

    References:
        [REF-UNCERTIS-API]. No equation is evaluated.

    """
    if isinstance(backend, str):
        factory = _FACTORIES.get(backend.strip().lower())
        if factory is None:
            raise ValueError(
                f"unknown dense backend {backend!r}; choose one of "
                f"{available_backends()}"
            )
        return factory()
    if isinstance(backend, DenseBackend):
        return backend
    raise TypeError("backend must be a backend name or a DenseBackend")


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@_scientific_method(
    "uncertis.set_backend", operation="numerics.linalg.backend_selection"
)
def set_backend(backend: str | DenseBackend) -> DenseBackend:
    """Select the dense backend for the whole process.

    Args:
        backend: ``"python"``, ``"numpy"``, or an object implementing
            :class:`DenseBackend`.

    Returns:
        The previously active backend, so that a caller can restore it.

    Raises:
        ImportError: If ``"numpy"`` is requested and NumPy is not installed;
            the active backend is then unchanged.
        TypeError: If ``backend`` is neither a name nor a backend.
        ValueError: If the name is not registered.

    References:
        [REF-UNCERTIS-API], [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    resolved = _resolve(backend)
    previous = _active[0]
    _active[0] = resolved
    return previous


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@contextmanager
def use_backend(backend: str | DenseBackend) -> Iterator[DenseBackend]:
    """Activate a dense backend for the duration of a ``with`` block.

    The previous backend is restored on exit, also when the block raises.

    Args:
        backend: ``"python"``, ``"numpy"``, or a :class:`DenseBackend`.

    Yields:
        The backend active inside the block.

    Raises:
        ImportError: If ``"numpy"`` is requested and NumPy is not installed
            (raised on entry; the active backend is unchanged).
        TypeError: If ``backend`` is neither a name nor a backend.
        ValueError: If the name is not registered.

    References:
        [REF-UNCERTIS-API]. No equation is evaluated.

    """
    previous = set_backend(backend)
    try:
        yield _active[0]
    finally:
        _active[0] = previous
