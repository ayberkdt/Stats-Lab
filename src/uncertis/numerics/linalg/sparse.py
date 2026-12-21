"""Immutable compressed sparse matrices (CSR and CSC) that are linear operators.

:class:`CSRMatrix` and :class:`CSCMatrix` store the nonzero entries of an
``m x n`` real matrix in three tuples (``indptr``, ``indices``, ``data``), so
storage and one product cost ``O(nnz + m + n)`` and no ``m x n`` array is
ever built. Both satisfy the :class:`~uncertis.numerics.linalg.LinearOperator` protocol
(``shape``, ``matvec`` and the Euclidean transpose ``rmatvec``), so the
existing solvers (``conjugate_gradient``, ``minres``, ``lsqr``, ``lsmr``,
``lanczos_eigenpairs``) and the operator algebra accept them unchanged. A
sparse matrix has *stored* entries and implicit structural zeros; a
matrix-free operator (a stencil, a convolution) may not expose entries. The
two are different representations, and nothing here converts one into the
other behind the caller's back: :meth:`CSRMatrix.to_dense` needs an explicit
``max_entries`` limit.

Main entry points:
    ``from_triplets`` and :class:`COOBuilder`: build a canonical matrix from
        ``(row, column, value)`` triplets (stable counting sort, duplicates
        summed in input order, explicit-zero policy).
    ``CSRMatrix`` and ``CSCMatrix``: ``matvec``, ``rmatvec``, ``transpose``
        in ``O(nnz + m + n)``, ``diagonal``, ``row_norms``, ``scale``,
        ``scale_rows``, ``scale_columns``, ``shift_diagonal``,
        ``submatrix``, ``symmetry_report`` and the size-limited ``to_dense``.
    ``sparse_kron``, ``sparse_add``, ``sparse_identity``,
    ``sparse_from_diagonal``: assembly from parts (a Kronecker product and
        a sum, not a general sparse matrix-matrix product).
    ``sparse_poisson_1d``, ``sparse_poisson_2d``,
    ``assemble_bar_stiffness``: the assemblies of a Dirichlet Poisson
        stencil in one and two dimensions and of a one-dimensional bar,
        whose free-free rigid modes are reported and never shifted away.

Assumptions:
    Entries are finite ``float`` values; a nonfinite value, a sum of
    duplicates or a product that overflows is refused. Indices are Python
    ``int`` objects, so there is no fixed index width: the only limit is
    memory (about ``nnz`` index objects plus ``nnz`` floats). A stored entry
    may be an explicit zero (policy ``explicit_zeros="keep"``, the default for
    triplets); exact zeros are dropped only on request and a small coefficient
    is never discarded. Results are floating point: a product accumulates
    its terms sequentially in increasing order of the summed index, starting
    from ``0.0`` (no compensated summation, so the value does not depend on
    the Python version).

Common pitfalls:
    - ``from_triplets`` keeps an explicit zero by default, so duplicates that
      cancel (``(0, 0, 1.0)`` and ``(0, 0, -1.0)``) leave a stored ``0.0``
      and count in ``nnz``; use ``explicit_zeros="drop"`` or
      ``eliminate_zeros()`` to remove them.
    - The constructors ``CSRMatrix(...)`` and ``CSCMatrix(...)`` demand the
      canonical form (sorted unique indices inside each row or column) and
      refuse anything else; go through ``from_triplets`` for raw data.
    - ``transpose()`` returns a matrix of the SAME format; ``to_csc()`` /
      ``to_csr()`` keep the matrix and change the format.
    - ``assemble_bar_stiffness`` without a fixed node returns a singular
      matrix and says so (``rigid_modes``); no shift is ever added.

Experimental (added in 0.29): the classes may change before they are declared
stable.

References:
    [EQ-LINALG-SPARSE-001], [EQ-LINALG-SPARSE-002], [EQ-LINALG-SPARSE-003],
    [EQ-LINALG-SPARSE-004], [EQ-LINALG-OP-001].

"""

from __future__ import annotations

import math
import numbers
import operator
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Literal, Self, SupportsIndex, TypeAlias, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.numerics.linalg.operators import _vector

SparseFormat: TypeAlias = Literal["csr", "csc"]
ExplicitZeros: TypeAlias = Literal["keep", "drop"]
Triplet: TypeAlias = tuple[int, int, float]

_ZERO_POLICIES = ("keep", "drop")


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _dimension(value: object, name: str) -> int:
    """Return a nonnegative integer dimension.

    Args:
        value: Candidate integer (``bool`` is refused).
        name: Name used in error messages.

    Returns:
        The integer.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If it is negative.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    result = _index(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative, got {result}")
    return result


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _index(value: object, name: str) -> int:
    """Return ``value`` as a Python ``int`` if it is an integer.

    Args:
        value: Candidate integer; ``bool`` and floats are refused, any object
            with ``__index__`` (for example a NumPy integer) is accepted.
        name: Name used in error messages.

    Returns:
        The integer.

    Raises:
        TypeError: If ``value`` is not an integer.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer")
    return operator.index(value)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _finite(value: object, name: str) -> float:
    """Return ``value`` as a finite float.

    Args:
        value: Candidate real number (``bool`` is refused).
        name: Name used in error messages.

    Returns:
        The value as a ``float``.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite or not representable as a float.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} is not representable as a finite float") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    return result


@_equation("EQ-LINALG-SPARSE-001")
def _policy(explicit_zeros: str) -> str:
    """Validate the explicit-zero policy name.

    Args:
        explicit_zeros: ``"keep"`` or ``"drop"``.

    Returns:
        The name.

    Raises:
        ValueError: If it is neither.

    References:
        [EQ-LINALG-SPARSE-001]. No equation is evaluated.

    """
    if explicit_zeros not in _ZERO_POLICIES:
        raise ValueError(
            f"explicit_zeros must be 'keep' or 'drop', got {explicit_zeros!r}"
        )
    return explicit_zeros


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _shape(shape: object) -> tuple[int, int]:
    """Validate a ``(rows, columns)`` pair.

    Args:
        shape: Candidate pair of nonnegative integers.

    Returns:
        ``(m, n)``.

    Raises:
        TypeError: If ``shape`` is not a pair of integers.
        ValueError: If a dimension is negative.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if not isinstance(shape, Sequence) or len(shape) != 2:
        raise TypeError("shape must be a pair (rows, columns)")
    return _dimension(shape[0], "rows"), _dimension(shape[1], "columns")


@_equation("EQ-LINALG-SPARSE-001")
def _counting_order(keys: Sequence[int], order: Sequence[int], size: int) -> list[int]:
    """Stable counting sort of the positions ``order`` by ``keys[position]``.

    Args:
        keys: Key of every position, each in ``[0, size)``.
        order: Positions to sort (a permutation of ``range(len(keys))`` or a
            previous stable order).
        size: Number of distinct keys.

    Returns:
        The positions sorted by key; equal keys keep their order in ``order``.
        The cost is ``O(len(order) + size)``.

    References:
        [EQ-LINALG-SPARSE-001]. Classical counting sort, not read; stability
        is the property used and is derived here.

    """
    counts = [0] * (size + 1)
    for position in order:
        counts[keys[position] + 1] += 1
    for key in range(size):
        counts[key + 1] += counts[key]
    result = [0] * len(order)
    for position in order:
        key = keys[position]
        result[counts[key]] = position
        counts[key] += 1
    return result


@_equation("EQ-LINALG-SPARSE-001")
def _compress(
    majors: Sequence[int],
    minors: Sequence[int],
    values: Sequence[float],
    major_size: int,
    minor_size: int,
    drop_zeros: bool,
    row_major: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Canonicalize triplets into compressed arrays.

    The positions are ordered by ``(major, minor)`` with two stable counting
    sorts (first by minor, then by major), so equal pairs stay in input
    order; each run of equal pairs is summed sequentially in that order,
    starting from the first value.

    Args:
        majors: Major index (row for CSR, column for CSC) of every triplet.
        minors: Minor index of every triplet.
        values: Finite values.
        major_size: Number of major slices.
        minor_size: Size of the minor axis.
        drop_zeros: Whether a stored total equal to zero is dropped.
        row_major: Whether the major axis is the row axis (error messages).

    Returns:
        ``(indptr, indices, data)``.

    Raises:
        ValueError: If a sum of duplicates is not finite.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    count = len(values)
    order = _counting_order(minors, range(count), minor_size)
    order = _counting_order(majors, order, major_size)
    pointer = [0] * (major_size + 1)
    indices: list[int] = []
    data: list[float] = []
    run_major = run_minor = -1
    total = 0.0
    for position in [*order, -1]:
        if position >= 0:
            major = majors[position]
            minor = minors[position]
            if major == run_major and minor == run_minor:
                total += values[position]
                continue
        if run_major >= 0:
            if not math.isfinite(total):
                row, column = (run_major, run_minor)
                if not row_major:
                    row, column = column, row
                raise ValueError(
                    f"the duplicate entries at ({row}, {column}) sum to a "
                    "nonfinite value"
                )
            if not (drop_zeros and total == 0.0):
                pointer[run_major + 1] += 1
                indices.append(run_minor)
                data.append(total)
        if position >= 0:
            run_major, run_minor, total = major, minor, values[position]
    return tuple(accumulate(pointer)), tuple(indices), tuple(data)


@_equation("EQ-LINALG-SPARSE-002")
def _flip(
    indptr: Sequence[int],
    indices: Sequence[int],
    data: Sequence[float],
    major_size: int,
    minor_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Return the compressed arrays of the other format of the same matrix.

    A counting sort of the minor indices: ``O(nnz + major_size +
    minor_size)``. Entries are visited in increasing major order, so each new
    slice comes out sorted without a comparison sort.

    Args:
        indptr: Pointer array of the canonical input.
        indices: Minor indices of the canonical input.
        data: Values of the canonical input.
        major_size: Number of input major slices.
        minor_size: Size of the input minor axis.

    Returns:
        ``(indptr, indices, data)`` with the roles of the axes exchanged.

    References:
        [EQ-LINALG-SPARSE-002].

    """
    counts = [0] * (minor_size + 1)
    for minor in indices:
        counts[minor + 1] += 1
    for key in range(minor_size):
        counts[key + 1] += counts[key]
    cursor = counts[:-1]
    new_indices = [0] * len(indices)
    new_data = [0.0] * len(indices)
    for major in range(major_size):
        for position in range(indptr[major], indptr[major + 1]):
            minor = indices[position]
            target = cursor[minor]
            new_indices[target] = major
            new_data[target] = data[position]
            cursor[minor] = target + 1
    return tuple(counts), tuple(new_indices), tuple(new_data)


@_equation("EQ-LINALG-SPARSE-001")
def _rebuild(
    cls: type[_CompressedMatrix],
    shape: tuple[int, int],
    indptr: tuple[int, ...],
    indices: tuple[int, ...],
    data: tuple[float, ...],
) -> _CompressedMatrix:
    """Rebuild a matrix from its validated parts (pickling and copying).

    Args:
        cls: ``CSRMatrix`` or ``CSCMatrix``.
        shape: ``(m, n)``.
        indptr: Pointer tuple.
        indices: Index tuple.
        data: Value tuple.

    Returns:
        The matrix, validated again by the constructor.

    References:
        [EQ-LINALG-SPARSE-001]. No equation is evaluated.

    """
    matrix: _CompressedMatrix = cls(shape, indptr, indices, data)
    return matrix


class _CompressedMatrix:
    """Shared implementation of :class:`CSRMatrix` and :class:`CSCMatrix`.

    The code is written for a *major* axis (rows of CSR, columns of CSC) and
    a *minor* axis; the two public classes only fix which is which. The
    object is immutable: the arrays are tuples and attribute assignment is
    refused.

    References:
        [EQ-LINALG-SPARSE-001], [EQ-LINALG-OP-001].

    """

    __slots__ = ("_data", "_indices", "_indptr", "_shape")
    _ROW_MAJOR = True
    _shape: tuple[int, int]
    _indptr: tuple[int, ...]
    _indices: tuple[int, ...]
    _data: tuple[float, ...]

    @_equation("EQ-LINALG-SPARSE-001")
    def __init__(
        self,
        shape: tuple[int, int],
        indptr: Sequence[int],
        indices: Sequence[int],
        data: Sequence[float],
    ) -> None:
        """Validate and store canonical compressed arrays.

        Args:
            shape: ``(m, n)``, nonnegative integers.
            indptr: Length ``major + 1``, starting at 0, nondecreasing, ending
                at ``nnz``.
            indices: Minor indices, strictly increasing inside each slice and
                in ``[0, minor)``.
            data: Finite values, same length as ``indices``.

        Raises:
            TypeError: If an entry has the wrong type.
            ValueError: If an invariant of the canonical form is violated; the
                message names the first violation.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        rows, columns = _shape(shape)
        major_size, minor_size = (rows, columns) if self._ROW_MAJOR else (columns, rows)
        pointer = tuple(_index(v, "indptr entry") for v in indptr)
        index = tuple(_index(v, "indices entry") for v in indices)
        values = tuple(_finite(v, "data entry") for v in data)
        if len(index) != len(values):
            raise ValueError(
                f"indices and data must have the same length, got {len(index)} "
                f"and {len(values)}"
            )
        if len(pointer) != major_size + 1:
            raise ValueError(
                f"indptr must have length {major_size + 1}, got {len(pointer)}"
            )
        if pointer[0] != 0:
            raise ValueError(f"indptr[0] must be 0, got {pointer[0]}")
        if pointer[-1] != len(index):
            raise ValueError(
                f"indptr[-1] = {pointer[-1]} must equal the number of stored "
                f"entries {len(index)}"
            )
        for k in range(major_size):
            if pointer[k + 1] < pointer[k]:
                raise ValueError(f"indptr decreases at position {k + 1}")
            if pointer[k + 1] > len(index):
                raise ValueError(
                    f"indptr[{k + 1}] = {pointer[k + 1]} exceeds the number of "
                    f"stored entries {len(index)}"
                )
        for k in range(major_size):
            previous = -1
            for position in range(pointer[k], pointer[k + 1]):
                current = index[position]
                if not 0 <= current < minor_size:
                    raise ValueError(
                        f"index {current} in slice {k} is outside [0, {minor_size})"
                    )
                if current <= previous:
                    raise ValueError(
                        f"indices of slice {k} are not strictly increasing; "
                        "build unsorted or duplicate data with from_triplets"
                    )
                previous = current
        object.__setattr__(self, "_shape", (rows, columns))
        object.__setattr__(self, "_indptr", pointer)
        object.__setattr__(self, "_indices", index)
        object.__setattr__(self, "_data", values)

    @classmethod
    @_equation("EQ-LINALG-SPARSE-001")
    def _make(
        cls,
        shape: tuple[int, int],
        indptr: tuple[int, ...],
        indices: tuple[int, ...],
        data: tuple[float, ...],
    ) -> Self:
        """Build an instance from arrays that are already canonical.

        Args:
            shape: ``(m, n)``.
            indptr: Pointer tuple.
            indices: Index tuple.
            data: Value tuple.

        Returns:
            The instance, without revalidation.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        obj = object.__new__(cls)
        object.__setattr__(obj, "_shape", shape)
        object.__setattr__(obj, "_indptr", indptr)
        object.__setattr__(obj, "_indices", indices)
        object.__setattr__(obj, "_data", data)
        return obj

    @_equation("EQ-LINALG-SPARSE-001")
    def __setattr__(self, name: str, value: object) -> None:
        """Refuse assignment: the matrix is immutable.

        Raises:
            AttributeError: Always.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        raise AttributeError(f"{type(self).__name__} is immutable")

    @_equation("EQ-LINALG-SPARSE-001")
    def __delattr__(self, name: str) -> None:
        """Refuse deletion: the matrix is immutable.

        Raises:
            AttributeError: Always.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        raise AttributeError(f"{type(self).__name__} is immutable")

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __reduce__(self) -> tuple[Any, ...]:
        """Support ``pickle`` and ``copy`` of the immutable object.

        Returns:
            The reconstruction recipe.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return (
            _rebuild,
            (type(self), self._shape, self._indptr, self._indices, self._data),
        )

    @_equation("EQ-LINALG-SPARSE-001")
    def __eq__(self, other: object) -> bool:
        """Compare the format, shape and stored arrays.

        Returns:
            ``True`` for the same class with identical stored entries (an
            explicit zero differs from a missing entry).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        if type(other) is not type(self):
            return NotImplemented
        assert isinstance(other, _CompressedMatrix)
        return (
            self._shape == other._shape
            and self._indptr == other._indptr
            and self._indices == other._indices
            and self._data == other._data
        )

    @_equation("EQ-LINALG-SPARSE-001")
    def __hash__(self) -> int:
        """Hash consistently with ``__eq__``.

        Returns:
            The hash of the format, shape and stored arrays.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return hash(
            (type(self).__name__, self._shape, self._indptr, self._indices, self._data)
        )

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return the class, shape and number of stored entries.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return f"{type(self).__name__}(shape={self._shape}, nnz={self.nnz})"

    @property
    @_equation("EQ-LINALG-OP-001")
    def shape(self) -> tuple[int, int]:
        """Return ``(m, n)``.

        References:
            [EQ-LINALG-OP-001]. No equation is evaluated.

        """
        return self._shape

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def nnz(self) -> int:
        """Return the number of stored entries (explicit zeros included).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return len(self._indices)

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def indptr(self) -> tuple[int, ...]:
        """Return the pointer tuple (length ``major + 1``).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._indptr

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def indices(self) -> tuple[int, ...]:
        """Return the minor indices, sorted and unique inside each slice.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._indices

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def data(self) -> tuple[float, ...]:
        """Return the stored values, aligned with ``indices``.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._data

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def _major_size(self) -> int:
        """Return the number of major slices.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._shape[0] if self._ROW_MAJOR else self._shape[1]

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def _minor_size(self) -> int:
        """Return the length of the minor axis.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._shape[1] if self._ROW_MAJOR else self._shape[0]

    @_equation("EQ-LINALG-SPARSE-001")
    def _shape_of(self, major: int, minor: int) -> tuple[int, int]:
        """Return ``(rows, columns)`` for the given major and minor sizes.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return (major, minor) if self._ROW_MAJOR else (minor, major)

    @_equation("EQ-LINALG-SPARSE-002")
    def _gather(self, vector: Vector) -> list[float]:
        """Return one sequential sum per major slice: ``sum_k d_k v[i_k]``.

        Args:
            vector: Validated vector indexed by the minor axis.

        Returns:
            One value per major slice; terms are added in increasing minor
            index starting from ``0.0``.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        pointer, index, data = self._indptr, self._indices, self._data
        out = [0.0] * self._major_size
        for major in range(len(out)):
            total = 0.0
            for position in range(pointer[major], pointer[major + 1]):
                total += data[position] * vector[index[position]]
            out[major] = total
        return out

    @_equation("EQ-LINALG-SPARSE-002")
    def _scatter(self, vector: Vector) -> list[float]:
        """Return the sums ``out[i_k] += d_k v[major]`` over the minor axis.

        Args:
            vector: Validated vector indexed by the major axis.

        Returns:
            One value per minor index; terms are added in increasing major
            index starting from ``0.0``.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        pointer, index, data = self._indptr, self._indices, self._data
        out = [0.0] * self._minor_size
        for major in range(self._major_size):
            weight = vector[major]
            for position in range(pointer[major], pointer[major + 1]):
                out[index[position]] += data[position] * weight
        return out

    @_equation("EQ-LINALG-OP-001")
    @_equation("EQ-LINALG-SPARSE-002")
    def matvec(self, vector: Sequence[float]) -> Vector:
        """Return ``A x`` for ``x`` of length ``n``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            Finite vector of length ``m``; each component is a sequential sum
            in increasing column order.

        Raises:
            TypeError: If an entry is not real.
            ValueError: If the length is wrong or an input or output value is
                not finite (an overflowing product is refused).

        References:
            [EQ-LINALG-SPARSE-002], [EQ-LINALG-OP-001].

        """
        rows, columns = self._shape
        checked = _vector(vector, columns, "sparse matvec input")
        out = self._gather(checked) if self._ROW_MAJOR else self._scatter(checked)
        return _vector(out, rows, "sparse matvec output")

    @_equation("EQ-LINALG-OP-001")
    @_equation("EQ-LINALG-SPARSE-002")
    def rmatvec(self, vector: Sequence[float]) -> Vector:
        """Return ``A'y`` for ``y`` of length ``m`` without forming ``A'``.

        Args:
            vector: Finite vector of length ``m``.

        Returns:
            Finite vector of length ``n``; each component is a sequential sum
            in increasing row order, so ``A.rmatvec(y)`` equals
            ``A.transpose().matvec(y)`` bit for bit.

        Raises:
            TypeError: If an entry is not real.
            ValueError: If the length is wrong or an input or output value is
                not finite.

        References:
            [EQ-LINALG-SPARSE-002], [EQ-LINALG-OP-001].

        """
        rows, columns = self._shape
        checked = _vector(vector, rows, "sparse rmatvec input")
        out = self._scatter(checked) if self._ROW_MAJOR else self._gather(checked)
        return _vector(out, columns, "sparse rmatvec output")

    @_equation("EQ-LINALG-SPARSE-002")
    def _flipped(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
        """Return the arrays of the other format of the same matrix.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        return _flip(
            self._indptr,
            self._indices,
            self._data,
            self._major_size,
            self._minor_size,
        )

    @_equation("EQ-LINALG-SPARSE-002")
    def transpose(self) -> Self:
        """Return ``A'`` in the same format, in ``O(nnz + m + n)``.

        The arrays of the transposed matrix are the arrays of the other
        format of ``A`` read under the swapped shape (counting sort of the
        indices, no comparison sort).

        Returns:
            A matrix of the same class with shape ``(n, m)``.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        rows, columns = self._shape
        return type(self)._make((columns, rows), *self._flipped())

    @_equation("EQ-LINALG-SPARSE-003")
    def diagonal(self) -> Vector:
        """Return the main diagonal (length ``min(m, n)``, zeros included).

        Returns:
            ``(A_00, A_11, ...)``; a missing entry is ``0.0``. Each lookup is
            a binary search inside one slice.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        pointer, index, data = self._indptr, self._indices, self._data
        out: list[float] = []
        for k in range(min(self._shape)):
            start, stop = pointer[k], pointer[k + 1]
            position = bisect_left(index, k, start, stop)
            found = position < stop and index[position] == k
            out.append(data[position] if found else 0.0)
        return tuple(out)

    @_equation("EQ-LINALG-SPARSE-001")
    def entry(self, row: int, column: int) -> float:
        """Return ``A[row, column]`` (``0.0`` for a structural zero).

        Args:
            row: Row index in ``[0, m)``.
            column: Column index in ``[0, n)``.

        Returns:
            The stored value or ``0.0``.

        Raises:
            TypeError: If an index is not an integer.
            IndexError: If an index is out of range.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        rows, columns = self._shape
        i, j = _index(row, "row"), _index(column, "column")
        if not (0 <= i < rows and 0 <= j < columns):
            raise IndexError(f"({i}, {j}) is outside the shape {self._shape}")
        major, minor = (i, j) if self._ROW_MAJOR else (j, i)
        start, stop = self._indptr[major], self._indptr[major + 1]
        position = bisect_left(self._indices, minor, start, stop)
        if position < stop and self._indices[position] == minor:
            return self._data[position]
        return 0.0

    @_equation("EQ-LINALG-SPARSE-001")
    def to_triplets(self) -> tuple[Triplet, ...]:
        """Return the stored entries as ``(row, column, value)`` in storage order.

        Returns:
            Row-major order for CSR, column-major order for CSC; explicit
            zeros are included.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        out: list[Triplet] = []
        for major in range(self._major_size):
            for position in range(self._indptr[major], self._indptr[major + 1]):
                minor = self._indices[position]
                row, column = (major, minor) if self._ROW_MAJOR else (minor, major)
                out.append((row, column, self._data[position]))
        return tuple(out)

    @_equation("EQ-LINALG-SPARSE-001")
    def to_dense(self, *, max_entries: int) -> Matrix:
        """Return the dense matrix as a tuple of row tuples.

        The size limit is required on purpose: a dense copy is a debugging
        and oracle tool, never a hidden step of a sparse algorithm.

        Args:
            max_entries: Largest accepted ``m n``.

        Returns:
            The ``m x n`` matrix.

        Raises:
            TypeError: If ``max_entries`` is not an integer.
            ValueError: If ``m n`` exceeds ``max_entries``.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        limit = _dimension(max_entries, "max_entries")
        rows, columns = self._shape
        if rows * columns > limit:
            raise ValueError(
                f"a dense copy of {rows} x {columns} exceeds max_entries={limit}"
            )
        dense = [[0.0] * columns for _ in range(rows)]
        for row, column, value in self.to_triplets():
            dense[row][column] = value
        return tuple(tuple(r) for r in dense)

    @_equation("EQ-LINALG-SPARSE-001")
    def eliminate_zeros(self) -> Self:
        """Return a copy without the stored entries equal to ``0.0``.

        Only exact zeros are removed; no small coefficient is discarded.

        Returns:
            A matrix of the same class.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        pointer = [0]
        index: list[int] = []
        data: list[float] = []
        for major in range(self._major_size):
            for position in range(self._indptr[major], self._indptr[major + 1]):
                if self._data[position] != 0.0:
                    index.append(self._indices[position])
                    data.append(self._data[position])
            pointer.append(len(index))
        return type(self)._make(self._shape, tuple(pointer), tuple(index), tuple(data))

    @_equation("EQ-LINALG-SPARSE-003")
    def _with_data(self, data: Sequence[float], what: str) -> Self:
        """Return a copy with the same structure and new values.

        Args:
            data: New values aligned with ``indices``.
            what: Operation name for the overflow message.

        Returns:
            A matrix of the same class.

        Raises:
            ValueError: If a value is not finite.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        values = tuple(data)
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{what} produced a nonfinite entry")
        return type(self)._make(self._shape, self._indptr, self._indices, values)

    @_equation("EQ-LINALG-SPARSE-003")
    def scale(self, factor: float) -> Self:
        """Return ``factor * A`` with the same stored structure.

        Args:
            factor: Finite scalar; ``0.0`` keeps the structure with zero
                values (see :meth:`eliminate_zeros`).

        Returns:
            A matrix of the same class.

        Raises:
            ValueError: If an entry overflows.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        alpha = _finite(factor, "factor")
        return self._with_data([alpha * v for v in self._data], "scale")

    @_equation("EQ-LINALG-SPARSE-003")
    def scale_rows(self, factors: Sequence[float]) -> Self:
        """Return ``diag(d) A`` (row ``i`` multiplied by ``d_i``).

        Args:
            factors: Finite vector of length ``m``.

        Returns:
            A matrix of the same class.

        Raises:
            ValueError: If the length is wrong or an entry overflows.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        weights = _vector(factors, self._shape[0], "row factors")
        return self._scaled(weights, self._ROW_MAJOR, "scale_rows")

    @_equation("EQ-LINALG-SPARSE-003")
    def scale_columns(self, factors: Sequence[float]) -> Self:
        """Return ``A diag(d)`` (column ``j`` multiplied by ``d_j``).

        Args:
            factors: Finite vector of length ``n``.

        Returns:
            A matrix of the same class.

        Raises:
            ValueError: If the length is wrong or an entry overflows.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        weights = _vector(factors, self._shape[1], "column factors")
        return self._scaled(weights, not self._ROW_MAJOR, "scale_columns")

    @_equation("EQ-LINALG-SPARSE-003")
    def _scaled(self, weights: Vector, by_major: bool, what: str) -> Self:
        """Multiply every entry by the weight of its major or minor index.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        pointer, index, data = self._indptr, self._indices, self._data
        out = [0.0] * len(data)
        for major in range(self._major_size):
            for position in range(pointer[major], pointer[major + 1]):
                key = major if by_major else index[position]
                out[position] = data[position] * weights[key]
        return self._with_data(out, what)

    @_equation("EQ-LINALG-SPARSE-003")
    def shift_diagonal(self, shift: float) -> Self:
        """Return ``A + shift I`` for a square matrix, with the shift explicit.

        A missing diagonal entry is inserted (unless ``shift`` is ``0.0``);
        an existing one is stored even if the sum is zero. Nothing else
        changes. The cost is ``O(nnz + n)``.

        Args:
            shift: Finite scalar.

        Returns:
            A matrix of the same class.

        Raises:
            ValueError: If the matrix is not square or an entry overflows.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        sigma = _finite(shift, "shift")
        if self._shape[0] != self._shape[1]:
            raise ValueError(f"shift_diagonal needs a square matrix, got {self._shape}")
        pointer = [0]
        index: list[int] = []
        data: list[float] = []
        for k in range(self._major_size):
            start, stop = self._indptr[k], self._indptr[k + 1]
            at = bisect_left(self._indices, k, start, stop)
            index.extend(self._indices[start:at])
            data.extend(self._data[start:at])
            present = at < stop and self._indices[at] == k
            if present:
                index.append(k)
                data.append(self._data[at] + sigma)
                at += 1
            elif sigma != 0.0:
                index.append(k)
                data.append(sigma)
            index.extend(self._indices[at:stop])
            data.extend(self._data[at:stop])
            pointer.append(len(index))
        if not all(map(math.isfinite, data)):
            raise ValueError("shift_diagonal produced a nonfinite entry")
        return type(self)._make(self._shape, tuple(pointer), tuple(index), tuple(data))

    @_equation("EQ-LINALG-SPARSE-003")
    def row_norms(self, order: float = 2) -> Vector:
        """Return the vector norms of the rows.

        The 2-norm uses ``math.hypot`` over the stored entries of a row, which
        neither overflows nor underflows when the squares would.

        Args:
            order: ``1``, ``2`` or ``math.inf``.

        Returns:
            ``m`` nonnegative values.

        Raises:
            ValueError: If ``order`` is not one of the three.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        _check_order(order)
        if self._ROW_MAJOR:
            return _slice_norms(self._indptr, self._data, order)
        pointer, _, data = self._flipped()
        return _slice_norms(pointer, data, order)

    @_equation("EQ-LINALG-SPARSE-003")
    def column_norms(self, order: float = 2) -> Vector:
        """Return the vector norms of the columns.

        Args:
            order: ``1``, ``2`` or ``math.inf``.

        Returns:
            ``n`` nonnegative values.

        Raises:
            ValueError: If ``order`` is not one of the three.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        _check_order(order)
        if not self._ROW_MAJOR:
            return _slice_norms(self._indptr, self._data, order)
        pointer, _, data = self._flipped()
        return _slice_norms(pointer, data, order)

    @_equation("EQ-LINALG-SPARSE-003")
    def submatrix(self, rows: Sequence[int], columns: Sequence[int]) -> Self:
        """Return ``A[rows, columns]`` in the selected order.

        Args:
            rows: Distinct row indices, in the order of the result.
            columns: Distinct column indices, in the order of the result.

        Returns:
            A matrix of the same class with shape ``(len(rows), len(columns))``;
            stored explicit zeros of the selection are kept.

        Raises:
            TypeError: If an index is not an integer.
            ValueError: If an index is out of range or repeated.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        row_list = _selection(rows, self._shape[0], "rows")
        column_list = _selection(columns, self._shape[1], "columns")
        majors, minors = (
            (row_list, column_list) if self._ROW_MAJOR else (column_list, row_list)
        )
        new_position = [-1] * self._minor_size
        for new, old in enumerate(minors):
            new_position[old] = new
        pointer = [0]
        index: list[int] = []
        data: list[float] = []
        for old_major in majors:
            pairs = []
            for position in range(self._indptr[old_major], self._indptr[old_major + 1]):
                new = new_position[self._indices[position]]
                if new >= 0:
                    pairs.append((new, self._data[position]))
            pairs.sort()
            index.extend(p[0] for p in pairs)
            data.extend(p[1] for p in pairs)
            pointer.append(len(index))
        shape = self._shape_of(len(majors), len(minors))
        return type(self)._make(shape, tuple(pointer), tuple(index), tuple(data))

    @_equation("EQ-LINALG-SPARSE-003")
    def symmetry_report(self, *, tolerance: float = 0.0) -> SparseSymmetryReport:
        """Compare ``A`` with ``A'`` without allocating a dense matrix.

        ``A'`` is built in ``O(nnz + n)`` and the two are merged slice by
        slice; a position stored on one side only is compared with zero.

        Args:
            tolerance: Relative tolerance; the matrix counts as symmetric when
                ``max |A_ij - A_ji| <= tolerance max |A_ij|``. The default
                ``0.0`` demands exact equality.

        Returns:
            A :class:`SparseSymmetryReport`.

        Raises:
            ValueError: If ``tolerance`` is negative or not finite.

        References:
            [EQ-LINALG-SPARSE-003].

        """
        tol = _finite(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be nonnegative")
        rows, columns = self._shape
        if rows != columns:
            return SparseSymmetryReport(
                self._shape, False, False, False, None, None, None, None, tol
            )
        mirror = self.transpose()
        pattern = True
        worst = 0.0
        position_of_worst: tuple[int, int] | None = None
        for major in range(self._major_size):
            p, p_end = self._indptr[major], self._indptr[major + 1]
            q, q_end = mirror._indptr[major], mirror._indptr[major + 1]
            while p < p_end or q < q_end:
                left = self._indices[p] if p < p_end else None
                right = mirror._indices[q] if q < q_end else None
                if left is not None and left == right:
                    minor = left
                    gap = abs(self._data[p] - mirror._data[q])
                    p += 1
                    q += 1
                elif right is None or (left is not None and left < right):
                    assert left is not None
                    minor = left
                    gap = abs(self._data[p])
                    pattern = False
                    p += 1
                else:
                    assert right is not None
                    minor = right
                    gap = abs(mirror._data[q])
                    pattern = False
                    q += 1
                if gap > worst:
                    worst = gap
                    position_of_worst = (
                        (major, minor) if self._ROW_MAJOR else (minor, major)
                    )
        largest = max(map(abs, self._data), default=0.0)
        if largest > 0.0:
            relative = worst / largest
        else:
            relative = 0.0 if worst == 0.0 else math.inf
        return SparseSymmetryReport(
            self._shape,
            True,
            pattern,
            worst <= tol * largest,
            worst,
            largest,
            relative,
            position_of_worst,
            tol,
        )


@_equation("EQ-LINALG-SPARSE-003")
def _slice_norms(
    pointer: Sequence[int], values: Sequence[float], order: float
) -> Vector:
    """Return the norm of every slice of a compressed array.

    Args:
        pointer: Pointer array.
        values: Value array aligned with the pointer.
        order: ``1``, ``2`` or ``math.inf``.

    Returns:
        One nonnegative value per slice.

    References:
        [EQ-LINALG-SPARSE-003].

    """
    out: list[float] = []
    for k in range(len(pointer) - 1):
        part = values[pointer[k] : pointer[k + 1]]
        if order == 2:
            out.append(math.hypot(*part))
        elif order == 1:
            out.append(math.fsum(map(abs, part)))
        else:
            out.append(max(map(abs, part), default=0.0))
    return tuple(out)


@_equation("EQ-LINALG-SPARSE-003")
def _check_order(order: float) -> None:
    """Validate the norm order.

    Args:
        order: Candidate order.

    Raises:
        ValueError: If it is not ``1``, ``2`` or ``math.inf``.

    References:
        [EQ-LINALG-SPARSE-003]. No equation is evaluated.

    """
    if order not in (1, 2, math.inf):
        raise ValueError("order must be 1, 2 or math.inf")


@_equation("EQ-LINALG-SPARSE-003")
def _selection(values: Sequence[int], size: int, name: str) -> list[int]:
    """Validate a list of distinct indices in ``[0, size)``.

    Args:
        values: Candidate indices.
        size: Exclusive upper bound.
        name: Name used in error messages.

    Returns:
        The indices as a list of ``int``.

    Raises:
        TypeError: If an entry is not an integer.
        ValueError: If an entry is out of range or repeated.

    References:
        [EQ-LINALG-SPARSE-003]. No equation is evaluated.

    """
    chosen = [_index(v, f"{name} entry") for v in values]
    for v in chosen:
        if not 0 <= v < size:
            raise ValueError(f"{name} entry {v} is outside [0, {size})")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"{name} must not repeat an index")
    return chosen


@dataclass(frozen=True, slots=True)
class SparseSymmetryReport:
    """Result of :meth:`CSRMatrix.symmetry_report`.

    Attributes:
        shape: Shape of the matrix.
        square: Whether ``m == n``; the other fields are ``False`` / ``None``
            when it is not.
        pattern_symmetric: Whether the stored positions are symmetric (an
            explicit zero counts as a stored position).
        symmetric: Whether ``max_asymmetry <= tolerance * max_abs_entry``.
        max_asymmetry: ``max |A_ij - A_ji|`` over all positions (a position
            stored on one side only is compared with zero).
        max_abs_entry: ``max |A_ij|`` over the stored entries.
        relative_asymmetry: ``max_asymmetry / max_abs_entry`` (``0.0`` for the
            zero matrix, ``inf`` if only the denominator vanishes).
        worst_position: ``(row, column)`` of the first largest gap (one of its
            two mirrored positions). It is reported whenever any asymmetry
            exists, also when it is within ``tolerance``; ``None`` only when
            ``max_asymmetry`` is zero (or the matrix is not square).
        tolerance: The tolerance used.

    References:
        [EQ-LINALG-SPARSE-003].

    """

    shape: tuple[int, int]
    square: bool
    pattern_symmetric: bool
    symmetric: bool
    max_asymmetry: float | None
    max_abs_entry: float | None
    relative_asymmetry: float | None
    worst_position: tuple[int, int] | None
    tolerance: float


class CSRMatrix(_CompressedMatrix):
    """Immutable compressed sparse row matrix, a :class:`LinearOperator`.

    ``indptr`` has length ``m + 1`` (starts at 0, nondecreasing, ends at
    ``nnz``); the column indices of row ``i`` are
    ``indices[indptr[i]:indptr[i + 1]]``, strictly increasing, with the
    values at the same positions of ``data``.

    Args:
        shape: ``(m, n)``.
        indptr: Pointer array.
        indices: Column indices.
        data: Finite values.

    Raises:
        TypeError: If an entry has the wrong type.
        ValueError: If the arrays violate the canonical form.

    References:
        [EQ-LINALG-SPARSE-001], [EQ-LINALG-SPARSE-002], [EQ-LINALG-OP-001].

    """

    __slots__ = ()
    _ROW_MAJOR = True

    @_equation("EQ-LINALG-SPARSE-001")
    def to_csr(self) -> CSRMatrix:
        """Return the matrix itself (it is immutable).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self

    @_equation("EQ-LINALG-SPARSE-002")
    def to_csc(self) -> CSCMatrix:
        """Return the same matrix in CSC format in ``O(nnz + m + n)``.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        result = CSCMatrix._make(self._shape, *self._flipped())
        return result


class CSCMatrix(_CompressedMatrix):
    """Immutable compressed sparse column matrix, a :class:`LinearOperator`.

    ``indptr`` has length ``n + 1``; the row indices of column ``j`` are
    ``indices[indptr[j]:indptr[j + 1]]``, strictly increasing.

    Args:
        shape: ``(m, n)``.
        indptr: Pointer array.
        indices: Row indices.
        data: Finite values.

    Raises:
        TypeError: If an entry has the wrong type.
        ValueError: If the arrays violate the canonical form.

    References:
        [EQ-LINALG-SPARSE-001], [EQ-LINALG-SPARSE-002], [EQ-LINALG-OP-001].

    """

    __slots__ = ()
    _ROW_MAJOR = False

    @_equation("EQ-LINALG-SPARSE-001")
    def to_csc(self) -> CSCMatrix:
        """Return the matrix itself (it is immutable).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self

    @_equation("EQ-LINALG-SPARSE-002")
    def to_csr(self) -> CSRMatrix:
        """Return the same matrix in CSR format in ``O(nnz + m + n)``.

        References:
            [EQ-LINALG-SPARSE-002].

        """
        result = CSRMatrix._make(self._shape, *self._flipped())
        return result


SparseMatrix: TypeAlias = CSRMatrix | CSCMatrix
_M = TypeVar("_M", CSRMatrix, CSCMatrix)


class COOBuilder:
    """Mutable coordinate-format collector of ``(row, column, value)`` triplets.

    Each triplet is validated when it is added, so an error names the entry
    that caused it. Duplicates stay as they are until :meth:`to_csr` or
    :meth:`to_csc` sums them. The builder is not thread-safe.

    Args:
        shape: ``(m, n)``.
        explicit_zeros: ``"keep"`` (default) stores a total equal to zero,
            ``"drop"`` removes it.

    Raises:
        TypeError: If the shape has the wrong type.
        ValueError: If a dimension is negative or the policy is unknown.

    References:
        [EQ-LINALG-SPARSE-001].

    """

    __slots__ = ("_columns", "_policy", "_rows", "_shape", "_values")

    @_equation("EQ-LINALG-SPARSE-001")
    def __init__(
        self, shape: tuple[int, int], *, explicit_zeros: ExplicitZeros = "keep"
    ) -> None:
        """Create an empty builder.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        self._shape = _shape(shape)
        self._policy = _policy(explicit_zeros)
        self._rows: list[int] = []
        self._columns: list[int] = []
        self._values: list[float] = []

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def shape(self) -> tuple[int, int]:
        """Return ``(m, n)``.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._shape

    @property
    @_equation("EQ-LINALG-SPARSE-001")
    def explicit_zeros(self) -> str:
        """Return the explicit-zero policy.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return self._policy

    @_equation("EQ-LINALG-SPARSE-001")
    def __len__(self) -> int:
        """Return the number of collected triplets (duplicates counted).

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return len(self._values)

    @_equation("EQ-LINALG-SPARSE-001")
    def _check(self, row: object, column: object, value: object) -> Triplet:
        """Validate one triplet against the shape.

        Raises:
            TypeError: If an index is not an integer or the value not real.
            ValueError: If an index is out of range or the value not finite.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        rows, columns = self._shape
        i, j = _index(row, "row index"), _index(column, "column index")
        if not 0 <= i < rows:
            raise ValueError(f"row index {i} is outside [0, {rows})")
        if not 0 <= j < columns:
            raise ValueError(f"column index {j} is outside [0, {columns})")
        return i, j, _finite(value, f"value at ({i}, {j})")

    @_equation("EQ-LINALG-SPARSE-001")
    def add(self, row: int, column: int, value: float) -> None:
        """Append one triplet.

        Args:
            row: Row index in ``[0, m)``.
            column: Column index in ``[0, n)``.
            value: Finite value.

        Raises:
            TypeError: If an index is not an integer or the value not real.
            ValueError: If an index is out of range or the value not finite.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        i, j, v = self._check(row, column, value)
        self._rows.append(i)
        self._columns.append(j)
        self._values.append(v)

    @_equation("EQ-LINALG-SPARSE-001")
    def extend(self, triplets: Iterable[tuple[int, int, float]]) -> None:
        """Append several triplets, all or none.

        Args:
            triplets: Iterable of ``(row, column, value)``; it is consumed
                once and never modified.

        Raises:
            TypeError: If an item is not a triplet of the right types.
            ValueError: If an index is out of range or a value not finite;
                the builder is unchanged then.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        checked: list[Triplet] = []
        for item in triplets:
            if not isinstance(item, Sequence) or len(item) != 3:
                raise TypeError("each triplet must be (row, column, value)")
            checked.append(self._check(item[0], item[1], item[2]))
        self._rows.extend(t[0] for t in checked)
        self._columns.extend(t[1] for t in checked)
        self._values.extend(t[2] for t in checked)

    @_equation("EQ-LINALG-SPARSE-001")
    def triplets(self) -> tuple[Triplet, ...]:
        """Return the collected triplets in insertion order.

        References:
            [EQ-LINALG-SPARSE-001]. No equation is evaluated.

        """
        return tuple(zip(self._rows, self._columns, self._values, strict=True))

    @_equation("EQ-LINALG-SPARSE-001")
    def to_csr(self) -> CSRMatrix:
        """Canonicalize into a :class:`CSRMatrix`.

        Duplicates are summed sequentially in insertion order. The cost is
        ``O(nnz + m + n)`` (two counting sorts).

        Raises:
            ValueError: If a sum of duplicates is not finite.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        rows, columns = self._shape
        arrays = _compress(
            self._rows,
            self._columns,
            self._values,
            rows,
            columns,
            self._policy == "drop",
            True,
        )
        result = CSRMatrix._make((rows, columns), *arrays)
        return result

    @_equation("EQ-LINALG-SPARSE-001")
    def to_csc(self) -> CSCMatrix:
        """Canonicalize into a :class:`CSCMatrix` (same summation order).

        Raises:
            ValueError: If a sum of duplicates is not finite.

        References:
            [EQ-LINALG-SPARSE-001].

        """
        rows, columns = self._shape
        arrays = _compress(
            self._columns,
            self._rows,
            self._values,
            columns,
            rows,
            self._policy == "drop",
            False,
        )
        result = CSCMatrix._make((rows, columns), *arrays)
        return result


@_equation("EQ-LINALG-SPARSE-001")
def from_triplets(
    shape: tuple[int, int],
    triplets: Iterable[tuple[int, int, float]],
    *,
    format: SparseFormat = "csr",
    explicit_zeros: ExplicitZeros = "keep",
) -> CSRMatrix | CSCMatrix:
    """Build a canonical sparse matrix from ``(row, column, value)`` triplets.

    Triplets may come in any order and may repeat a position; repeated
    positions are summed in input order (first value, then the following
    ones added one by one). The input is never modified.

    Args:
        shape: ``(m, n)``.
        triplets: Iterable of ``(row, column, value)``.
        format: ``"csr"`` or ``"csc"``.
        explicit_zeros: ``"keep"`` (default) stores a position whose total is
            exactly zero; ``"drop"`` removes it.

    Returns:
        A :class:`CSRMatrix` or :class:`CSCMatrix`.

    Raises:
        TypeError: If an index is not an integer or a value not real.
        ValueError: If an index is out of range, a value or a sum is not
            finite, or ``format`` / ``explicit_zeros`` is unknown.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    if format not in ("csr", "csc"):
        raise ValueError(f"format must be 'csr' or 'csc', got {format!r}")
    builder = COOBuilder(shape, explicit_zeros=explicit_zeros)
    builder.extend(triplets)
    return builder.to_csr() if format == "csr" else builder.to_csc()


@_equation("EQ-LINALG-SPARSE-001")
def from_dense(
    rows: Sequence[Sequence[float]],
    *,
    format: SparseFormat = "csr",
    explicit_zeros: ExplicitZeros = "drop",
) -> CSRMatrix | CSCMatrix:
    """Convert a small dense row-sequence matrix into sparse storage.

    Args:
        rows: Rectangular finite matrix as a sequence of rows; an empty
            sequence gives shape ``(0, 0)``.
        format: ``"csr"`` or ``"csc"``.
        explicit_zeros: ``"drop"`` (default) leaves exact zeros out,
            ``"keep"`` stores every entry.

    Returns:
        The sparse matrix.

    Raises:
        TypeError: If an entry is not real.
        ValueError: If the rows differ in length or an entry is not finite.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    row_list = [list(r) for r in rows]
    width = len(row_list[0]) if row_list else 0
    if any(len(r) != width for r in row_list):
        raise ValueError("all rows must have the same length")
    triplets = [(i, j, v) for i, r in enumerate(row_list) for j, v in enumerate(r)]
    if explicit_zeros == "drop":
        triplets = [t for t in triplets if _finite(t[2], "entry") != 0.0]
    return from_triplets(
        (len(row_list), width), triplets, format=format, explicit_zeros=explicit_zeros
    )


@_equation("EQ-LINALG-SPARSE-001")
@_scientific_method(
    "uncertis.to_csr", operation="numerics.linalg.convert_sparse_format"
)
def to_csr(source: object) -> CSRMatrix:
    """Return ``source`` as a :class:`CSRMatrix`.

    Args:
        source: A :class:`CSRMatrix`, :class:`CSCMatrix`, :class:`COOBuilder`
            or a dense row-sequence matrix (zeros dropped).

    Returns:
        The CSR matrix (the same object if it already is one).

    Raises:
        TypeError: If ``source`` is none of these.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    if isinstance(source, CSRMatrix):
        return source
    if isinstance(source, CSCMatrix):
        return source.to_csr()
    if isinstance(source, COOBuilder):
        return source.to_csr()
    if isinstance(source, (tuple, list)):
        converted = from_dense(source, format="csr")
        assert isinstance(converted, CSRMatrix)
        return converted
    raise TypeError("cannot convert this object to CSRMatrix")


@_equation("EQ-LINALG-SPARSE-001")
@_scientific_method(
    "uncertis.to_csc", operation="numerics.linalg.convert_sparse_format"
)
def to_csc(source: object) -> CSCMatrix:
    """Return ``source`` as a :class:`CSCMatrix`.

    Args:
        source: A :class:`CSRMatrix`, :class:`CSCMatrix`, :class:`COOBuilder`
            or a dense row-sequence matrix (zeros dropped).

    Returns:
        The CSC matrix (the same object if it already is one).

    Raises:
        TypeError: If ``source`` is none of these.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    if isinstance(source, CSCMatrix):
        return source
    if isinstance(source, CSRMatrix):
        return source.to_csc()
    if isinstance(source, COOBuilder):
        return source.to_csc()
    if isinstance(source, (tuple, list)):
        converted = from_dense(source, format="csc")
        assert isinstance(converted, CSCMatrix)
        return converted
    raise TypeError("cannot convert this object to CSCMatrix")


@_equation("EQ-LINALG-SPARSE-003")
@_scientific_method(
    "uncertis.sparse_diagonal", operation="numerics.linalg.extract_diagonal"
)
def sparse_diagonal(matrix: CSRMatrix | CSCMatrix) -> Vector:
    """Return the main diagonal of a sparse matrix (length ``min(m, n)``).

    Args:
        matrix: A sparse matrix.

    Returns:
        The diagonal, with ``0.0`` for a structural zero.

    References:
        [EQ-LINALG-SPARSE-003].

    """
    return matrix.diagonal()


@_equation("EQ-LINALG-SPARSE-003")
@_scientific_method(
    "uncertis.sparse_symmetry_report", operation="numerics.linalg.symmetry_report"
)
def sparse_symmetry_report(
    matrix: CSRMatrix | CSCMatrix, *, tolerance: float = 0.0
) -> SparseSymmetryReport:
    """Report the symmetry of a sparse matrix without dense allocation.

    Args:
        matrix: A sparse matrix.
        tolerance: Relative tolerance (see :meth:`CSRMatrix.symmetry_report`).

    Returns:
        A :class:`SparseSymmetryReport`.

    References:
        [EQ-LINALG-SPARSE-003].

    """
    return matrix.symmetry_report(tolerance=tolerance)


@_equation("EQ-LINALG-SPARSE-001")
@_scientific_method(
    "uncertis.sparse_identity", operation="numerics.linalg.build_sparse_matrix"
)
def sparse_identity(size: int) -> CSRMatrix:
    """Return the ``n x n`` identity as a CSR matrix with ``n`` stored ones.

    Args:
        size: ``n >= 0``.

    Returns:
        The identity.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    n = _dimension(size, "size")
    result = CSRMatrix._make((n, n), tuple(range(n + 1)), tuple(range(n)), (1.0,) * n)
    return result


@_equation("EQ-LINALG-SPARSE-001")
@_scientific_method(
    "uncertis.sparse_from_diagonal", operation="numerics.linalg.build_sparse_matrix"
)
def sparse_from_diagonal(
    values: Sequence[float], *, explicit_zeros: ExplicitZeros = "keep"
) -> CSRMatrix:
    """Return the square diagonal matrix ``diag(values)`` in CSR format.

    Args:
        values: Finite diagonal.
        explicit_zeros: ``"keep"`` stores zeros of the diagonal, ``"drop"``
            leaves them out.

    Returns:
        The diagonal matrix.

    Raises:
        TypeError: If an entry is not real.
        ValueError: If an entry is not finite.

    References:
        [EQ-LINALG-SPARSE-001].

    """
    checked = [_finite(v, "diagonal entry") for v in values]
    n = len(checked)
    builder = COOBuilder((n, n), explicit_zeros=explicit_zeros)
    builder.extend((i, i, v) for i, v in enumerate(checked))
    return builder.to_csr()


@_equation("EQ-LINALG-SPARSE-004")
@_scientific_method(
    "uncertis.sparse_add", operation="numerics.linalg.sparse_linear_combination"
)
def sparse_add(
    a: _M,
    b: _M,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> _M:
    """Return ``alpha A + beta B`` for two matrices of one format and shape.

    The union of the two patterns is stored (a position that cancels stays as
    an explicit zero). The cost is ``O(nnz(A) + nnz(B) + m)``; this is a sum,
    not a sparse matrix-matrix product.

    Args:
        a: First matrix.
        b: Second matrix, same class and shape.
        alpha: Finite scalar for ``a``.
        beta: Finite scalar for ``b``.

    Returns:
        A matrix of the same class.

    Raises:
        TypeError: If the classes differ.
        ValueError: If the shapes differ or an entry overflows.

    References:
        [EQ-LINALG-SPARSE-004].

    """
    if type(a) is not type(b):
        raise TypeError("sparse_add needs two matrices of the same format")
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} and {b.shape} differ")
    x, y = _finite(alpha, "alpha"), _finite(beta, "beta")
    pointer = [0]
    index: list[int] = []
    data: list[float] = []
    for major in range(a._major_size):
        p, p_end = a._indptr[major], a._indptr[major + 1]
        q, q_end = b._indptr[major], b._indptr[major + 1]
        while p < p_end or q < q_end:
            left = a._indices[p] if p < p_end else None
            right = b._indices[q] if q < q_end else None
            if left is not None and left == right:
                index.append(left)
                data.append(x * a._data[p] + y * b._data[q])
                p += 1
                q += 1
            elif right is None or (left is not None and left < right):
                assert left is not None
                index.append(left)
                data.append(x * a._data[p])
                p += 1
            else:
                assert right is not None
                index.append(right)
                data.append(y * b._data[q])
                q += 1
        pointer.append(len(index))
    if not all(map(math.isfinite, data)):
        raise ValueError("sparse_add produced a nonfinite entry")
    return type(a)._make(a.shape, tuple(pointer), tuple(index), tuple(data))


@_equation("EQ-LINALG-SPARSE-004")
@_scientific_method(
    "uncertis.sparse_kron", operation="numerics.linalg.sparse_kronecker_product"
)
def sparse_kron(a: CSRMatrix | CSCMatrix, b: CSRMatrix | CSCMatrix) -> CSRMatrix:
    """Return the Kronecker product ``A (x) B`` as a CSR matrix.

    ``(A (x) B)[i p_b + p, j q_b + q] = A_ij B_pq`` with ``B`` of shape
    ``(p_b, q_b)``. The number of stored entries is ``nnz(A) nnz(B)``.

    Args:
        a: Left factor (converted to CSR if needed).
        b: Right factor (converted to CSR if needed).

    Returns:
        The product, with shape ``(m_a m_b, n_a n_b)``.

    Raises:
        ValueError: If a product of entries overflows.

    References:
        [EQ-LINALG-SPARSE-004].

    """
    left, right = to_csr(a), to_csr(b)
    ma, na = left.shape
    mb, nb = right.shape
    pointer = [0]
    index: list[int] = []
    data: list[float] = []
    for i in range(ma):
        a_start, a_stop = left._indptr[i], left._indptr[i + 1]
        for p in range(mb):
            b_start, b_stop = right._indptr[p], right._indptr[p + 1]
            for ka in range(a_start, a_stop):
                base = left._indices[ka] * nb
                weight = left._data[ka]
                for kb in range(b_start, b_stop):
                    index.append(base + right._indices[kb])
                    data.append(weight * right._data[kb])
            pointer.append(len(index))
    if not all(map(math.isfinite, data)):
        raise ValueError("sparse_kron produced a nonfinite entry")
    result = CSRMatrix._make(
        (ma * mb, na * nb), tuple(pointer), tuple(index), tuple(data)
    )
    return result


@_equation("EQ-LINALG-SPARSE-004")
def sparse_poisson_1d(size: int, *, scale: float = 1.0) -> CSRMatrix:
    """Return the Dirichlet Poisson stencil ``scale * tridiag(-1, 2, -1)``.

    The matrix has ``3 n - 2`` stored entries, and the vector
    ``v_k = sin(j k pi / (n + 1))``, ``k = 1, ..., n`` (stored at the
    0-based index ``k - 1``), is an eigenvector for the eigenvalue
    ``scale (2 - 2 cos(j pi / (n + 1)))``, ``j = 1, ..., n``
    [EQ-LINALG-SPARSE-004].

    Args:
        size: Number of interior points ``n >= 1``.
        scale: Finite factor (for example ``1 / h^2``).

    Returns:
        The tridiagonal CSR matrix.

    Raises:
        ValueError: If ``size < 1`` or the scale is not finite.

    References:
        [EQ-LINALG-SPARSE-004].

    """
    n = _dimension(size, "size")
    if n < 1:
        raise ValueError("size must be at least 1")
    c = _finite(scale, "scale")
    pointer = [0]
    index: list[int] = []
    data: list[float] = []
    for i in range(n):
        if i > 0:
            index.append(i - 1)
            data.append(-c)
        index.append(i)
        data.append(2.0 * c)
        if i < n - 1:
            index.append(i + 1)
            data.append(-c)
        pointer.append(len(index))
    if not all(map(math.isfinite, data)):
        raise ValueError("scale overflows the stencil")
    result = CSRMatrix._make((n, n), tuple(pointer), tuple(index), tuple(data))
    return result


@_equation("EQ-LINALG-SPARSE-004")
def sparse_poisson_2d(nx: int, ny: int | None = None) -> CSRMatrix:
    """Return the five-point Dirichlet Laplacian as a Kronecker sum.

    ``L = I_ny (x) T_nx + T_ny (x) I_nx`` with ``T_k = tridiag(-1, 2, -1)``;
    the unknown ``(ix, iy)`` has number ``ix + nx iy``. The boundary rows are
    absent (homogeneous Dirichlet values are eliminated, not stored). The
    eigenvalues are ``(2 - 2 cos(j pi / (nx + 1))) + (2 - 2 cos(k pi / (ny +
    1)))`` and ``nnz = 5 nx ny - 2 nx - 2 ny`` [EQ-LINALG-SPARSE-004].

    Args:
        nx: Interior points in the fast direction, ``>= 1``.
        ny: Interior points in the slow direction (default ``nx``).

    Returns:
        The ``nx ny x nx ny`` CSR matrix.

    Raises:
        ValueError: If a count is below 1.

    References:
        [EQ-LINALG-SPARSE-004].

    """
    ny_value = nx if ny is None else ny
    tx, ty = sparse_poisson_1d(nx), sparse_poisson_1d(ny_value)
    return sparse_add(
        sparse_kron(sparse_identity(ny_value), tx),
        sparse_kron(ty, sparse_identity(nx)),
    )


@dataclass(frozen=True, slots=True)
class BarStiffness:
    """Assembled stiffness matrix of a one-dimensional bar.

    Attributes:
        matrix: The stiffness matrix on the free nodes (fixed nodes are
            eliminated, not penalised).
        free_nodes: Node numbers of the rows and columns of ``matrix``.
        fixed_nodes: Eliminated node numbers, increasing.
        rigid_modes: One vector per connected group of free nodes that has
            no fixed node: ``1.0`` on the nodes of the group, ``0.0``
            elsewhere (indexed like ``free_nodes``). Each one satisfies
            ``K r = 0`` up to rounding, so ``matrix`` is singular exactly
            when this tuple is not empty. No shift is added.

    References:
        [EQ-LINALG-SPARSE-004].

    """

    matrix: CSRMatrix
    free_nodes: tuple[int, ...]
    fixed_nodes: tuple[int, ...]
    rigid_modes: tuple[Vector, ...]

    @property
    @_equation("EQ-LINALG-SPARSE-004")
    def singular(self) -> bool:
        """Return whether a rigid mode remains (the matrix is singular).

        References:
            [EQ-LINALG-SPARSE-004]. No equation is evaluated.

        """
        return bool(self.rigid_modes)


@_equation("EQ-LINALG-SPARSE-004")
@_scientific_method(
    "uncertis.assemble_bar_stiffness",
    operation="numerics.linalg.bar_stiffness_assembly",
)
def assemble_bar_stiffness(
    num_nodes: int,
    elements: Sequence[tuple[int, int]],
    stiffness: Sequence[float],
    *,
    fixed: Sequence[int] = (),
) -> BarStiffness:
    """Assemble ``K = sum_e k_e [[1, -1], [-1, 1]]`` and eliminate fixed nodes.

    Element ``e`` joins nodes ``(a, b)`` with axial stiffness ``k_e = E A / h``
    and adds ``k_e`` to ``K_aa`` and ``K_bb`` and ``-k_e`` to ``K_ab`` and
    ``K_ba`` [EQ-LINALG-SPARSE-004]. Contributions are summed in element
    order; any element order gives the same matrix up to rounding. Rows and
    columns of the ``fixed`` nodes are removed (the displacement there is
    zero). With no fixed node in a group of connected nodes that group can
    translate rigidly and the matrix is singular: the rigid mode is reported
    in ``rigid_modes`` and nothing is shifted.

    Args:
        num_nodes: Number of nodes ``>= 1``.
        elements: Pairs of distinct node numbers.
        stiffness: Positive finite ``E A / h`` per element.
        fixed: Distinct node numbers to eliminate.

    Returns:
        A :class:`BarStiffness`.

    Raises:
        TypeError: If an index is not an integer.
        ValueError: If a node is out of range or repeated in ``fixed``, an
            element joins a node to itself, the lengths differ, or a
            stiffness is not positive and finite.

    References:
        [EQ-LINALG-SPARSE-004].

    """
    n = _dimension(num_nodes, "num_nodes")
    if n < 1:
        raise ValueError("num_nodes must be at least 1")
    if len(elements) != len(stiffness):
        raise ValueError("elements and stiffness must have the same length")
    fixed_nodes = tuple(sorted(_selection(fixed, n, "fixed")))
    builder = COOBuilder((n, n))
    parent = list(range(n))

    def find(node: int) -> int:
        """Return the root of ``node`` with path halving.

        References:
            [EQ-LINALG-SPARSE-004]. No equation is evaluated.

        """
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for element, k_value in zip(elements, stiffness, strict=True):
        a, b = (_index(v, "element node") for v in element)
        k = _finite(k_value, "stiffness")
        if not (0 <= a < n and 0 <= b < n):
            raise ValueError(f"element ({a}, {b}) has a node outside [0, {n})")
        if a == b:
            raise ValueError(f"element ({a}, {b}) joins a node to itself")
        if k <= 0.0:
            raise ValueError("stiffness must be positive")
        builder.extend(((a, a, k), (b, b, k), (a, b, -k), (b, a, -k)))
        parent[find(a)] = find(b)
    fixed_set = set(fixed_nodes)
    free = tuple(i for i in range(n) if i not in fixed_set)
    full = builder.to_csr()
    matrix: CSRMatrix = full.submatrix(free, free)
    anchored = {find(i) for i in fixed_nodes}
    groups: dict[int, list[int]] = {}
    for position, node in enumerate(free):
        root = find(node)
        if root not in anchored:
            groups.setdefault(root, []).append(position)
    modes: list[Vector] = []
    for members in sorted(groups.values()):
        mode = [0.0] * len(free)
        for position in members:
            mode[position] = 1.0
        modes.append(tuple(mode))
    return BarStiffness(matrix, free, fixed_nodes, tuple(modes))
