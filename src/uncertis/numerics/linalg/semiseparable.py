"""Symmetric semiseparable-plus-diagonal matrices in generator form.

A matrix of this class is described by a diagonal ``a``, two families of
vectors ``u_i`` and ``v_j`` of length ``r`` and transition matrices ``T_k``
of size ``r``:

``A_ii = a_i``, and for ``i > j``,
``A_ij = A_ji = u_i' T_(i-1) T_(i-2) ... T_j v_j``

([EQ-LINALG-SEMISEP-001]). Every block of the strictly lower triangle has
rank at most ``r``. The covariance matrix of a stationary Gaussian process
with a state-space form, observed at ordered times, has this structure with
``T_k`` the state transition between consecutive times, which is why the
class exists; nothing in it is specific to that use.

All operations work on the generators in ``O(n r^2)`` operations (``O(n r)``
without transitions) and never form the ``n x n`` matrix:

- the product ``A x`` by one forward and one backward sweep
  ([EQ-LINALG-SEMISEP-002]);
- the factorization ``A = L D L'`` with ``L`` unit lower triangular and of
  the same generator form, by a recursion on a matrix of size ``r``
  ([EQ-LINALG-SEMISEP-003]);
- the solution of ``A x = b``, the determinant and its logarithm from the
  factorization ([EQ-LINALG-SEMISEP-004]).

The recursions use ring and field operations only, so with ``exact=True``
they run in rational arithmetic without rounding.

The factorization takes no pivots. It exists when every leading principal
minor is nonzero and is backward stable when ``A`` is positive definite. In
floating point a pivot that is not above the rounding error of its own
evaluation is refused as well ([EQ-LINALG-SEMISEP-003]): a matrix that is
singular to working precision gives such a residue, of either sign. By
default a nonpositive pivot is refused; ``require_positive_definite=False``
admits indefinite matrices with nonzero pivots, without a statement about
the growth of rounding errors. Nothing is added to the diagonal in either
case.

Main entry points:
    ``SymmetricSemiseparable``: the matrix; ``matvec``, ``entry``,
        ``to_dense`` and ``factor``.
    ``SemiseparableLDL``: the factorization; ``solve``, ``solve_lower``,
        ``determinant``, ``log_determinant`` and ``condition_lower_bound``.

Assumptions:
    The generators describe the matrix the caller means: the class cannot
    check that a matrix given by generators is the covariance of anything.

Common pitfalls:
    - ``rank`` is the length of the generators, an upper bound of the
      semiseparability rank, not the rank of the matrix.
    - ``to_dense`` builds all ``n^2`` entries; it exists for tests and small
      examples.
    - ``condition_lower_bound`` is a lower bound of the 2-norm condition
      number of a positive definite matrix. A small value proves nothing; a
      large one is a warning.

Experimental (unreleased; ADR-0562).

References:
    [EQ-LINALG-SEMISEP-001] to [EQ-LINALG-SEMISEP-005],
    [REF-EIDELMAN-GOHBERG-1999], [REF-FOREMAN-MACKEY-2017],
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

__all__ = [
    "SemiseparableLDL",
    "SymmetricSemiseparable",
]

Number = float | Fraction
_Vector = tuple[Number, ...]
_Matrix = tuple[_Vector, ...]

_EPSILON = sys.float_info.epsilon


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _number(value: object, exact: bool, name: str) -> Number:
    """Convert a real number to the arithmetic of the matrix.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if exact:
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite, got {number}")
        return Fraction(number)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _vector(values: object, size: int | None, exact: bool, name: str) -> _Vector:
    """Convert a sequence of real numbers, optionally of a required length.

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If the length is wrong or an entry is not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if size is not None and len(values) != size:
        raise ValueError(f"{name} must have {size} entries, got {len(values)}")
    return tuple(_number(v, exact, f"{name}[{i}]") for i, v in enumerate(values))


@_equation("EQ-LINALG-SEMISEP-002")
def _dot(left: Sequence[Number], right: Sequence[Number], exact: bool) -> Number:
    """Return the inner product of two generator vectors.

    References:
        [EQ-LINALG-SEMISEP-002].

    """
    if exact:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))
    return math.fsum(
        cast(float, a) * cast(float, b) for a, b in zip(left, right, strict=True)
    )


@_equation("EQ-LINALG-SEMISEP-002")
def _apply(matrix: _Matrix, vector: Sequence[Number], exact: bool) -> list[Number]:
    """Return ``matrix @ vector``.

    References:
        [EQ-LINALG-SEMISEP-002].

    """
    return [_dot(row, vector, exact) for row in matrix]


@_equation("EQ-LINALG-SEMISEP-002")
def _apply_transpose(
    matrix: _Matrix, vector: Sequence[Number], exact: bool
) -> list[Number]:
    """Return ``matrix' @ vector``.

    References:
        [EQ-LINALG-SEMISEP-002].

    """
    size = len(vector)
    return [
        _dot([matrix[k][column] for k in range(size)], vector, exact)
        for column in range(size)
    ]


@dataclass(frozen=True)
class SemiseparableLDL:
    """The factorization ``A = L D L'`` of a semiseparable-plus-diagonal matrix.

    ``L`` is unit lower triangular with
    ``L_ij = u_i' T_(i-1) ... T_j w_j`` for ``i > j``: the left generators
    and the transitions of ``A`` and new right generators ``w_j``.

    Attributes:
        pivots: The diagonal of ``D``.
        weights: The generators ``w_j``, one row per index.
        left: The generators ``u_i`` of the matrix.
        transitions: The transitions of the matrix, or ``None`` for the
            identity.
        exact: Whether the arithmetic is rational.

    Equation:
        [EQ-LINALG-SEMISEP-003].

    References:
        [REF-EIDELMAN-GOHBERG-1999], [REF-FOREMAN-MACKEY-2017].

    """

    pivots: _Vector
    weights: _Matrix
    left: _Matrix
    transitions: tuple[_Matrix, ...] | None
    exact: bool

    @property
    @_equation("EQ-LINALG-SEMISEP-001")
    def size(self) -> int:
        """Return the order ``n`` of the matrix.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        return len(self.pivots)

    @property
    @_equation("EQ-LINALG-SEMISEP-003")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def positive_definite(self) -> bool:
        """Return whether every pivot is positive.

        In exact arithmetic this is equivalent to the matrix being positive
        definite; in floating point it is the statement about the computed
        pivots.

        References:
            [EQ-LINALG-SEMISEP-003], [REF-GOLUB-VANLOAN-2013].

        """
        return all(pivot > 0 for pivot in self.pivots)

    @_equation("EQ-LINALG-SEMISEP-003")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def inertia(self) -> tuple[int, int]:
        """Return the numbers of positive and of negative pivots.

        By Sylvester's law of inertia these are the numbers of positive and
        negative eigenvalues of the matrix (no pivot is zero).

        References:
            [EQ-LINALG-SEMISEP-003], [REF-GOLUB-VANLOAN-2013].

        """
        positive = sum(1 for pivot in self.pivots if pivot > 0)
        return positive, len(self.pivots) - positive

    @_equation("EQ-LINALG-SEMISEP-004")
    def _forward(self, rhs: _Vector) -> list[Number]:
        """Solve ``L z = rhs`` by one forward sweep.

        References:
            [EQ-LINALG-SEMISEP-004].

        """
        exact = self.exact
        rank = len(self.left[0]) if self.left else 0
        zero: Number = Fraction(0) if exact else 0.0
        carry: list[Number] = [zero] * rank
        solution: list[Number] = []
        last = len(rhs) - 1
        for index, value in enumerate(rhs):
            entry = value - _dot(self.left[index], carry, exact)
            solution.append(entry)
            if index < last:
                weight = self.weights[index]
                carry = [c + w * entry for c, w in zip(carry, weight, strict=True)]
                if self.transitions is not None:
                    carry = _apply(self.transitions[index], carry, exact)
        return solution

    @_equation("EQ-LINALG-SEMISEP-004")
    def _backward(self, rhs: Sequence[Number]) -> list[Number]:
        """Solve ``L' x = rhs`` by one backward sweep.

        References:
            [EQ-LINALG-SEMISEP-004].

        """
        exact = self.exact
        size = len(rhs)
        rank = len(self.left[0]) if self.left else 0
        zero: Number = Fraction(0) if exact else 0.0
        carry: list[Number] = [zero] * rank
        solution: list[Number] = [zero] * size
        for index in range(size - 1, -1, -1):
            entry = rhs[index] - _dot(self.weights[index], carry, exact)
            solution[index] = entry
            if index > 0:
                left = self.left[index]
                carry = [c + u * entry for c, u in zip(carry, left, strict=True)]
                if self.transitions is not None:
                    carry = _apply_transpose(self.transitions[index - 1], carry, exact)
        return solution

    @_equation("EQ-LINALG-SEMISEP-004")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solve_lower(self, rhs: Sequence[float | Fraction]) -> tuple[Number, ...]:
        """Return ``z`` with ``L z = rhs``.

        With ``A = L D L'`` positive definite, ``z_i / sqrt(D_i)`` are the
        whitened residuals of ``rhs`` and ``rhs' A^-1 rhs = sum z_i^2 / D_i``.

        Args:
            rhs: Right-hand side of length ``n``.

        Returns:
            The solution.

        Raises:
            TypeError: If ``rhs`` is not a sequence of real numbers.
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-LINALG-SEMISEP-004].

        References:
            [REF-GOLUB-VANLOAN-2013].

        """
        return tuple(self._forward(_vector(rhs, self.size, self.exact, "rhs")))

    @_equation("EQ-LINALG-SEMISEP-004")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solve(self, rhs: Sequence[float | Fraction]) -> tuple[Number, ...]:
        """Return ``x`` with ``A x = rhs``.

        Args:
            rhs: Right-hand side of length ``n``.

        Returns:
            The solution, by a forward sweep, a division by the pivots and
            a backward sweep.

        Raises:
            TypeError: If ``rhs`` is not a sequence of real numbers.
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-LINALG-SEMISEP-004].

        References:
            [REF-GOLUB-VANLOAN-2013].

        """
        forward = self._forward(_vector(rhs, self.size, self.exact, "rhs"))
        scaled = [
            value / pivot for value, pivot in zip(forward, self.pivots, strict=True)
        ]
        return tuple(self._backward(scaled))

    @_equation("EQ-LINALG-SEMISEP-004")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def determinant(self) -> Number:
        """Return ``det A``, the product of the pivots.

        In floating point the product can overflow or underflow for large
        ``n``; use :meth:`log_determinant` for a positive definite matrix.

        Equation:
            [EQ-LINALG-SEMISEP-004].

        References:
            [REF-GOLUB-VANLOAN-2013].

        """
        if self.exact:
            product: Number = Fraction(1)
            for pivot in self.pivots:
                product = product * pivot
            return product
        return math.prod(cast(tuple[float, ...], self.pivots))

    @_equation("EQ-LINALG-SEMISEP-004")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def log_determinant(self) -> float:
        """Return ``log det A`` of a positive definite matrix.

        Returns:
            The sum of the logarithms of the pivots.

        Raises:
            ValueError: If a pivot is not positive.

        Equation:
            [EQ-LINALG-SEMISEP-004].

        References:
            [REF-GOLUB-VANLOAN-2013].

        """
        for index, pivot in enumerate(self.pivots):
            if not pivot > 0:
                raise ValueError(
                    f"pivot {index} is {pivot!r}; the logarithm of the "
                    "determinant is defined here for a positive definite "
                    "matrix only"
                )
        return math.fsum(math.log(pivot) for pivot in self.pivots)

    @_equation("EQ-LINALG-SEMISEP-005")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def condition_lower_bound(self) -> float:
        """Return a lower bound of the 2-norm condition number.

        Each pivot of a positive definite matrix is the reciprocal of a
        diagonal entry of the inverse of a leading principal submatrix and
        lies between the smallest and the largest eigenvalue of the matrix,
        so ``max D / min D <= cond_2(A)`` ([EQ-LINALG-SEMISEP-005]). The
        statement holds for the exact pivots; the computed ones carry their
        rounding.

        Raises:
            ValueError: If a pivot is not positive.

        Equation:
            [EQ-LINALG-SEMISEP-005].

        References:
            [REF-GOLUB-VANLOAN-2013].

        """
        if not self.positive_definite:
            raise ValueError(
                "the bound holds for a positive definite matrix; a pivot is "
                "not positive"
            )
        return float(max(self.pivots) / min(self.pivots))


class SymmetricSemiseparable:
    """A symmetric matrix given by a diagonal and low-rank generators.

    Args:
        diagonal: ``a_i``, ``n`` entries.
        left: ``u_i``, ``n`` rows of ``r`` entries.
        right: ``v_j``, ``n`` rows of ``r`` entries.
        transitions: ``T_k`` for ``k = 0, ..., n - 2``, each ``r x r``, the
            transition from index ``k`` to ``k + 1``; ``None`` for identity
            transitions.
        exact: Use rational arithmetic (a float is taken as the rational
            number it stores).

    Raises:
        TypeError: If an argument is not a sequence of real numbers.
        ValueError: If the shapes do not fit or an entry is not finite.

    Equation:
        [EQ-LINALG-SEMISEP-001].

    References:
        [REF-EIDELMAN-GOHBERG-1999], [REF-FOREMAN-MACKEY-2017].

    """

    __slots__ = ("_diagonal", "_exact", "_left", "_right", "_transitions")

    @_equation("EQ-LINALG-SEMISEP-001")
    def __init__(
        self,
        diagonal: Sequence[float | Fraction],
        left: Sequence[Sequence[float | Fraction]],
        right: Sequence[Sequence[float | Fraction]],
        transitions: Sequence[Sequence[Sequence[float | Fraction]]] | None = None,
        *,
        exact: bool = False,
    ) -> None:
        """Validate and store the generators.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        use_exact = bool(exact)
        main = _vector(diagonal, None, use_exact, "diagonal")
        size = len(main)
        if size == 0:
            raise ValueError("diagonal must not be empty")
        for name, rows in (("left", left), ("right", right)):
            if isinstance(rows, str | bytes) or not isinstance(rows, Sequence):
                raise TypeError(f"{name} must be a sequence of rows")
            if len(rows) != size:
                raise ValueError(f"{name} must have {size} rows, got {len(rows)}")
        first = left[0]
        if isinstance(first, str | bytes) or not isinstance(first, Sequence):
            raise TypeError("left[0] must be a sequence of real numbers")
        rank = len(first)
        self._left: _Matrix = tuple(
            _vector(row, rank, use_exact, f"left[{i}]") for i, row in enumerate(left)
        )
        self._right: _Matrix = tuple(
            _vector(row, rank, use_exact, f"right[{i}]") for i, row in enumerate(right)
        )
        if transitions is None:
            self._transitions: tuple[_Matrix, ...] | None = None
        else:
            if isinstance(transitions, str | bytes) or not isinstance(
                transitions, Sequence
            ):
                raise TypeError("transitions must be a sequence of matrices")
            if len(transitions) != size - 1:
                raise ValueError(
                    f"transitions must have {size - 1} matrices, got {len(transitions)}"
                )
            stored: list[_Matrix] = []
            for k, matrix in enumerate(transitions):
                if isinstance(matrix, str | bytes) or not isinstance(matrix, Sequence):
                    raise TypeError(f"transitions[{k}] must be a sequence of rows")
                if len(matrix) != rank:
                    raise ValueError(
                        f"transitions[{k}] must have {rank} rows, got {len(matrix)}"
                    )
                stored.append(
                    tuple(
                        _vector(row, rank, use_exact, f"transitions[{k}][{i}]")
                        for i, row in enumerate(matrix)
                    )
                )
            self._transitions = tuple(stored)
        self._diagonal = main
        self._exact = use_exact

    # -- description -------------------------------------------------------

    @property
    @_equation("EQ-LINALG-SEMISEP-001")
    def size(self) -> int:
        """Return the order ``n`` of the matrix.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        return len(self._diagonal)

    @property
    @_equation("EQ-LINALG-SEMISEP-001")
    def shape(self) -> tuple[int, int]:
        """Return ``(n, n)``.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        return len(self._diagonal), len(self._diagonal)

    @property
    @_equation("EQ-LINALG-SEMISEP-001")
    def rank(self) -> int:
        """Return the length ``r`` of the generators.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        return len(self._left[0])

    @property
    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def exact(self) -> bool:
        """Return whether the arithmetic is rational.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        return self._exact

    @property
    @_equation("EQ-LINALG-SEMISEP-001")
    def diagonal(self) -> _Vector:
        """Return the diagonal ``a``.

        References:
            [EQ-LINALG-SEMISEP-001].

        """
        return self._diagonal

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
        kind = "exact" if self._exact else "float"
        return f"SymmetricSemiseparable(size={self.size}, rank={self.rank}, {kind})"

    # -- entries -----------------------------------------------------------

    @_equation("EQ-LINALG-SEMISEP-001")
    @_source("REF-EIDELMAN-GOHBERG-1999", where=None, relation="background")
    def entry(self, row: int, column: int) -> Number:
        """Return one entry of the matrix from the generators.

        The cost grows with ``|row - column|``.

        Args:
            row: Row index.
            column: Column index.

        Raises:
            TypeError: If an index is not an integer.
            IndexError: If an index is outside the matrix.

        Equation:
            [EQ-LINALG-SEMISEP-001].

        References:
            [REF-EIDELMAN-GOHBERG-1999].

        """
        size = self.size
        for name, index in (("row", row), ("column", column)):
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(f"{name} must be an integer")
            if not 0 <= index < size:
                raise IndexError(f"{name} {index} is outside a matrix of order {size}")
        if row == column:
            return self._diagonal[row]
        high, low = (row, column) if row > column else (column, row)
        state: list[Number] = list(self._right[low])
        if self._transitions is not None:
            for k in range(low, high):
                state = _apply(self._transitions[k], state, self._exact)
        return _dot(self._left[high], state, self._exact)

    @_equation("EQ-LINALG-SEMISEP-001")
    @_source("REF-EIDELMAN-GOHBERG-1999", where=None, relation="background")
    @_scientific_method(
        "uncertis.symmetric_semiseparable.to_dense",
        operation="numerics.semiseparable.dense_expansion",
    )
    def to_dense(self) -> tuple[tuple[Number, ...], ...]:
        """Return all ``n^2`` entries as rows.

        The cost is ``O(n^2 r^2)``. The method exists for tests and small
        examples; no other method of the class calls it.

        Equation:
            [EQ-LINALG-SEMISEP-001].

        References:
            [REF-EIDELMAN-GOHBERG-1999].

        """
        size = self.size
        exact = self._exact
        zero: Number = Fraction(0) if exact else 0.0
        rows: list[list[Number]] = [[zero] * size for _ in range(size)]
        for column in range(size):
            rows[column][column] = self._diagonal[column]
            state: list[Number] = list(self._right[column])
            for row in range(column + 1, size):
                if self._transitions is not None:
                    state = _apply(self._transitions[row - 1], state, exact)
                value = _dot(self._left[row], state, exact)
                rows[row][column] = value
                rows[column][row] = value
        return tuple(tuple(row) for row in rows)

    # -- products ----------------------------------------------------------

    @_equation("EQ-LINALG-SEMISEP-002")
    @_source("REF-EIDELMAN-GOHBERG-1999", where=None, relation="background")
    @_scientific_method(
        "uncertis.symmetric_semiseparable.matvec",
        operation="numerics.semiseparable.matrix_vector_product",
    )
    def matvec(self, vector: Sequence[float | Fraction]) -> tuple[Number, ...]:
        """Return ``A x`` without forming ``A``.

        A forward sweep accumulates ``f_i = sum_(j<i) T_(i-1) ... T_j v_j
        x_j`` and adds ``u_i' f_i``; a backward sweep accumulates
        ``g_i = sum_(j>i) (T_(j-1) ... T_i)' u_j x_j`` and adds ``v_i' g_i``.

        Args:
            vector: ``x`` of length ``n``.

        Returns:
            The product.

        Raises:
            TypeError: If ``vector`` is not a sequence of real numbers.
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-LINALG-SEMISEP-002].

        References:
            [REF-EIDELMAN-GOHBERG-1999].

        """
        exact = self._exact
        size = self.size
        x = _vector(vector, size, exact, "vector")
        zero: Number = Fraction(0) if exact else 0.0
        lower: list[Number] = [zero] * size
        carry: list[Number] = [zero] * self.rank
        for index in range(size):
            lower[index] = _dot(self._left[index], carry, exact)
            if index < size - 1:
                carry = [
                    c + v * x[index]
                    for c, v in zip(carry, self._right[index], strict=True)
                ]
                if self._transitions is not None:
                    carry = _apply(self._transitions[index], carry, exact)
        upper: list[Number] = [zero] * size
        carry = [zero] * self.rank
        for index in range(size - 1, -1, -1):
            upper[index] = _dot(self._right[index], carry, exact)
            if index > 0:
                carry = [
                    c + u * x[index]
                    for c, u in zip(carry, self._left[index], strict=True)
                ]
                if self._transitions is not None:
                    carry = _apply_transpose(self._transitions[index - 1], carry, exact)
        return tuple(
            self._diagonal[i] * x[i] + lower[i] + upper[i] for i in range(size)
        )

    @_equation("EQ-LINALG-SEMISEP-002")
    @_source("REF-EIDELMAN-GOHBERG-1999", where=None, relation="background")
    def rmatvec(self, vector: Sequence[float | Fraction]) -> tuple[Number, ...]:
        """Return ``A' x``, which equals ``A x`` for this symmetric class.

        Equation:
            [EQ-LINALG-SEMISEP-002].

        References:
            [REF-EIDELMAN-GOHBERG-1999].

        """
        return self.matvec(vector)

    # -- factorization -----------------------------------------------------

    @_equation("EQ-LINALG-SEMISEP-003")
    @_source("REF-EIDELMAN-GOHBERG-1999", where=None, relation="background")
    @_source(
        "REF-FOREMAN-MACKEY-2017",
        where="arXiv:1703.09710, Section 5.1, Eq. (34)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived arXiv copy.",
    )
    @_scientific_method(
        "uncertis.symmetric_semiseparable.factor",
        operation="numerics.semiseparable.ldl_factorization",
    )
    def factor(self, *, require_positive_definite: bool = True) -> SemiseparableLDL:
        """Return the factorization ``A = L D L'`` in ``O(n r^2)`` operations.

        With ``S_0 = 0``, for ``j = 0, ..., n - 1``:
        ``D_j = a_j - u_j' S_j u_j``, ``w_j = (v_j - S_j u_j) / D_j`` and
        ``S_(j+1) = T_j (S_j + D_j w_j w_j') T_j'``.

        In floating point the difference ``a_j - u_j' S_j u_j`` carries a
        rounding error of up to ``(r^2 + 2) eps (|a_j| + sum_pq |u_p S_pq
        u_q|)`` even with ``S_j`` exact. A pivot not above that level is
        not known to be nonzero and is refused.

        Args:
            require_positive_definite: Refuse a pivot that is not positive.
                When false, only a zero pivot (exactly, or to the
                rounding level above) is refused.

        Returns:
            The factorization.

        Raises:
            ValueError: If a pivot is zero, is not above the rounding error
                of its evaluation, or is not positive while positive
                definiteness is required. The message names the pivot. The
                matrix is not modified to avoid it.

        Equation:
            [EQ-LINALG-SEMISEP-003].

        References:
            [REF-EIDELMAN-GOHBERG-1999],
            [REF-FOREMAN-MACKEY-2017, arXiv:1703.09710, Section 5.1, Eq. (34)].

        """
        exact = self._exact
        size = self.size
        rank = self.rank
        zero: Number = Fraction(0) if exact else 0.0
        schur: list[list[Number]] = [[zero] * rank for _ in range(rank)]
        pivots: list[Number] = []
        weights: list[_Vector] = []
        for index in range(size):
            left = self._left[index]
            image = [_dot(row, left, exact) for row in schur]
            subtracted = _dot(left, image, exact)
            pivot = self._diagonal[index] - subtracted
            if pivot == 0 or (not exact and not math.isfinite(cast(float, pivot))):
                raise ValueError(
                    f"pivot {index} is {pivot!r}: the leading principal "
                    f"submatrix of order {index + 1} is singular, so the "
                    "factorization without pivoting does not exist"
                )
            if not exact:
                scale = abs(cast(float, self._diagonal[index])) + math.fsum(
                    abs(cast(float, left[p] * schur[p][q] * left[q]))
                    for p in range(rank)
                    for q in range(rank)
                )
                level = (rank * rank + 2) * _EPSILON * scale
                if abs(cast(float, pivot)) <= level:
                    raise ValueError(
                        f"pivot {index} is {pivot!r}, not above the rounding "
                        f"error {level!r} of its evaluation: the leading "
                        f"principal submatrix of order {index + 1} is singular "
                        "to working precision. Nothing is added to the "
                        "diagonal"
                    )
            if require_positive_definite and not pivot > 0:
                raise ValueError(
                    f"pivot {index} is {pivot!r}: the matrix is not positive definite"
                )
            weight = tuple(
                (v - s) / pivot for v, s in zip(self._right[index], image, strict=True)
            )
            pivots.append(pivot)
            weights.append(weight)
            if index < size - 1:
                updated = [
                    [schur[p][q] + pivot * weight[p] * weight[q] for q in range(rank)]
                    for p in range(rank)
                ]
                if self._transitions is None:
                    schur = updated
                else:
                    transition = self._transitions[index]
                    half = [
                        [_dot(transition[p], column, exact) for p in range(rank)]
                        for column in (
                            [updated[k][q] for k in range(rank)] for q in range(rank)
                        )
                    ]
                    # half[q][p] = (T M)[p][q]; next = (T M) T'.
                    schur = [
                        [
                            _dot(
                                [half[k][p] for k in range(rank)],
                                transition[q],
                                exact,
                            )
                            for q in range(rank)
                        ]
                        for p in range(rank)
                    ]
        return SemiseparableLDL(
            pivots=tuple(pivots),
            weights=tuple(weights),
            left=self._left,
            transitions=self._transitions,
            exact=exact,
        )
