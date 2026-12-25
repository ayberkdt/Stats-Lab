"""Dependency-free dense linear algebra on immutable tuple matrices.

Every routine favors explicit failure over silent regularization: a matrix that
is not positive definite, singular, or misshapen raises instead of receiving
hidden jitter. Accumulations use :func:`math.fsum` to limit cancellation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence, Sized
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number, non_negative_real
from uncertis.core.validation import require_finite_real

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def as_vector(values: Iterable[object], *, name: str = "vector") -> Vector:
    """Materialize and validate a finite real vector.

    Args:
        values: Candidate components.
        name: Field name used in indexed error messages.

    Returns:
        Tuple of finite floats; may be empty.

    Raises:
        TypeError: If ``values`` is not iterable or a component is not real.
        ValueError: If a component is non-finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    try:
        materialized = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be iterable") from error
    return tuple(
        require_finite_real(value, name=f"{name}[{index}]")
        for index, value in enumerate(materialized)
    )


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Chapter 1",
    review="pending",
    relation="background",
    note=(
        "The book defines matrices but supplies no matching input"
        " materialization, finite-value or rectangular-shape validation"
        " algorithm."
    ),
)
def as_matrix(
    values: Iterable[Iterable[object]],
    *,
    name: str = "matrix",
    square: bool = False,
) -> Matrix:
    """Materialize and validate a non-empty rectangular finite matrix.

    Args:
        values: Iterable of rows.
        name: Field name used in error messages.
        square: Require equal row and column counts when true.

    Returns:
        Tuple of equally long finite float rows.

    Raises:
        TypeError: If rows or entries have invalid types.
        ValueError: If the matrix is empty, ragged, non-finite, or not square
            when ``square`` is requested.

    References:
        [REF-GOLUB-VANLOAN-2013, Chapter 1]. No equation is evaluated.

    """
    try:
        raw_rows = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of rows") from error
    rows = tuple(
        as_vector(row, name=f"{name}[{index}]") for index, row in enumerate(raw_rows)
    )
    if not rows or not rows[0]:
        raise ValueError(f"{name} must be non-empty")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{name} must be rectangular")
    if square and len(rows) != len(rows[0]):
        raise ValueError(f"{name} must be square")
    return rows


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, p. 159",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the underlying symmetry identity. Averaging entries and "
        "rejecting large asymmetry are library procedures."
    ),
)
@_scientific_method("uncertis.symmetrize", operation="numerics.matrix.symmetric_part")
def symmetrize(
    values: Iterable[Iterable[object]],
    *,
    name: str = "matrix",
    relative_tolerance: float = 1e-12,
) -> Matrix:
    """Validate approximate symmetry and return the averaged symmetric matrix.

    Args:
        values: Square finite matrix.
        name: Field name used in error messages.
        relative_tolerance: Allowed mirror mismatch ``|a_ij - a_ji|`` as a
            fraction of the largest entry magnitude, so the decision does not
            depend on the scale of the matrix; exactly mirrored (for example
            zero) pairs always pass.

    Returns:
        ``(A + A') / 2`` after confirming ``A`` is symmetric to tolerance.

    Raises:
        ValueError: If the matrix is not square or not symmetric.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No equation is evaluated.

    """
    known_number(relative_tolerance, "relative_tolerance")
    matrix = as_matrix(values, name=name, square=True)
    tolerance = relative_tolerance * max(abs(value) for row in matrix for value in row)
    rows: list[Vector] = []
    for row_index, row in enumerate(matrix):
        result: list[float] = []
        for column_index, value in enumerate(row):
            mirror = matrix[column_index][row_index]
            if abs(value - mirror) > tolerance:
                raise ValueError(f"{name} must be symmetric")
            result.append(0.5 * (value + mirror))
        rows.append(tuple(result))
    return tuple(rows)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 2.1, p. 64",
    review="locator_checked",
    relation="background",
    note=(
        "Uses columns of the identity as coordinate vectors. Matrix allocation "
        "and size validation are local."
    ),
)
def identity(size: int) -> Matrix:
    """Return the ``size`` by ``size`` identity matrix.

    Args:
        size: Positive dimension.

    Returns:
        Identity matrix.

    Raises:
        ValueError: If ``size`` is not positive.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.1, p. 64]. No equation is evaluated.

    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    return tuple(
        tuple(1.0 if row == column else 0.0 for column in range(size))
        for row in range(size)
    )


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, pp. 2-13",
    review="locator_checked",
    relation="background",
    note=(
        "Uses interchange of row and column indices for transposition. The "
        "rectangular materialization is local."
    ),
)
def transpose(matrix: Matrix) -> Matrix:
    """Return the transpose of a rectangular matrix.

    Args:
        matrix: Rectangular matrix.

    Returns:
        Matrix with rows and columns exchanged.

    References:
        [REF-GOLUB-VANLOAN-2013, Chapter 1]. No equation is evaluated.

    """
    return tuple(zip(*matrix, strict=True))


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.1, Algorithm 1.1.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Euclidean sum of coordinate products. The implementation's "
        "compensated accumulator is separate."
    ),
)
@_scientific_method("uncertis.dot", operation="numerics.vector.inner_product")
def dot(left: Vector, right: Vector) -> float:
    """Return the compensated Euclidean inner product.

    Args:
        left: Finite vector.
        right: Finite vector of equal length.

    Returns:
        ``sum_i left_i right_i``. When a product or a partial sum leaves the
        double range (``math.fsum`` then raises or returns an infinity) the
        sum is evaluated again on terms scaled by an exact power of two: the
        result is the correctly rounded sum of the products, each rounded as
        ``left_i * right_i`` would be with an unbounded exponent range, with
        terms below ``2**-2000`` times the largest one possibly rounded to a
        subnormal or dropped. An inner product that exceeds the double range
        is returned as ``inf`` or ``-inf``, not raised; one that is
        representable is returned as a finite number even when a single
        product is not.

    Raises:
        ValueError: If lengths differ.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(left) != len(right):
        raise ValueError("vectors must have equal length")
    try:
        total = math.fsum(map(mul, left, right))
    except (OverflowError, ValueError):
        return _scaled_dot(left, right)
    if math.isinf(total):
        return _scaled_dot(left, right)
    return total


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _scaled_dot(left: Vector, right: Vector) -> float:
    """Return the inner product of finite vectors whose terms overflow.

    Each product is formed from the mantissas (``math.frexp``), which rounds
    it as the ordinary product would round, and its exponent is lowered by a
    common shift so that the largest term is below ``2**(1000 - b)`` for a
    sum of fewer than ``2**b`` terms. The scaled terms are summed exactly by
    ``math.fsum``, which cannot overflow, and the sum is multiplied back by
    powers of two with ordinary float multiplication, which yields an
    infinity when the inner product is not representable.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    terms: list[tuple[float, int]] = []
    for a, b in zip(left, right, strict=True):
        if a != 0.0 and b != 0.0:
            ma, ea = math.frexp(a)
            mb, eb = math.frexp(b)
            terms.append((ma * mb, ea + eb))
    if not terms:
        return 0.0
    shift = max(e for _, e in terms) - 1000 + len(terms).bit_length()
    total = math.fsum(math.ldexp(m, e - shift) for m, e in terms)
    while shift > 0:
        step = min(shift, 600)
        total *= 2.0**step
        shift -= step
    return total


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 2.2, pp. 68-71",
    review="locator_checked",
    relation="background",
    note=(
        "Defines the Euclidean norm. The code's scaling or standard library "
        "call determines intermediate-overflow behavior."
    ),
)
@_scientific_method("uncertis.norm", operation="numerics.vector.euclidean_norm")
def norm(vector: Vector) -> float:
    """Return the Euclidean norm without intermediate overflow.

    Args:
        vector: Finite vector.

    Returns:
        ``||vector||_2``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No named equation is needed.

    """
    return math.hypot(*vector)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, Algorithms 1.1.3-1.1.4",
    review="equation_read",
    relation="background",
    note="Gives dot-product and scaled-column-add matrix-vector formulations.",
)
@_scientific_method("uncertis.matvec", operation="numerics.matrix.multiply")
def matvec(matrix: Matrix, vector: Vector) -> Vector:
    """Multiply a matrix by a compatible vector.

    Args:
        matrix: Rectangular matrix with ``n`` columns.
        vector: Vector of length ``n``.

    Returns:
        Product ``A x``.

    Raises:
        ValueError: If dimensions disagree.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return tuple(dot(row, vector) for row in matrix)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, pp. 2-13",
    review="equation_read",
    relation="background",
    note=(
        "Gives matrix-multiplication formulas and loop arrangements for a "
        "compatible pair."
    ),
)
@_scientific_method("uncertis.matmul", operation="numerics.matrix.multiply")
def matmul(left: Matrix, right: Matrix) -> Matrix:
    """Multiply two compatible matrices.

    Args:
        left: Matrix with ``k`` columns.
        right: Matrix with ``k`` rows.

    Returns:
        Product ``A B``.

    Raises:
        ValueError: If inner dimensions disagree.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(left[0]) != len(right):
        raise ValueError("inner matrix dimensions must agree")
    columns = transpose(right)
    return tuple(tuple(dot(row, column) for column in columns) for row in left)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, pp. 2-13",
    review="equation_read",
    relation="background",
    note=(
        "Defines the outer product as pairwise products, and uses it to express "
        "matrix multiplication."
    ),
)
def outer(left: Vector, right: Vector) -> Matrix:
    """Return the outer product ``x y'``.

    Args:
        left: Column factor.
        right: Row factor.

    Returns:
        Rank-one matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return tuple(tuple(a * b for b in right) for a in left)


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.1, Algorithm 1.1.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the scaled-add vector primitive. The function applies it "
        "entrywise over equal-shaped matrices."
    ),
)
def add(left: Matrix, right: Matrix, *, scale: float = 1.0) -> Matrix:
    """Return ``left + scale * right`` for equally shaped matrices.

    Args:
        left: Base matrix.
        right: Matrix with the same shape.
        scale: Finite multiplier applied to ``right``.

    Returns:
        Entrywise combination.

    Raises:
        ValueError: If shapes disagree.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(left) != len(right) or any(
        len(a) != len(b) for a, b in zip(left, right, strict=True)
    ):
        raise ValueError("matrix shapes must agree")
    return tuple(
        tuple(a + scale * b for a, b in zip(row_a, row_b, strict=True))
        for row_a, row_b in zip(left, right, strict=True)
    )


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, pp. 2-13",
    review="locator_checked",
    relation="background",
    note=(
        "Uses scalar multiplication of entries in basic matrix and vector "
        "arithmetic."
    ),
)
def scale_matrix(matrix: Matrix, factor: float) -> Matrix:
    """Multiply every matrix entry by a finite scalar.

    Args:
        matrix: Rectangular matrix.
        factor: Finite multiplier.

    Returns:
        Scaled matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return tuple(tuple(factor * value for value in row) for row in matrix)


@_equation("EQ-LINALG-007")
@_source("REF-BISHOP-2006", where="Section 3.3", relation="background")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1, pp. 2-13",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the products used in the congruence. Propagating statistical "
        "covariances is a separate result."
    ),
)
@_scientific_method(
    "uncertis.sandwich", operation="numerics.linalg.covariance_congruence"
)
def sandwich(design: Matrix, covariance: Matrix) -> Matrix:
    """Return the congruence ``H S H'`` used for linear covariance propagation.

    Args:
        design: ``m`` by ``n`` linear map.
        covariance: ``n`` by ``n`` symmetric matrix.

    Returns:
        Symmetrized ``m`` by ``m`` matrix ``H S H'``.

    Equation:
        [EQ-LINALG-007].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1], [REF-BISHOP-2006, Section 3.3].

    """
    product = matmul(matmul(design, covariance), transpose(design))
    size = len(product)
    return tuple(
        tuple(0.5 * (product[i][j] + product[j][i]) for j in range(size))
        for i in range(size)
    )


SYMMETRY_NONFINITE_MESSAGE = (
    "matrix must have only finite entries to be checked for symmetry"
)
"""Message of the refusal of a non-finite entry by the symmetry check."""

SYMMETRY_ASYMMETRIC_MESSAGE = (
    "matrix is not symmetric: some |a_ij - a_ji| exceeds symmetry_tolerance * max|a|"
)
"""Message of the refusal of an asymmetric matrix (same on every backend)."""


@_equation("EQ-LINALG-FACT-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, p. 159",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the symmetry identity that motivates checking paired entries. "
        "The floating tolerance policy is local."
    ),
)
def check_symmetric(matrix: Matrix, tolerance: float) -> None:
    """Refuse a matrix whose mirror entries differ by more than a tolerance.

    The test is ``|a_ij - a_ji| <= tolerance * max|a|`` for every pair, with
    ``max|a|`` the largest magnitude over all entries, the diagonal included
    [EQ-LINALG-FACT-002]. A matrix with a NaN or infinite entry is refused
    first, with its own message, before asymmetry is measured. The routine only
    reads the matrix.

    Args:
        matrix: Square matrix as a sequence of row sequences.
        tolerance: Finite ``tol >= 0``; ``0`` demands exact symmetry.

    Raises:
        TypeError: If ``tolerance`` is not a real number.
        ValueError: If ``tolerance`` is negative or non-finite, the matrix is
            not square, has a non-finite entry, or some pair differs by more
            than the allowance.

    Equation:
        [EQ-LINALG-FACT-002].

    References:
        [EQ-LINALG-FACT-002], [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    bound = require_finite_real(tolerance, name="symmetry_tolerance")
    if bound < 0.0:
        raise ValueError("symmetry_tolerance must be non-negative")
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError("matrix must be square")
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError(SYMMETRY_NONFINITE_MESSAGE)
    largest = max((abs(value) for row in matrix for value in row), default=0.0)
    limit = bound * largest
    for row in range(size):
        values = matrix[row]
        for column in range(row):
            if not abs(values[column] - matrix[column][row]) <= limit:
                raise ValueError(SYMMETRY_ASYMMETRIC_MESSAGE)


@dataclass(frozen=True, slots=True)
class ScaledResidual:
    """Normwise backward error of a computed solution, with its ingredients.

    Attributes:
        norm: The declared norm family, ``"inf"``, ``"1"`` or ``"fro"``.
        residual_norm: ``||b - A x||`` in the vector norm.
        matrix_norm: ``||A||`` in the matrix norm of the same family.
        solution_norm: ``||x||`` in the vector norm.
        rhs_norm: ``||b||`` in the vector norm.
        backward_error: ``||b - A x|| / (||A|| ||x|| + ||b||)``
            [EQ-LINALG-FACT-001].

    References:
        [EQ-LINALG-FACT-001].

    """

    norm: str
    residual_norm: float
    matrix_norm: float
    solution_norm: float
    rhs_norm: float
    backward_error: float


_RESIDUAL_NORMS = ("inf", "1", "fro")


@_equation("EQ-LINALG-FACT-001")
def _vector_norm(values: Vector, kind: str) -> float:
    """Return the vector norm ``kind`` (``"inf"``, ``"1"`` or Euclidean).

    References:
        [EQ-LINALG-FACT-001]. No further equation is evaluated.

    """
    if kind == "inf":
        return max((abs(value) for value in values), default=0.0)
    if kind == "1":
        return math.fsum(abs(value) for value in values)
    return math.hypot(*values)


@_equation("EQ-LINALG-FACT-001")
def _matrix_norm(matrix: Matrix, kind: str) -> float:
    """Return the matrix norm compatible with the vector norm ``kind``.

    ``"inf"`` is the largest absolute row sum, ``"1"`` the largest absolute
    column sum and ``"fro"`` the Frobenius norm (compatible with the
    Euclidean vector norm).

    References:
        [EQ-LINALG-FACT-001]. No further equation is evaluated.

    """
    if kind == "inf":
        return max(math.fsum(abs(value) for value in row) for row in matrix)
    if kind == "1":
        return max(
            math.fsum(abs(value) for value in column)
            for column in zip(*matrix, strict=True)
        )
    return math.hypot(*(value for row in matrix for value in row))


@_equation("EQ-LINALG-FACT-001")
@_scientific_method(
    "uncertis.scaled_residual", operation="numerics.linear_system.backward_error"
)
def scaled_residual(
    matrix: Matrix,
    solution: Vector,
    right_hand_side: Vector,
    *,
    jitter: float = 0.0,
    norm: str = "inf",
) -> ScaledResidual:
    """Return the normwise backward error of ``x`` for ``(A + delta I) x = b``.

    The value is ``eta = ||b - A x|| / (||A|| ||x|| + ||b||)`` with all
    norms in the declared family: ``"inf"`` (vector maximum, matrix row
    sum, the default), ``"1"`` (vector sum, matrix column sum) or ``"fro"``
    (Euclidean vector norm, Frobenius matrix norm). Classically it is the
    relative size of the smallest perturbation of ``A`` and ``b`` for which
    ``x`` is exact (stated, not re-derived here) [EQ-LINALG-FACT-001]. The
    residual is evaluated in binary64 with an exactly rounded sum of rounded
    products, so it resolves ``eta`` only down
    to about the unit roundoff ``2^-53``; a smaller value is at the noise
    floor of the evaluation, not a certified zero. The denominator vanishes
    only when ``A x = b = 0``, and the value is then ``0.0``.

    Args:
        matrix: Square matrix ``A`` (every entry is read; the lower-triangle
            convention of the Cholesky routines does not apply here).
        solution: Computed solution ``x``.
        right_hand_side: Right-hand side ``b``.
        jitter: The explicit diagonal shift ``delta >= 0`` that was added
            before factorizing; ``A + delta I`` is then the matrix measured.
        norm: ``"inf"``, ``"1"`` or ``"fro"``.

    Returns:
        A :class:`ScaledResidual` holding ``eta`` and the four norms.

    Raises:
        TypeError: If an entry is not a real number.
        ValueError: If the shapes disagree, an entry is non-finite, the shift
            is negative, or ``norm`` is not one of the three families.

    Equation:
        [EQ-LINALG-FACT-001].

    References:
        [EQ-LINALG-FACT-001].

    """
    if norm not in _RESIDUAL_NORMS:
        raise ValueError(f"norm must be one of {_RESIDUAL_NORMS}")
    shift = require_finite_real(jitter, name="jitter")
    if shift < 0.0:
        raise ValueError("jitter must be non-negative")
    checked = as_matrix(matrix, name="matrix", square=True)
    size = len(checked)
    x = as_vector(solution, name="solution")
    b = as_vector(right_hand_side, name="right_hand_side")
    if len(x) != size or len(b) != size:
        raise ValueError("solution and right-hand side must match the matrix")
    if shift:
        checked = tuple(
            tuple(
                value + shift if row == column else value
                for column, value in enumerate(values)
            )
            for row, values in enumerate(checked)
        )
    residual = tuple(
        math.fsum([target, *(-a * c for a, c in zip(values, x, strict=True))])
        for target, values in zip(b, checked, strict=True)
    )
    residual_norm = _vector_norm(residual, norm)
    matrix_norm = _matrix_norm(checked, norm)
    solution_norm = _vector_norm(x, norm)
    rhs_norm = _vector_norm(b, norm)
    denominator = matrix_norm * solution_norm + rhs_norm
    # A zero denominator forces A x = b = 0, hence a zero residual.
    error = residual_norm / denominator if denominator > 0.0 else 0.0
    return ScaledResidual(
        norm, residual_norm, matrix_norm, solution_norm, rhs_norm, error
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def _require_square_rows(matrix: Matrix, size: int, name: str) -> None:
    """Refuse a matrix with a row whose length differs from the row count.

    Only the row lengths are read (``O(n)``); entries are not inspected.

    Args:
        matrix: Candidate square matrix as a sequence of row sequences.
        size: Number of rows of ``matrix``.
        name: Argument name used in the message.

    Raises:
        ValueError: If some row does not have ``size`` entries.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No equation is evaluated.

    """
    for row in matrix:
        if len(row) != size:
            raise ValueError(f"{name} must be square")


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _require_vector_length(vector: Sized, size: int, name: str) -> None:
    """Refuse a right-hand side whose length differs from the system size.

    Args:
        vector: Right-hand side.
        size: Order of the system.
        name: Argument name used in the message.

    Raises:
        ValueError: If ``len(vector) != size``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    if len(vector) != size:
        raise ValueError(f"{name} must have length {size}")


@_equation("EQ-LINALG-001")
@_equation("EQ-LINALG-FACT-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7",
    review="equation_read",
    relation="background",
    note=(
        "Gives the lower triangular factorization of a symmetric positive "
        "definite matrix."
    ),
)
@_scientific_method(
    "uncertis.dense.cholesky", operation="numerics.linalg.cholesky_factor"
)
def cholesky(matrix: Matrix, *, symmetry_tolerance: float | None = None) -> Matrix:
    """Return the lower Cholesky factor of a positive-definite matrix.

    Only the lower triangle is read. By default the upper triangle is
    ignored without a check, so an asymmetric input is factorized as if it
    were the symmetric matrix built from its lower triangle; pass
    ``symmetry_tolerance`` to refuse such an input instead.

    Args:
        matrix: Finite symmetric square matrix.
        symmetry_tolerance: ``None`` (default) keeps the lower-triangle
            behaviour. A finite value ``tol >= 0`` raises ``ValueError``
            before factorizing when some ``|a_ij - a_ji|`` exceeds
            ``tol * max|a|`` [EQ-LINALG-FACT-002].

    Returns:
        Lower triangular ``L`` with positive diagonal and ``A = L L'``.

    Raises:
        ValueError: If the matrix is not square, is not positive definite, or
            is asymmetric beyond a requested ``symmetry_tolerance``.

    Equation:
        [EQ-LINALG-001], [EQ-LINALG-FACT-002].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    size = len(matrix)
    _require_square_rows(matrix, size, "matrix")
    if symmetry_tolerance is not None:
        check_symmetric(matrix, symmetry_tolerance)
    # Row ``r`` of the factor is built as a list of its ``r + 1`` leading
    # entries; ``map`` stops at the shorter operand, so each inner product
    # runs over exactly the ``column`` entries computed so far.
    rows: list[list[float]] = []
    for row in range(size):
        source = matrix[row]
        current: list[float] = []
        for column in range(row):
            other = rows[column]
            remainder = source[column] - math.fsum(map(mul, current, other))
            current.append(remainder / other[column])
        remainder = source[row] - math.fsum(map(mul, current, current))
        if remainder <= 0.0 or not math.isfinite(remainder):
            raise ValueError("matrix must be positive definite")
        current.append(math.sqrt(remainder))
        rows.append(current)
    return tuple(
        tuple(current) + (0.0,) * (size - index - 1)
        for index, current in enumerate(rows)
    )


@_equation("EQ-LINALG-001")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2.8, Theorem 4.2.8, pp. 167-169",
    review="locator_checked",
    relation="background",
    note=(
        "Gives positive-semidefinite zero-pivot structure. The book treats "
        "symmetric pivoting and does not establish the library's tolerance "
        "handling."
    ),
)
@_scientific_method(
    "uncertis.cholesky_semidefinite",
    operation="numerics.linalg.semidefinite_square_root",
)
def cholesky_semidefinite(matrix: Matrix, *, tolerance: float = 1e-12) -> Matrix:
    """Return a lower square root of a positive-semidefinite matrix.

    The floors are relative to the largest entry magnitude ``m``: a factor
    pivot not above ``tolerance * sqrt(m)`` is treated as an exact zero (the
    factor scales like the square root of the matrix), and a remainder more
    negative than ``-tolerance * m`` is rejected. A matrix scaled by a power
    of four therefore gives the factor scaled by the matching power of two
    exactly, and the all-zero matrix gives the zero factor.

    Args:
        matrix: Finite symmetric square matrix.
        tolerance: Relative pivot tolerance.

    Returns:
        Lower triangular ``L`` with ``A = L L'`` to rounding.

    Raises:
        ValueError: If the matrix is not square, has a non-finite entry, or is
            not positive semidefinite.

    Equation:
        [EQ-LINALG-001].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    non_negative_real(tolerance, "tolerance")
    size = len(matrix)
    _require_square_rows(matrix, size, "matrix")
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError("matrix must be finite")
    largest = max(max(abs(value) for value in row) for row in matrix)
    if largest == 0.0:
        return tuple((0.0,) * size for _ in range(size))
    threshold = tolerance * largest
    # Factor entries scale like the square root of the matrix entries, so the
    # floor on a factor pivot is ``tolerance * sqrt(largest)``.
    pivot_floor = tolerance * math.sqrt(largest)
    rows: list[list[float]] = []
    for row in range(size):
        source = matrix[row]
        current: list[float] = []
        for column in range(row):
            other = rows[column]
            remainder = source[column] - math.fsum(map(mul, current, other))
            if other[column] > pivot_floor:
                current.append(remainder / other[column])
            elif abs(remainder) > threshold:
                raise ValueError("matrix must be positive semidefinite")
            else:
                current.append(0.0)
        remainder = source[row] - math.fsum(map(mul, current, current))
        if remainder < -threshold:
            raise ValueError("matrix must be positive semidefinite")
        current.append(math.sqrt(max(0.0, remainder)))
        rows.append(current)
    return tuple(
        tuple(current) + (0.0,) * (size - index - 1)
        for index, current in enumerate(rows)
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _product_sum(coefficients: Sequence[float], values: Sequence[float]) -> float:
    """Return the exactly rounded sum of ``c_j v_j`` for a triangular solve.

    A finite sum of the products is returned as ``math.fsum`` gives it. When
    that sum is not finite or cannot be formed, the row is evaluated term by
    term (see ``_product_sum_at_the_range_edge``), so that a row of finite
    coefficients never raises.

    Args:
        coefficients: Matrix entries of one row; entries beyond the length of
            ``values`` are ignored.
        values: Components of the solution already found.

    Returns:
        The sum of the products, an infinity, or ``nan``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    try:
        total = math.fsum(map(mul, coefficients, values))
    except (OverflowError, ValueError):
        total = math.nan
    if math.isfinite(total):
        return total
    return _product_sum_at_the_range_edge(coefficients, values)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _product_sum_at_the_range_edge(
    coefficients: Sequence[float], values: Sequence[float]
) -> float:
    """Return ``sum_j c_j v_j`` when components or products left the double range.

    Three rules, in this order. A coefficient that is exactly zero
    contributes exactly zero: a component that overflowed to an infinity has
    a finite true value, and ``0 * v_j`` is ``0``, not the ``nan`` of
    ``0.0 * inf``. A component that is an infinity contributes an infinity of
    the sign of ``c_j v_j``; terms of both signs leave the sum without a
    stated value (``nan``), as does a component that is ``nan``. The
    remaining terms are finite and are summed by ``dot``, which scales
    products and partial sums beyond the range and returns an infinity only
    when their sum is not representable.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    finite_coefficients: list[float] = []
    finite_values: list[float] = []
    up = down = False
    for c, v in zip(coefficients, values, strict=False):
        if c == 0.0:
            continue
        if math.isfinite(c) and math.isfinite(v):
            finite_coefficients.append(c)
            finite_values.append(v)
            continue
        product = c * v
        if product != product:
            return math.nan
        if product > 0.0:
            up = True
        else:
            down = True
    if up and down:
        return math.nan
    if up:
        return math.inf
    if down:
        return -math.inf
    return dot(tuple(finite_coefficients), tuple(finite_values))


@_equation("EQ-LINALG-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 3.1, Algorithm 3.1.1",
    review="equation_read",
    relation="background",
    note="Gives row-oriented forward substitution for a lower triangular system.",
)
@_scientific_method(
    "uncertis.dense.solve_lower", operation="numerics.linalg.triangular_solve"
)
def solve_lower(lower: Matrix, right_hand_side: Vector) -> Vector:
    """Solve ``L x = b`` by forward substitution.

    Args:
        lower: Non-singular lower-triangular matrix.
        right_hand_side: Vector of matching length.

    Returns:
        Solution vector. A component beyond the double range is an infinity
        of its sign; it does not disturb a row whose coefficient for it is
        exactly zero, and a row that needs the difference of two such
        components gives ``nan``. Products and partial sums beyond the range
        are scaled, so finite input never raises an overflow error.

    Raises:
        ValueError: If the right-hand side does not have one entry per row
            of the matrix, or a diagonal entry is zero.

    Equation:
        [EQ-LINALG-002].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1].

    """
    size = len(lower)
    _require_vector_length(right_hand_side, size, "right_hand_side")
    solution: list[float] = []
    for row, target in enumerate(right_hand_side):
        lower_row = lower[row]
        pivot = lower_row[row]
        if pivot == 0.0:
            raise ValueError("triangular matrix is singular")
        # ``solution`` holds exactly ``row`` entries and ``lower_row`` at least
        # ``row + 1``, so ``map`` pairs ``lower[row][:row]`` with ``solution``.
        residual = target - _product_sum(lower_row, solution)
        solution.append(residual / pivot)
    return tuple(solution)


@_equation("EQ-LINALG-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 3.1, Algorithm 3.1.2",
    review="equation_read",
    relation="background",
    note="Gives row-oriented back substitution for an upper triangular system.",
)
@_scientific_method(
    "uncertis.dense.solve_upper", operation="numerics.linalg.triangular_solve"
)
def solve_upper(upper: Matrix, right_hand_side: Vector) -> Vector:
    """Solve ``U x = b`` by back substitution.

    Args:
        upper: Non-singular upper-triangular matrix.
        right_hand_side: Vector of matching length.

    Returns:
        Solution vector. A component beyond the double range is an infinity
        of its sign; it does not disturb a row whose coefficient for it is
        exactly zero, and a row that needs the difference of two such
        components gives ``nan``. Products and partial sums beyond the range
        are scaled, so finite input never raises an overflow error.

    Raises:
        ValueError: If the right-hand side does not have one entry per row
            of the matrix, or a diagonal entry is zero.

    Equation:
        [EQ-LINALG-003].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1].

    """
    size = len(upper)
    _require_vector_length(right_hand_side, size, "right_hand_side")
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        upper_row = upper[row]
        pivot = upper_row[row]
        if pivot == 0.0:
            raise ValueError("triangular matrix is singular")
        tail = upper_row[row + 1 : size]
        if len(tail) != size - row - 1:
            # A short row: reproduce the reference IndexError exactly.
            residual = right_hand_side[row] - math.fsum(
                upper[row][column] * solution[column] for column in range(row + 1, size)
            )
        else:
            residual = right_hand_side[row] - _product_sum(tail, solution[row + 1 :])
        solution[row] = residual / pivot
    return tuple(solution)


@_equation("EQ-LINALG-002")
@_equation("EQ-LINALG-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7; Section 3.1, Algorithms 3.1.1-3.1.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives factorization and substitution steps for solving via the lower "
        "factor and its transpose."
    ),
)
@_scientific_method("uncertis.cholesky_solve", operation="numerics.linear_system.solve")
def cholesky_solve(lower: Matrix, right_hand_side: Vector) -> Vector:
    """Solve ``L L' x = b`` from a precomputed Cholesky factor.

    Args:
        lower: Lower Cholesky factor.
        right_hand_side: Vector of matching length.

    Returns:
        Solution vector.

    Equation:
        [EQ-LINALG-002], [EQ-LINALG-003].

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

    """
    return solve_upper(transpose(lower), solve_lower(lower, right_hand_side))


@_equation("EQ-LINALG-001")
@_equation("EQ-LINALG-002")
@_equation("EQ-LINALG-003")
@_equation("EQ-LINALG-FACT-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7; Section 3.1, Algorithms 3.1.1-3.1.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives the positive-definite factorization and its two triangular "
        "solves."
    ),
)
@_scientific_method("uncertis.solve_spd", operation="numerics.linear_system.solve")
def solve_spd(
    matrix: Matrix,
    right_hand_side: Vector,
    *,
    symmetry_tolerance: float | None = None,
) -> Vector:
    """Solve a symmetric positive-definite system through Cholesky factors.

    Args:
        matrix: Symmetric positive-definite matrix (lower triangle read).
        right_hand_side: Vector of matching length.
        symmetry_tolerance: As in :func:`cholesky`; ``None`` (default) does
            not check symmetry.

    Returns:
        Solution of ``A x = b``.

    Raises:
        ValueError: If the matrix is not positive definite, or is
            asymmetric beyond a requested ``symmetry_tolerance``.

    Equation:
        [EQ-LINALG-001], [EQ-LINALG-002], [EQ-LINALG-003], [EQ-LINALG-FACT-002].

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

    """
    return cholesky_solve(
        cholesky(matrix, symmetry_tolerance=symmetry_tolerance), right_hand_side
    )


@_equation("EQ-LINALG-001")
@_equation("EQ-LINALG-002")
@_equation("EQ-LINALG-003")
@_equation("EQ-LINALG-011")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7; Section 3.1, Algorithms 3.1.1-3.1.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the factors and triangular inverse applications to the "
        "identity's columns."
    ),
)
@_scientific_method("uncertis.inverse_spd", operation="numerics.linear_system.invert")
def inverse_spd(matrix: Matrix) -> Matrix:
    """Invert a symmetric positive-definite matrix by Cholesky solves.

    Args:
        matrix: Symmetric positive-definite matrix.

    Returns:
        Symmetrized inverse matrix.

    Raises:
        ValueError: If the matrix is not positive definite.

    Equation:
        [EQ-LINALG-001], [EQ-LINALG-002], [EQ-LINALG-003], [EQ-LINALG-011].

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

    """
    return _inverse_from_cholesky(cholesky(matrix))


@_equation("EQ-LINALG-002")
@_equation("EQ-LINALG-003")
@_equation("EQ-LINALG-011")
@_source("REF-GOLUB-VANLOAN-2013", where="Sections 3.1 and 4.2", relation="background")
def _inverse_from_cholesky(lower: Matrix) -> Matrix:
    """Return ``(L L')^-1`` from a lower Cholesky factor by unit-vector solves.

    Column ``j`` of the inverse solves ``L L' x = e_j``; the result is
    symmetrized to remove rounding asymmetry. :func:`inverse_spd` is this
    function applied to ``cholesky(A)``.

    Args:
        lower: Lower Cholesky factor with a positive diagonal.

    Returns:
        Symmetrized inverse of ``L L'``.

    Equation:
        [EQ-LINALG-002], [EQ-LINALG-003], [EQ-LINALG-011].

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

    """
    size = len(lower)
    if not _unit_solve_is_sparse_exact(lower):
        return _inverse_from_cholesky_reference(lower)
    upper = transpose(lower)
    columns: list[Vector] = []
    for j in range(size):
        # Forward substitution for ``e_j``: every entry before ``j`` is an
        # exact zero and the zero products drop out of the exactly rounded sum,
        # so only the entries from ``j`` on are formed.
        forward = [1.0 / lower[j][j]]
        for i in range(j + 1, size):
            lower_row = lower[i]
            residual = 0.0 - math.fsum(map(mul, lower_row[j:i], forward))
            forward.append(residual / lower_row[i])
        columns.append(solve_upper(upper, (0.0,) * j + tuple(forward)))
    return tuple(
        tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(size))
        for i in range(size)
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _unit_solve_is_sparse_exact(lower: Matrix) -> bool:
    """Return whether unit-vector forward solves may skip their leading zeros.

    The skip is exact for a square factor with finite entries and a strictly
    positive diagonal (zero products are then exact signed zeros and the
    quotient of a zero by a positive pivot is ``+0.0``); any other input is
    sent to the reference loop.

    Args:
        lower: Candidate lower Cholesky factor.

    Returns:
        ``True`` when the structure-exploiting loop reproduces the reference
        bit for bit.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No equation is evaluated.

    """
    size = len(lower)
    for index, row in enumerate(lower):
        if len(row) != size or not row[index] > 0.0:
            return False
        if not all(map(math.isfinite, row)):
            return False
    return True


@_equation("EQ-LINALG-002")
@_equation("EQ-LINALG-003")
@_equation("EQ-LINALG-011")
@_source("REF-GOLUB-VANLOAN-2013", where="Sections 3.1 and 4.2", relation="background")
def _inverse_from_cholesky_reference(lower: Matrix) -> Matrix:
    """Return ``(L L')^-1`` by one full forward/back solve per unit vector.

    The straightforward loop used for factors that fail the structural
    guard of :func:`_unit_solve_is_sparse_exact`.

    Args:
        lower: Lower Cholesky factor.

    Returns:
        Symmetrized inverse of ``L L'``.

    Equation:
        [EQ-LINALG-002], [EQ-LINALG-003], [EQ-LINALG-011].

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 4.2].

    """
    size = len(lower)
    columns = tuple(
        cholesky_solve(lower, tuple(1.0 if row == j else 0.0 for row in range(size)))
        for j in range(size)
    )
    return tuple(
        tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(size))
        for i in range(size)
    )


@_equation("EQ-LINALG-006")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Cholesky factor whose positive diagonal contributes twice "
        "its log sum to the log determinant."
    ),
)
@_scientific_method(
    "uncertis.dense.log_det_spd", operation="numerics.linalg.log_determinant_spd"
)
def log_det_spd(matrix: Matrix) -> float:
    """Return ``log det A`` for a symmetric positive-definite matrix.

    Args:
        matrix: Symmetric positive-definite matrix.

    Returns:
        Natural log-determinant ``2 sum log L_ii``.

    Raises:
        ValueError: If the matrix is not positive definite.

    Equation:
        [EQ-LINALG-006].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    lower = cholesky(matrix)
    return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))


@_equation("EQ-LINALG-004")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 3.4, Algorithm 3.4.1; Section 3.1, Algorithms 3.1.1-3.1.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives Gaussian elimination with partial pivoting and the follow-up "
        "triangular solves."
    ),
)
@_scientific_method("uncertis.lu_solve", operation="numerics.linear_system.solve")
def lu_solve(matrix: Matrix, right_hand_side: Vector) -> Vector:
    """Solve a general square system by Gaussian elimination with pivoting.

    Args:
        matrix: Square finite matrix.
        right_hand_side: Vector of matching length.

    Returns:
        Solution of ``A x = b``.

    Raises:
        ValueError: If shapes disagree or the matrix is numerically singular,
            that is, if a pivot is at most ``1e-14 max|A_ij|`` in magnitude
            (a zero matrix is always singular). The threshold is relative to
            the largest entry, so multiplying the matrix by any positive
            constant does not change which systems are refused; a matrix
            whose rows are scaled very differently can still be refused.

    Equation:
        [EQ-LINALG-004].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4].

    """
    return _lu_solve_with_floor(matrix, right_hand_side, 0.0)


@_equation("EQ-LINALG-004")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
@_scientific_method(
    "uncertis.lu_solve_probability_scale", operation="numerics.linear_system.solve"
)
def lu_solve_probability_scale(matrix: Matrix, right_hand_side: Vector) -> Vector:
    """Solve a system built from probabilities with an absolute pivot floor.

    This is ``lu_solve`` with the pivot threshold ``1e-14 max(1, max|A_ij|)``
    that ``lu_solve`` used before ADR-0348. For a matrix such as ``I - Q`` or
    ``I - gamma P``, whose entries are probabilities or discounted
    probabilities and so are bounded by one, the absolute floor ``1e-14`` is
    the right scale for a single sticky state: a pivot below it means that a
    leaving probability is comparable to the rounding error of the row sums,
    and the solution is dominated by that error. The floor tests LU pivots,
    not leaving probabilities. A chain whose escape is spread over many
    pivots (a cycle of ``n`` states each leaving with probability ``eps``
    has a last pivot of about ``n eps``) still passes it with errors of order
    ``u / eps``, as before ADR-0348; a consistent elimination (GTH) would be
    separate work and is not done. The function is for callers that solve a
    probability-scale system; it is not exported from ``uncertis.numerics.linalg`` and
    is not a general solver. It refuses exactly the systems that the pre-ADR-0348
    ``lu_solve`` refused and returns bit-identical solutions for the others.

    Args:
        matrix: Square finite matrix of probability scale.
        right_hand_side: Vector of matching length.

    Returns:
        Solution of ``A x = b``.

    Raises:
        ValueError: If shapes disagree or a pivot is at most
            ``1e-14 max(1, max|A_ij|)`` in magnitude.

    Equation:
        [EQ-LINALG-004].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4].

    """
    return _lu_solve_with_floor(matrix, right_hand_side, 1.0)


@_equation("EQ-LINALG-004")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _lu_solve_with_floor(
    matrix: Matrix, right_hand_side: Vector, floor: float
) -> Vector:
    """Solve ``A x = b`` by pivoted elimination (pivot floor ``max(floor, max|A|)``).

    Args:
        matrix: Square finite matrix.
        right_hand_side: Vector of matching length.
        floor: Lower bound of the scale in the pivot threshold; ``0.0`` gives
            the scale-free rule and ``1.0`` the absolute floor.

    Returns:
        Solution of ``A x = b``.

    Raises:
        ValueError: If shapes disagree or a pivot is singular.

    Equation:
        [EQ-LINALG-004].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4].

    """
    size = len(matrix)
    if len(right_hand_side) != size or any(len(row) != size for row in matrix):
        raise ValueError("matrix must be square and match the right-hand side")
    work = [
        list(row) + [value] for row, value in zip(matrix, right_hand_side, strict=True)
    ]
    largest = max(max(abs(v) for v in row) for row in matrix)
    threshold = 1e-14 * max(floor, largest)
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot_row][column]) <= threshold:
            raise ValueError("matrix is singular to working precision")
        work[column], work[pivot_row] = work[pivot_row], work[column]
        pivot = work[column][column]
        pivot_values = work[column][column:]
        for row in range(column + 1, size):
            target = work[row]
            factor = target[column] / pivot
            if factor != 0.0:
                target[column:] = [
                    a - factor * b
                    for a, b in zip(target[column:], pivot_values, strict=True)
                ]
    upper = tuple(tuple(row[:size]) for row in work)
    return solve_upper(upper, tuple(row[size] for row in work))


@_equation("EQ-LINALG-004")
@_equation("EQ-LINALG-008")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _lu_diagonal(matrix: Matrix) -> tuple[Vector, int] | None:
    """Return the ``U`` diagonal and row-swap count of ``PA = LU``.

    Partial pivoting selects the largest remaining magnitude in each column.
    Only an exactly zero pivot column is treated as singular, so uniformly
    tiny but non-singular matrices keep their (tiny) determinant.

    Args:
        matrix: Square finite matrix.

    Returns:
        ``(diag(U), swaps)``, or ``None`` when a pivot column is exactly zero.

    Raises:
        ValueError: If the matrix is empty, ragged, non-finite, or not square.

    Equation:
        [EQ-LINALG-004], [EQ-LINALG-008].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4].

    """
    checked = as_matrix(matrix, name="matrix", square=True)
    size = len(checked)
    work = [list(row) for row in checked]
    swaps = 0
    diagonal: list[float] = []
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(work[r][column]))
        if work[pivot_row][column] == 0.0:
            return None
        if pivot_row != column:
            work[column], work[pivot_row] = work[pivot_row], work[column]
            swaps += 1
        pivot = work[column][column]
        diagonal.append(pivot)
        pivot_values = work[column][column:]
        for row in range(column + 1, size):
            target = work[row]
            factor = target[column] / pivot
            if factor != 0.0:
                target[column:] = [
                    a - factor * b
                    for a, b in zip(target[column:], pivot_values, strict=True)
                ]
    return tuple(diagonal), swaps


@_equation("EQ-LINALG-008")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Sections 3.2 and 3.4, Theorem 3.2.1 and Algorithm 3.4.1",
    review="equation_read",
    relation="background",
    note=(
        "Gives the triangular determinant product and the pivoting "
        "factorization; the permutation contributes its sign."
    ),
)
@_source("REF-STRANG-2016", where="Chapter 5", relation="background")
@_scientific_method("uncertis.determinant", operation="numerics.matrix.signed_volume")
def determinant(matrix: Matrix) -> float:
    """Return ``det A`` from a partial-pivot LU factorization.

    Args:
        matrix: Square finite matrix.

    Returns:
        ``(-1)^s prod_i U_ii``; exactly ``0.0`` when a pivot column vanishes.
        The product may overflow or underflow for large dimensions; use
        :func:`log_abs_determinant` for scale-free work.

    Raises:
        TypeError: If entries are not real.
        ValueError: If the matrix is empty, ragged, non-finite, or not square.

    Equation:
        [EQ-LINALG-008].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4], [REF-STRANG-2016, Chapter 5].

    """
    factors = _lu_diagonal(matrix)
    if factors is None:
        return 0.0
    diagonal, swaps = factors
    return (-1.0 if swaps % 2 else 1.0) * math.prod(diagonal)


@_equation("EQ-LINALG-008")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Sections 3.2 and 3.4, Theorem 3.2.1 and Algorithm 3.4.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the product of the upper-triangular pivots up to permutation "
        "sign. Summation of log absolute pivots follows algebraically."
    ),
)
@_scientific_method(
    "uncertis.log_abs_determinant",
    operation="numerics.linalg.log_determinant_magnitude",
)
def log_abs_determinant(matrix: Matrix) -> float:
    """Return ``log |det A|`` from a partial-pivot LU factorization.

    Unlike :func:`log_det_spd`, the matrix need not be symmetric or definite;
    this is the quantity required by a change-of-variables Jacobian.

    Args:
        matrix: Square finite non-singular matrix.

    Returns:
        ``sum_i log |U_ii|``.

    Raises:
        TypeError: If entries are not real.
        ValueError: If the matrix is malformed or exactly singular.

    Equation:
        [EQ-LINALG-008].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4].

    """
    factors = _lu_diagonal(matrix)
    if factors is None:
        raise ValueError("matrix is singular; log|det| is -infinity")
    diagonal, _ = factors
    return math.fsum(math.log(abs(value)) for value in diagonal)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 8.6", relation="background")
def _scale_exponent(matrix: Matrix) -> int:
    """Return ``e`` so that ``2^-e`` times the matrix has largest entry in [1/2, 1).

    Args:
        matrix: Finite matrix.

    Returns:
        The binary exponent of the largest absolute entry; ``0`` for the zero
        matrix, which is left unscaled.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 8.6]. No equation is evaluated.

    """
    largest = max(abs(value) for row in matrix for value in row)
    return math.frexp(largest)[1] if largest > 0.0 else 0


@_equation("EQ-LINALG-005")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 8.5, Algorithm 8.5.3",
    review="equation_read",
    relation="background",
    note=(
        "Gives cyclic Jacobi sweeps with orthogonal plane rotations for "
        "symmetric matrices."
    ),
)
@_scientific_method(
    "uncertis.dense.symmetric_eigen",
    operation="numerics.linalg.symmetric_eigendecomposition",
)
def symmetric_eigen(
    matrix: Matrix, *, tolerance: float = 1e-14, max_sweeps: int = 100
) -> tuple[Vector, Matrix]:
    """Diagonalize a real symmetric matrix by cyclic Jacobi rotations.

    The matrix is first multiplied by the power of two that brings its largest
    entry into ``[1/2, 1)`` and the eigenvalues are multiplied back, so the
    squared entries of the iteration neither underflow nor overflow. The
    scaling is exact: the eigenvectors are unchanged and the eigenvalues of
    ``2^k A`` equal ``2^k`` times those of ``A`` bit for bit.

    Args:
        matrix: Finite symmetric square matrix.
        tolerance: Relative off-diagonal Frobenius stopping tolerance.
        max_sweeps: Maximum number of full rotation sweeps.

    Returns:
        Eigenvalues in ascending order and a matrix whose COLUMNS are the
        corresponding orthonormal eigenvectors.

    Raises:
        ValueError: If the matrix is not square or has a non-finite entry, if
            an eigenvalue exceeds the largest finite double (the spectral
            radius can reach ``n`` times the largest entry), or if
            convergence is not reached within ``max_sweeps``.

    Equation:
        [EQ-LINALG-005].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 8.5].

    """
    non_negative_real(tolerance, "tolerance")
    size = len(matrix)
    _require_square_rows(matrix, size, "matrix")
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError("matrix must be finite")
    exponent = _scale_exponent(matrix) if size else 0
    a = [[math.ldexp(value, -exponent) for value in row] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    scale = math.sqrt(math.fsum(value * value for row in a for value in row))
    for _ in range(max_sweeps):
        off = math.sqrt(
            math.fsum(a[i][j] ** 2 for i in range(size) for j in range(size) if i != j)
        )
        if off <= tolerance * max(scale, 1e-300):
            break
        for p in range(size - 1):
            for q in range(p + 1, size):
                if a[p][q] == 0.0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (
                    abs(theta) + math.sqrt(theta * theta + 1.0)
                )
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(size):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(size):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(size):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    else:
        raise ValueError("Jacobi eigenvalue iteration did not converge")
    order = sorted(range(size), key=lambda i: a[i][i])
    try:
        values = tuple(math.ldexp(a[i][i], exponent) for i in order)
    except OverflowError:
        raise ValueError(
            "an eigenvalue overflows the double range: the spectral radius "
            "exceeds the largest finite double"
        ) from None
    vectors = tuple(tuple(v[row][i] for i in order) for row in range(size))
    return values, vectors


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, p. 159; Section 1.1, Algorithms 1.1.1 and 1.1.3",
    review="equation_read",
    relation="background",
    note=(
        "Combines a matrix-vector product with an inner product and matches the "
        "quadratic expression used to define positive definiteness."
    ),
)
def quadratic_form(matrix: Matrix, vector: Vector) -> float:
    """Return ``x' A x``.

    Args:
        matrix: Square matrix.
        vector: Vector of matching length.

    Returns:
        Scalar quadratic form.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return dot(vector, matvec(matrix, vector))
