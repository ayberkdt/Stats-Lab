"""Small kernels on tuple vectors and matrices shared across domains."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

#: Smallest sum of squares that is taken as it stands. A sum this large has
#: its largest square above ``2**-960 / n``, so the squares that are subnormal
#: or underflow are below its rounding.
_SQUARES_REPRESENTABLE = 2.0**-960


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.5, Algorithm 1.1.1",
    review="locator_checked",
    relation="background",
)
def dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the inner product of two equally long vectors.

    References:
        [REF-GOLUB-VANLOAN-2013]. No registered equation is evaluated.

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def dot_unchecked(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the inner product of two equal-length sequences, summed exactly.

    Each product ``left_i right_i`` is rounded to a double first; only the
    summation of the rounded products is exact (:func:`math.fsum`). The result
    is therefore not the correctly rounded inner product: with
    ``u = 2^-53`` its error is bounded by ``u * sum_i |left_i right_i|`` plus
    the final rounding, i.e. a relative error of about ``u * cond`` with
    ``cond = sum_i |left_i right_i| / |sum_i left_i right_i|``. When the
    terms cancel the result can lose every digit, for example
    ``(1 + 2^-30, 1) . (1 - 2^-30, -1)`` is ``-2^-60`` exactly and ``0.0``
    here. The sequences are not checked for equal length; the shorter one
    determines the number of terms.

    Args:
        left: First vector.
        right: Second vector.

    Returns:
        ``sum_i fl(left_i right_i)`` accumulated by :func:`math.fsum`.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return math.fsum(map(operator.mul, left, right))


@_equation("EQ-INV-PDE2-005")
def euclidean_norm(values: Sequence[float]) -> float:
    """Return the Euclidean norm.

    Args:
        values: Vector.

    Returns:
        ``||values||_2``. Where the squares of the components are
        representable this is the root of their correctly rounded sum.
        Where they are not (components above about ``1.3e154``, or a sum
        of squares below ``2**-960``) the vector is first divided by a
        power of two, which is exact, so the norm is finite whenever it
        is representable and keeps its digits for small vectors. A norm
        beyond the largest double is ``inf``; an undefined component
        gives ``nan``.

    References:
        [EQ-INV-PDE2-005].

    """
    try:
        total = math.fsum(v * v for v in values)
    except OverflowError:
        total = math.inf
    if _SQUARES_REPRESENTABLE <= total < math.inf:
        return math.sqrt(total)
    return _scaled_euclidean_norm(values)


@_equation("EQ-INV-PDE2-005")
def _scaled_euclidean_norm(values: Sequence[float]) -> float:
    """Return the Euclidean norm of a vector divided by a power of two first.

    The largest magnitude is brought into ``[0.5, 1)``, so no square
    overflows and the squares that underflow are below the rounding of
    the sum. The division and the final multiplication are exact unless
    the norm itself is subnormal or beyond the largest double.

    References:
        [EQ-INV-PDE2-005]. No new equation is introduced.

    """
    largest = 0.0
    for v in values:
        if v != v:
            return math.nan
        largest = max(largest, abs(v))
    if math.isinf(largest):
        return math.inf
    exponent = math.frexp(largest)[1]
    total = math.fsum(math.ldexp(v, -exponent) ** 2 for v in values)
    try:
        return math.ldexp(math.sqrt(total), exponent)
    except OverflowError:
        return math.inf


@_equation("EQ-INV-GOAL-001")
def hypot_norm(vector: Sequence[float]) -> float:
    """Return the Euclidean norm without overflow.

    References:
        [EQ-INV-GOAL-001].

    """
    return math.hypot(*vector) if vector else 0.0


@_equation("EQ-INV-THERM-002")
def infinity_norm(values: Sequence[float]) -> float:
    """Return the maximum absolute entry.

    References:
        [EQ-INV-THERM-002]. No new equation is introduced.

    """
    return max((abs(v) for v in values), default=0.0)


@_equation("EQ-LINALG-006")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def log_det_from_lower(lower: Matrix) -> float:
    """Return ``log det A = 2 sum log L_ii`` from a Cholesky factor.

    Args:
        lower: Lower Cholesky factor.

    Returns:
        Log-determinant.

    Equation:
        [EQ-LINALG-006].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))


@_equation("EQ-INV-TMAP-001")
def plain_dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the Euclidean inner product.

    Args:
        left: First vector.
        right: Second vector.

    Returns:
        ``sum_i left_i right_i``.

    References:
        [EQ-INV-TMAP-001]. Plain arithmetic.

    """
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    return total


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def symmetric_part(matrix: Matrix) -> Matrix:
    """Return ``(A + A') / 2``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

    """
    size = len(matrix)
    return tuple(
        tuple(0.5 * (matrix[i][j] + matrix[j][i]) for j in range(size))
        for i in range(size)
    )


@_equation("EQ-INV-LIS-001")
def unit_vector(size: int, index: int) -> Vector:
    """Return the ``index``-th unit vector of length ``size``.

    Args:
        size: Vector length.
        index: Position of the one.

    Returns:
        The unit vector.

    References:
        [EQ-INV-LIS-001].

    """
    return tuple(1.0 if i == index else 0.0 for i in range(size))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def zeros(rows: int, columns: int) -> list[list[float]]:
    """Return a mutable zero matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

    """
    return [[0.0] * columns for _ in range(rows)]
