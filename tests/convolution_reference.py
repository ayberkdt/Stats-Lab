"""Exact-arithmetic reference for convolutions, correlations and structured products.

This module does not import the library under test. A binary64 number is a
dyadic rational, so the sums below are evaluated without any rounding:

- sequences are converted to integers over a common power of two and the
  lagged product sums are integer sums;
- sample means, normalizations and matrix products are formed with
  ``fractions.Fraction``.

The only inexact quantities here are the budgets, which are thresholds for
the tests and are stated as such.

References:
    [REF-HIGHAM-2002] (error of a sum of rounded products). The definitions
    of convolution, correlation, circulant and Toeplitz matrices are the
    textbook ones.

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from operator import mul

UNIT_ROUNDOFF = Fraction(1, 2**53)
"""Unit roundoff of binary64."""

SMALLEST_SUBNORMAL = Fraction(1, 2**1074)
"""The spacing of binary64 numbers next to zero."""

Exact = tuple[Fraction, Fraction]


def integers(values: Sequence[complex]) -> tuple[list[int], list[int], int]:
    """Return a sequence as integers over a common power of two.

    Args:
        values: Finite real or complex binary64 numbers.

    Returns:
        ``(real, imag, shift)`` with ``v_n = (real_n + i imag_n) / 2^shift``
        exactly.

    References:
        [REF-HIGHAM-2002]. A binary64 number is a dyadic rational.

    """
    parts = [
        (complex(v).real.as_integer_ratio(), complex(v).imag.as_integer_ratio())
        for v in values
    ]
    shift = max(max(re[1].bit_length(), im[1].bit_length()) for re, im in parts)
    scale = 1 << shift
    return (
        [re[0] * (scale // re[1]) for re, _ in parts],
        [im[0] * (scale // im[1]) for _, im in parts],
        shift,
    )


def exact_convolution(
    a: Sequence[complex], b: Sequence[complex], indices: Iterable[int] | None = None
) -> list[Exact]:
    """Return outputs of ``c_k = sum_j a_j b_(k-j)`` as rationals.

    Args:
        a: First sequence, non-empty.
        b: Second sequence, non-empty.
        indices: Output indices wanted, from ``0`` to ``M + N - 2``; all of
            them when ``None``.

    Returns:
        One ``(real, imag)`` pair per index, exact.

    References:
        Definition of the linear convolution.

    """
    a_re, a_im, shift_a = integers(a)
    b_re, b_im, shift_b = integers(b)
    m, n = len(a), len(b)
    denominator = 1 << (shift_a + shift_b)
    b_re_rev, b_im_rev = b_re[::-1], b_im[::-1]
    complex_input = any(a_im) or any(b_im)
    out = []
    for k in range(m + n - 1) if indices is None else indices:
        low = max(0, k - n + 1)
        high = min(k, m - 1) + 1
        first = n - 1 - k + low
        last = n - 1 - k + high
        real = sum(map(mul, a_re[low:high], b_re_rev[first:last]))
        imag = 0
        if complex_input:
            real -= sum(map(mul, a_im[low:high], b_im_rev[first:last]))
            imag = sum(map(mul, a_re[low:high], b_im_rev[first:last])) + sum(
                map(mul, a_im[low:high], b_re_rev[first:last])
            )
        out.append((Fraction(real, denominator), Fraction(imag, denominator)))
    return out


def exact_circular_convolution(
    a: Sequence[complex], b: Sequence[complex]
) -> list[Exact]:
    """Return ``c_k = sum_j a_j b_((k-j) mod N)`` as rationals.

    Args:
        a: First sequence of length ``N``.
        b: Second sequence of length ``N``.

    Returns:
        The ``N`` exact values.

    References:
        Definition of the circular convolution.

    """
    n = len(a)
    full = exact_convolution(a, b)
    out = []
    for k in range(n):
        real, imag = full[k]
        if k + n < len(full):
            real += full[k + n][0]
            imag += full[k + n][1]
        out.append((real, imag))
    return out


def conjugate_reversed(values: Sequence[complex]) -> list[complex]:
    """Return the conjugates of a sequence in reverse order.

    Args:
        values: Finite numbers.

    Returns:
        ``conj(v_(N-1)), ..., conj(v_0)``; conjugation and reversal are exact.

    References:
        The correlation ``sum_n x[n+k] conj(y[n])`` is the convolution of
        ``x`` with this sequence, at index ``k + N - 1``.

    """
    return [complex(v).conjugate() for v in reversed(values)]


def exact_correlation(
    x: Sequence[complex], y: Sequence[complex], lags: Iterable[int]
) -> list[Exact]:
    """Return ``r_xy[k] = sum_n x[n + k] conj(y[n])`` as rationals.

    Args:
        x: First record.
        y: Second record.
        lags: Lags wanted, each between ``-(N - 1)`` and ``M - 1``.

    Returns:
        One exact pair per lag.

    References:
        Definition of the cross-correlation with the lag on the first
        record.

    """
    n = len(y)
    return exact_convolution(x, conjugate_reversed(y), [k + n - 1 for k in lags])


def exact_centred_correlation(
    x: Sequence[complex], y: Sequence[complex], lags: Iterable[int]
) -> list[Exact]:
    """Return the lagged product sums of two records about their exact means.

    Args:
        x: First record.
        y: Second record of the same length.
        lags: Lags wanted.

    Returns:
        ``sum_n (x[n+k] - mean x) conj(y[n] - mean y)`` exactly, for each lag.

    References:
        Definition of the sample cross-covariance before normalization.

    """
    n = len(x)
    mean_x = sum((Fraction(complex(v).real) for v in x), Fraction(0)) / n
    mean_xi = sum((Fraction(complex(v).imag) for v in x), Fraction(0)) / n
    mean_y = sum((Fraction(complex(v).real) for v in y), Fraction(0)) / n
    mean_yi = sum((Fraction(complex(v).imag) for v in y), Fraction(0)) / n
    xr = [Fraction(complex(v).real) - mean_x for v in x]
    xi = [Fraction(complex(v).imag) - mean_xi for v in x]
    yr = [Fraction(complex(v).real) - mean_y for v in y]
    yi = [Fraction(complex(v).imag) - mean_yi for v in y]
    out = []
    for k in lags:
        real = Fraction(0)
        imag = Fraction(0)
        for j in range(max(0, -k), min(n, n - k)):
            # (xr + i xi) (yr - i yi)
            real += xr[j + k] * yr[j] + xi[j + k] * yi[j]
            imag += xi[j + k] * yr[j] - xr[j + k] * yi[j]
        out.append((real, imag))
    return out


def circulant_matrix(column: Sequence[float]) -> list[list[Fraction]]:
    """Return the circulant matrix ``C_ij = c_((i-j) mod n)`` as rationals.

    Args:
        column: First column.

    Returns:
        The dense matrix, row by row.

    References:
        Definition of a circulant matrix.

    """
    n = len(column)
    entries = [Fraction(v) for v in column]
    return [[entries[(i - j) % n] for j in range(n)] for i in range(n)]


def toeplitz_matrix(
    column: Sequence[float], row: Sequence[float] | None = None
) -> list[list[Fraction]]:
    """Return the Toeplitz matrix ``T_ij = t_(i-j)`` as rationals.

    Args:
        column: First column ``t_0 .. t_(m-1)``.
        row: First row ``t_0, t_(-1) .. t_(-(n-1))``; the column when
            ``None`` (the symmetric matrix).

    Returns:
        The dense ``m x n`` matrix, row by row.

    References:
        Definition of a Toeplitz matrix.

    """
    lower = [Fraction(v) for v in column]
    upper = lower if row is None else [Fraction(v) for v in row]
    return [
        [lower[i - j] if i >= j else upper[j - i] for j in range(len(upper))]
        for i in range(len(lower))
    ]


def matrix_vector(
    matrix: Sequence[Sequence[Fraction]], vector: Sequence[float]
) -> list[Fraction]:
    """Return an exact matrix-vector product.

    Args:
        matrix: Dense rational matrix.
        vector: Binary64 vector.

    Returns:
        ``A x`` exactly.

    References:
        Definition of the product.

    """
    x = [Fraction(v) for v in vector]
    return [sum(map(mul, row, x), Fraction(0)) for row in matrix]


def transposed(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Return the transpose of a dense matrix.

    Args:
        matrix: Dense matrix, row by row.

    Returns:
        The transpose.

    References:
        Definition of the transpose.

    """
    return [list(column) for column in zip(*matrix, strict=True)]


def exact_solve(
    matrix: Sequence[Sequence[Fraction]], rhs: Sequence[float | Fraction]
) -> list[Fraction]:
    """Return the exact solution of a square rational system.

    Args:
        matrix: Dense nonsingular matrix, row by row.
        rhs: Right-hand side.

    Returns:
        ``A^-1 b`` by Gaussian elimination in rational arithmetic.

    Raises:
        ZeroDivisionError: If the matrix is singular.

    References:
        Gaussian elimination; no rounding occurs.

    """
    n = len(matrix)
    rows = [
        list(row) + [Fraction(value)] for row, value in zip(matrix, rhs, strict=True)
    ]
    for k in range(n):
        pivot = next(i for i in range(k, n + 1) if i == n or rows[i][k] != 0)
        if pivot == n:
            raise ZeroDivisionError("singular matrix")
        rows[k], rows[pivot] = rows[pivot], rows[k]
        head = rows[k][k]
        rows[k] = [value / head for value in rows[k]]
        for i in range(n):
            factor = rows[i][k]
            if i != k and factor != 0:
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [row[n] for row in rows]


def frobenius_squared(
    first: Sequence[Sequence[Fraction]], second: Sequence[Sequence[Fraction]]
) -> Fraction:
    """Return the squared Frobenius distance of two dense matrices.

    Args:
        first: Dense matrix, row by row.
        second: Dense matrix of the same shape.

    Returns:
        ``sum_ij (A_ij - B_ij)^2`` exactly.

    References:
        Definition of the Frobenius norm.

    """
    return sum(
        (
            (a - b) ** 2
            for row_a, row_b in zip(first, second, strict=True)
            for a, b in zip(row_a, row_b, strict=True)
        ),
        Fraction(0),
    )


def deviation(got: complex, exact: Exact) -> Fraction:
    """Return the larger component difference between a value and a reference.

    Args:
        got: A computed value with finite components.
        exact: The reference pair.

    Returns:
        ``max(|Re got - Re exact|, |Im got - Im exact|)`` exactly.

    References:
        [REF-HIGHAM-2002].

    """
    value = complex(got)
    return max(
        abs(Fraction(value.real) - exact[0]), abs(Fraction(value.imag) - exact[1])
    )


def absolute_products(a: Sequence[complex], b: Sequence[complex], k: int) -> Fraction:
    """Return ``sum_j |a_j| |b_(k-j)|`` with component sums for the moduli.

    Args:
        a: First sequence.
        b: Second sequence.
        k: Output index of the convolution.

    Returns:
        ``sum_j (|Re a_j| + |Im a_j|) (|Re b_(k-j)| + |Im b_(k-j)|)``, which
        bounds the sum of the absolute values of the real products that
        enter either component of output ``k``.

    References:
        [REF-HIGHAM-2002].

    """
    m, n = len(a), len(b)
    total = Fraction(0)
    for j in range(max(0, k - n + 1), min(k, m - 1) + 1):
        left = complex(a[j])
        right = complex(b[k - j])
        total += (abs(Fraction(left.real)) + abs(Fraction(left.imag))) * (
            abs(Fraction(right.real)) + abs(Fraction(right.imag))
        )
    return total


def direct_budget(a: Sequence[complex], b: Sequence[complex], k: int) -> Fraction:
    """Return the rounding budget of one output of a direct convolution.

    Args:
        a: First sequence.
        b: Second sequence.
        k: Output index.

    Returns:
        ``2 u sum_j |a_j| |b_(k-j)|`` plus one smallest subnormal per term.
        Each product is rounded once (relative error at most ``u``, or half
        a subnormal spacing when it underflows) and ``math.fsum`` rounds the
        sum of the rounded products once more.

    References:
        [REF-HIGHAM-2002]. This is a bound under the assumption that
        ``math.fsum`` returns the correctly rounded sum.

    """
    terms = min(k, len(a) - 1) - max(0, k - len(b) + 1) + 1
    return (
        2 * UNIT_ROUNDOFF * absolute_products(a, b, k)
        + (terms + 1) * SMALLEST_SUBNORMAL
    )


def energy(values: Sequence[complex]) -> Fraction:
    """Return ``sum_n |v_n|^2`` exactly.

    Args:
        values: Finite numbers.

    Returns:
        The sum of the squared components.

    References:
        Definition of the Euclidean norm.

    """
    return sum(
        (
            Fraction(complex(v).real) ** 2 + Fraction(complex(v).imag) ** 2
            for v in values
        ),
        Fraction(0),
    )


def transform_budget_squared(
    a: Sequence[complex], b: Sequence[complex], size: int, factor: int = 8
) -> Fraction:
    """Return the squared rounding budget of an output of a transform route.

    Args:
        a: First sequence.
        b: Second sequence.
        size: Transform length used.
        factor: The constant in front; 8 unless a test states another.

    Returns:
        ``(factor u (ceil(log2 size) + 3))^2 ||a||_2^2 ||b||_2^2`` exactly.
        An output of a convolution computed with transforms may deviate by
        the square root.

    References:
        [REF-HIGHAM-2002]. The shape (the same for every output, of the
        order of the unit roundoff times the two Euclidean norms, growing
        with the logarithm of the transform length) follows from the
        normwise error of a fast transform and Parseval's identity; the
        constant is chosen here and is not a proved one, so the budget is a
        test threshold and not a theorem.

    """
    levels = max(size - 1, 1).bit_length() + 3
    return (factor * UNIT_ROUNDOFF * levels) ** 2 * energy(a) * energy(b)
