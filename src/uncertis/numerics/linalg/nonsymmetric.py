"""Eigenvalues and eigenvectors of a general real matrix.

The matrix is reduced to Hessenberg form by reflections, its eigenvalues are
found by shifted QR iteration in complex arithmetic and each eigenvector by
inverse iteration ([EQ-SUR-ROM-012]). Reduced-order models, stability of
periodic orbits and Riccati equations use this one routine.

Main entry points:
    ``eigen_nonsymmetric``: eigenvalues by decreasing modulus and unit
        eigenvectors.

Assumptions:
    A small dense matrix; the cost grows with the cube of its size.

Common pitfalls:
    - The eigenvectors of a repeated eigenvalue of a defective matrix are nearly
      parallel. The routine does not report this.

References:
    [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013], [REF-WILKINSON-1965].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import as_matrix

__all__ = ["eigen_nonsymmetric"]

ComplexVector = tuple[complex, ...]

# Computational choices (not from the literature): QR iteration gives up after
# this many sweeps per eigenvalue, and inverse iteration shifts the eigenvalue
# by this multiple of the Frobenius norm so the shifted matrix is not exactly
# singular.
_MAX_QR_SWEEPS = 100
_INVERSE_ITERATION_SHIFT = 1e-10
_INVERSE_ITERATION_STEPS = 3
_EPS = 2.0**-52


@_source("REF-GOLUB-VANLOAN-2013", where="Chapter 2", relation="background")
def _frobenius(rows: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm of a matrix given as rows.

    Args:
        rows: Rows of real numbers.

    Returns:
        ``sqrt(sum_ij a_ij^2)``.

    References:
        [REF-GOLUB-VANLOAN-2013, Chapter 2]. No equation is evaluated.

    """
    top = max((abs(v) for row in rows for v in row), default=0.0)
    if top == 0.0 or not math.isfinite(top):
        return top
    return top * math.sqrt(math.fsum((v / top) ** 2 for row in rows for v in row))


@_equation("EQ-SUR-ROM-012")
def _binary_exponent(values: Sequence[float]) -> int:
    """Return the binary exponent of the largest magnitude in ``values``.

    Args:
        values: Real numbers.

    Returns:
        ``e`` with ``max |v| / 2**e`` in ``[0.5, 1)``, or 0 for all-zero data.

    References:
        [EQ-SUR-ROM-012]. Exact power-of-two scaling.

    """
    top = max((abs(v) for v in values), default=0.0)
    return math.frexp(top)[1] if top > 0.0 else 0


@_equation("EQ-SUR-ROM-012")
def _shift(value: float, exponent: int) -> float:
    """Return ``value * 2**exponent``, saturating to infinity on overflow.

    Args:
        value: Real number.
        exponent: Integer power of two.

    Returns:
        The scaled value; ``+-inf`` if it is not representable as a finite
        float.

    References:
        [EQ-SUR-ROM-012]. Exact power-of-two scaling.

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        return math.copysign(math.inf, value)


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.4", relation="background")
def _hessenberg(matrix: list[list[float]]) -> list[list[float]]:
    """Reduce a real square matrix to upper Hessenberg form by reflections.

    Args:
        matrix: Square matrix (modified in place).

    Returns:
        The Hessenberg matrix, similar to the input.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 7.4].

    """
    n = len(matrix)
    a = matrix
    for k in range(n - 2):
        x = [a[i][k] for i in range(k + 1, n)]
        alpha = math.hypot(*x)
        if alpha == 0.0:
            continue
        alpha = -math.copysign(alpha, x[0])
        x[0] -= alpha
        scale = math.hypot(*x)
        if scale == 0.0:
            continue
        v = [value / scale for value in x]
        for j in range(n):
            s = math.fsum(v[i] * a[k + 1 + i][j] for i in range(len(v)))
            for i, vi in enumerate(v):
                a[k + 1 + i][j] -= 2.0 * vi * s
        for i in range(n):
            s = math.fsum(a[i][k + 1 + j] * v[j] for j in range(len(v)))
            for j, vj in enumerate(v):
                a[i][k + 1 + j] -= 2.0 * s * vj
        for i in range(k + 2, n):
            a[i][k] = 0.0
    return a


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.1.8", relation="background")
def _givens(a: complex, b: complex) -> tuple[float, complex]:
    """Return ``(c, s)`` with ``[[c, s], [-conj(s), c]] (a, b)' = (r, 0)'``.

    Args:
        a: Upper component.
        b: Lower component to eliminate.

    Returns:
        Real cosine and complex sine of the unitary rotation.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.1.8].
        Used by [EQ-SUR-ROM-012].

    """
    abs_b = abs(b)
    if abs_b == 0.0:
        return 1.0, 0j
    abs_a = abs(a)
    if abs_a == 0.0:
        return 0.0, b.conjugate() / abs_b
    r = math.hypot(abs_a, abs_b)
    return abs_a / r, (a / abs_a) * b.conjugate() / r


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _qr_eigenvalues(h: list[list[complex]]) -> list[complex]:
    """Return the eigenvalues of a complex Hessenberg matrix by shifted QR.

    Wilkinson-shifted QR sweeps with Givens rotations and deflation of
    negligible subdiagonal entries; an exceptional shift is used every tenth
    sweep on one eigenvalue.

    Args:
        h: Upper Hessenberg matrix (modified in place).

    Returns:
        The ``n`` eigenvalues.

    Raises:
        ValueError: If a sweep limit is exceeded.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [REF-GOLUB-VANLOAN-2013, Section 7.5].

    """
    n = len(h)
    values = [0j] * n
    norm = math.sqrt(math.fsum(abs(v) ** 2 for row in h for v in row)) or 1.0
    hi = n - 1
    sweeps = 0
    while hi >= 0:
        low = hi
        while low > 0:
            local = abs(h[low - 1][low - 1]) + abs(h[low][low]) or norm
            if abs(h[low][low - 1]) <= _EPS * local:
                h[low][low - 1] = 0j
                break
            low -= 1
        if low == hi:
            values[hi] = h[hi][hi]
            hi -= 1
            sweeps = 0
            continue
        sweeps += 1
        if sweeps > _MAX_QR_SWEEPS:
            raise ValueError("QR iteration did not converge")
        a, b = h[hi - 1][hi - 1], h[hi - 1][hi]
        c, d = h[hi][hi - 1], h[hi][hi]
        half = (a - d) / 2.0
        root = cmath.sqrt(half * half + b * c)
        mu1 = (a + d) / 2.0 + root
        mu2 = (a + d) / 2.0 - root
        mu = mu1 if abs(mu1 - d) <= abs(mu2 - d) else mu2
        if sweeps % 10 == 0:
            mu += abs(c) + abs(h[hi - 1][hi - 2] if hi >= 2 else 0.0)
        for i in range(low, hi + 1):
            h[i][i] -= mu
        rotations = []
        for k in range(low, hi):
            ca, sa = _givens(h[k][k], h[k + 1][k])
            rotations.append((ca, sa))
            for j in range(k, hi + 1):
                top, bottom = h[k][j], h[k + 1][j]
                h[k][j] = ca * top + sa * bottom
                h[k + 1][j] = -sa.conjugate() * top + ca * bottom
        for offset, (ca, sa) in enumerate(rotations):
            k = low + offset
            for i in range(low, min(k + 2, hi) + 1):
                left, right = h[i][k], h[i][k + 1]
                h[i][k] = ca * left + sa.conjugate() * right
                h[i][k + 1] = -sa * left + ca * right
        for i in range(low, hi + 1):
            h[i][i] += mu
    return values


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _complex_solve(matrix: list[list[complex]], rhs: list[complex]) -> list[complex]:
    """Solve a complex square system by Gaussian elimination with pivoting.

    Args:
        matrix: Square matrix (copied).
        rhs: Right-hand side.

    Returns:
        The solution vector.

    Raises:
        ValueError: If the matrix is exactly singular.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4]. Used by [EQ-SUR-ROM-012].

    """
    n = len(rhs)
    a = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivot][k]) == 0.0:
            raise ValueError("matrix is singular")
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            if factor != 0:
                for j in range(k, n + 1):
                    a[i][j] -= factor * a[k][j]
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        tail = sum((a[i][j] * x[j] for j in range(i + 1, n)), 0j)
        x[i] = (a[i][n] - tail) / a[i][i]
    return x


@_equation("EQ-SUR-ROM-012")
@_source(
    "REF-GOLUB-VANLOAN-2013", where="Sections 7.4-7.6", relation="background"
)
@_source("REF-WILKINSON-1965", where=None, relation="background")
def eigen_nonsymmetric(
    matrix: Sequence[Sequence[float]],
) -> tuple[ComplexVector, tuple[ComplexVector, ...]]:
    """Return eigenvalues and unit eigenvectors of a real square matrix.

    The matrix is scaled by a power of two first, so a change of units changes
    the eigenvalues by the same factor exactly. Each eigenvector comes from
    three steps of inverse iteration and has a real positive largest component.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The eigenvalues by decreasing modulus, ties by argument, and the
        eigenvector of each.

    Raises:
        ValueError: If the matrix is not square, the iteration fails or an
            eigenvalue is not representable.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Sections 7.4-7.6],
        [REF-WILKINSON-1965].

    """
    given = as_matrix(matrix, name="matrix", square=True)
    n = len(given)
    exponent = _binary_exponent([v for row in given for v in row])
    checked = tuple(tuple(math.ldexp(v, -exponent) for v in row) for row in given)
    reduced = _hessenberg([list(row) for row in checked])
    complex_h = [[complex(v) for v in row] for row in reduced]
    eigenvalues = _qr_eigenvalues(complex_h)
    eigenvalues.sort(key=lambda z: (-abs(z), cmath.phase(z)))
    scale = _frobenius(checked) or 1.0
    vectors: list[ComplexVector] = []
    for value in eigenvalues:
        shifted = value + _INVERSE_ITERATION_SHIFT * scale
        system = [
            [complex(checked[i][j]) - (shifted if i == j else 0j) for j in range(n)]
            for i in range(n)
        ]
        v = [complex(1.0 + 0.37 * ((i * 7) % 5), 0.0) for i in range(n)]
        for _ in range(_INVERSE_ITERATION_STEPS):
            v = _complex_solve(system, v)
            length = math.sqrt(math.fsum(abs(z) ** 2 for z in v))
            v = [z / length for z in v]
        anchor = max(v, key=abs)
        phase = anchor.conjugate() / abs(anchor)
        vectors.append(tuple(z * phase for z in v))
    restored = tuple(
        complex(_shift(z.real, exponent), _shift(z.imag, exponent)) for z in eigenvalues
    )
    if not all(cmath.isfinite(z) for z in restored):
        raise ValueError(
            "an eigenvalue of the matrix is not representable as a finite float"
        )
    return restored, tuple(vectors)
