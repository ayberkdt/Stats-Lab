"""Eigenvalues and eigenvectors of a general real matrix.

The matrix is balanced by powers of two ([EQ-LINALG-BAL-001]) and reduced to
Hessenberg form by reflections. Its eigenvalues are found by QR steps with two
shifts in real arithmetic, so that they are real numbers or exact conjugate pairs,
and each eigenvector by inverse iteration ([EQ-SUR-ROM-012]).
Reduced-order models, stability of periodic orbits and Riccati equations use this
one routine.

A matrix whose states have different units, such as metres and metres per second,
has large and small entries side by side. Without balancing the small ones, and
with them the eigenvalues, would be lost in the rounding errors of the large ones.

Main entry points:
    ``eigen_nonsymmetric``: eigenvalues by decreasing modulus and unit
        eigenvectors.
    ``balance``: a similar matrix with rows and columns of similar size.
    ``typical_sizes``: sizes of states for equations without units.

Assumptions:
    A small dense matrix; the cost grows with the cube of its size.

Common pitfalls:
    - The eigenvectors of a repeated eigenvalue of a defective matrix are nearly
      parallel. The routine does not report this.

References:
    [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001], [REF-GOLUB-VANLOAN-2013],
    [REF-WILKINSON-1965], [REF-PARLETT-REINSCH-1969],
    [REF-JAMES-LANGOU-LOWERY-2014].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import as_matrix

__all__ = ["balance", "eigen_nonsymmetric", "typical_sizes"]

ComplexVector = tuple[complex, ...]

# Computational choices (not from the literature): QR iteration gives up after
# this many sweeps per eigenvalue, and inverse iteration shifts the eigenvalue
# by this multiple of the Frobenius norm so the shifted matrix is not exactly
# singular.
_MAX_QR_SWEEPS = 100
_INVERSE_ITERATION_SHIFT = 1e-10
_INVERSE_ITERATION_STEPS = 3
_EPS = 2.0**-52
# Balancing ends when no step reduces the two norms by five percent, as in LAPACK.
_BALANCED = 0.95
_BALANCING_SWEEPS = 100
_BALANCING_EXPONENT = 500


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


@_equation("EQ-LINALG-BAL-001")
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
@_source("REF-JAMES-LANGOU-LOWERY-2014", where=None, relation="background")
def _balancing_exponents(matrix: list[list[float]]) -> list[int]:
    """Balance a matrix in place and return the exponents of the scaling.

    References:
        [EQ-LINALG-BAL-001], [REF-PARLETT-REINSCH-1969],
        [REF-JAMES-LANGOU-LOWERY-2014].

    """
    n = len(matrix)
    exponents = [0] * n
    for _ in range(_BALANCING_SWEEPS):
        changed = False
        for i, row in enumerate(matrix):
            column = math.hypot(*(line[i] for line in matrix))
            across = math.hypot(*row)
            if column == 0.0 or across == 0.0:
                continue
            k = round(0.5 * (math.log2(across) - math.log2(column)))
            k = min(k, _BALANCING_EXPONENT - exponents[i])
            k = max(k, -_BALANCING_EXPONENT - exponents[i])
            factor = 2.0**k
            smaller = column * factor + across / factor
            if smaller >= _BALANCED * (column + across):
                continue
            exponents[i] += k
            changed = True
            for j in range(n):
                if j != i:
                    matrix[j][i] *= factor
                    row[j] /= factor
        if not changed:
            break
    return exponents


@_equation("EQ-LINALG-BAL-001")
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
@_source("REF-JAMES-LANGOU-LOWERY-2014", where=None, relation="background")
def balance(
    matrix: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return ``D^(-1) A D`` with rows and columns of similar size, and ``D``.

    The entries of the diagonal matrix ``D`` are powers of two, so that the result is
    exact and has the same eigenvalues. If the variables of ``A`` have units, ``D``
    consists of typical sizes of the variables up to a common factor.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The balanced matrix and the diagonal of ``D``.

    Raises:
        ValueError: If the matrix is not square.

    Equation:
        [EQ-LINALG-BAL-001].

    References:
        [EQ-LINALG-BAL-001], [REF-PARLETT-REINSCH-1969],
        [REF-JAMES-LANGOU-LOWERY-2014].

    """
    work, exponents, size = _prepared(as_matrix(matrix, name="matrix", square=True))
    return (
        tuple(tuple(_shift(v, size) for v in row) for row in work),
        tuple(2.0**k for k in exponents),
    )


@_equation("EQ-LINALG-BAL-001")
def _prepared(
    given: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[int], int]:
    """Return a balanced matrix with entries below one and both scalings.

    Returns:
        The matrix, the exponents of the diagonal scaling and the exponent of the
        common factor that was taken out.

    References:
        [EQ-LINALG-BAL-001]. The factor is taken out after balancing, because small
        entries can become important by it.

    """
    first = max(0, _binary_exponent([v for row in given for v in row]) - 1000)
    work = [[math.ldexp(v, -first) for v in row] for row in given]
    exponents = _balancing_exponents(work)
    second = _binary_exponent([v for row in work for v in row])
    work = [[math.ldexp(v, -second) for v in row] for row in work]
    return work, exponents, first + second


@_equation("EQ-LINALG-BAL-001")
def typical_sizes(
    known: Sequence[float], coupling: Sequence[Sequence[float]]
) -> list[float]:
    """Return a positive size of every state, for equations without units.

    A tolerance or a step length that is the same number for metres and for
    kilometres would make results depend on the choice. The iterations for states
    with units therefore measure each of them by such a size.

    Args:
        known: Largest magnitude of every state in the problem, or zero for a state
            that is always zero.
        coupling: A matrix that maps states to states or to their rates, such as the
            derivative of a flow. Balancing gives the units of the states with the
            size zero relative to the others.

    Returns:
        The sizes.

    References:
        [EQ-LINALG-BAL-001]. The diagonal matrix of the balancing is used.

    """
    if all(v > 0.0 for v in known):
        return list(known)
    units = balance(coupling)[1]
    ratios = [math.log(a / b) for a, b in zip(known, units, strict=True) if a > 0.0]
    common = math.exp(math.fsum(ratios) / len(ratios)) if ratios else 1.0
    return [a if a > 0.0 else common * b for a, b in zip(known, units, strict=True)]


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
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _block_eigenvalues(
    a: float, b: float, c: float, d: float
) -> tuple[complex, complex]:
    """Return the eigenvalues of ``[[a, b], [c, d]]``.

    Returns:
        Two real numbers, or a conjugate pair.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012]. The quadratic equation is solved for the difference to
        ``d``, with the root of larger size first.

    """
    half = 0.5 * (a - d)
    coupling = math.sqrt(abs(b)) * math.sqrt(abs(c))
    size = max(abs(half), coupling)
    if size == 0.0:
        return complex(a), complex(d)
    sign = math.copysign(1.0, b) * math.copysign(1.0, c)
    level = (half / size) ** 2 + sign * (coupling / size) ** 2
    if level < 0.0:
        root = size * math.sqrt(-level)
        return complex(d + half, root), complex(d + half, -root)
    far = half + math.copysign(size * math.sqrt(level), half)
    near = -sign * (coupling / far) * coupling if far else 0.0
    return complex(d + far), complex(d + near)


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _first_column(
    h: list[list[float]], low: int, high: int, x: float, y: float, w: float
) -> tuple[int, list[float]]:
    """Return where a double step starts and the direction of its first reflection.

    Args:
        h: Hessenberg matrix.
        low: First row of the active block.
        high: Last row of the active block.
        x: Last diagonal entry of a block with the two shifts as eigenvalues.
        y: Its first diagonal entry.
        w: Product of its other two entries.

    Returns:
        The row, and the first column of the shifted product divided by a factor.
        The step starts below ``low`` if two small entries follow each other.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5].

    """
    for m in range(high - 2, low - 1, -1):
        z = h[m][m]
        right, left = x - z, y - z
        column = [
            (right * left - w) / h[m + 1][m] + h[m][m + 1],
            h[m + 1][m + 1] - z - right - left,
            h[m + 2][m + 1],
        ]
        size = math.fsum(map(abs, column)) or 1.0
        column = [v / size for v in column]
        if m == low:
            break
        above = abs(h[m][m - 1]) * (abs(column[1]) + abs(column[2]))
        around = abs(h[m - 1][m - 1]) + abs(z) + abs(h[m + 1][m + 1])
        if above <= _EPS * abs(column[0]) * around:
            break
    return m, column


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _double_step(
    h: list[list[float]], low: int, high: int, x: float, y: float, w: float
) -> None:
    """Make one step with two shifts in the active block of a Hessenberg matrix.

    The shifts may be a conjugate pair; the arithmetic stays real. The arguments are
    those of ``_first_column``.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5]. A reflection in
        three planes makes a bulge, and further ones move it out of the matrix.

    """
    start, column = _first_column(h, low, high, x, y, w)
    for k in range(start, high):
        size = min(3, high - k + 1)
        if k > start:
            column = [h[k + i][k - 1] for i in range(size)]
        rest = math.hypot(*column[1:size])
        if rest == 0.0:
            continue
        alpha = column[0]
        beta = -math.copysign(math.hypot(alpha, rest), alpha)
        factor = (beta - alpha) / beta
        v = [1.0, *(c / (alpha - beta) for c in column[1:size])]
        if k > start:
            h[k][k - 1] = beta
            for i in range(1, size):
                h[k + i][k - 1] = 0.0
        elif k > low:
            # The entries below this one are zero to rounding.
            h[k][k - 1] *= 1.0 - factor
        block = h[k : k + size]
        for j in range(k, high + 1):
            total = factor * sum(a * row[j] for a, row in zip(v, block, strict=True))
            for a, row in zip(v, block, strict=True):
                row[j] -= total * a
        for i in range(low, min(k + 3, high) + 1):
            row = h[i]
            total = factor * sum(a * b for a, b in zip(v, row[k:], strict=False))
            for j, a in enumerate(v):
                row[k + j] -= total * a


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
def _qr_eigenvalues(h: list[list[float]]) -> list[complex]:
    """Return the eigenvalues of a real Hessenberg matrix.

    Args:
        h: Upper Hessenberg matrix (modified in place).

    Returns:
        The ``n`` eigenvalues: real numbers and exact conjugate pairs.

    Raises:
        ValueError: If a sweep limit is exceeded.

    Equation:
        [EQ-SUR-ROM-012].

    References:
        [EQ-SUR-ROM-012], [REF-GOLUB-VANLOAN-2013, Section 7.5].

    """
    values = [0j] * len(h)
    norm = _frobenius(h) or 1.0
    high = len(h) - 1
    sweeps = 0
    while high >= 0:
        low = high
        while low > 0:
            local = abs(h[low - 1][low - 1]) + abs(h[low][low]) or norm
            if abs(h[low][low - 1]) <= _EPS * local:
                h[low][low - 1] = 0.0
                break
            low -= 1
        if low == high:
            values[high] = complex(h[high][high])
        elif low == high - 1:
            values[low], values[high] = _block_eigenvalues(
                h[low][low], h[low][high], h[high][low], h[high][high]
            )
        else:
            sweeps += 1
            if sweeps > _MAX_QR_SWEEPS:
                raise ValueError("QR iteration did not converge")
            y, x = h[high - 1][high - 1], h[high][high]
            w = h[high][high - 1] * h[high - 1][high]
            if sweeps % 10 == 0:
                # A cycle is broken by shifts that belong to no block.
                size = abs(h[high][high - 1]) + abs(h[high - 1][high - 2])
                x = y = x + 0.75 * size
                w = -0.4375 * size * size
            _double_step(h, low, high, x, y, w)
            continue
        high = low - 1
        sweeps = 0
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
@_equation("EQ-LINALG-BAL-001")
@_source(
    "REF-GOLUB-VANLOAN-2013", where="Sections 7.4-7.6", relation="background"
)
@_source("REF-WILKINSON-1965", where=None, relation="background")
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
def eigen_nonsymmetric(
    matrix: Sequence[Sequence[float]],
) -> tuple[ComplexVector, tuple[ComplexVector, ...]]:
    """Return eigenvalues and unit eigenvectors of a real square matrix.

    The matrix is scaled by a power of two first, so a change of units changes
    the eigenvalues by the same factor exactly. It is then balanced, so that the
    states may have different units. Each eigenvector comes from three steps of
    inverse iteration and has a real positive largest component.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The eigenvalues by decreasing modulus, ties by argument, and the
        eigenvector of each. Real eigenvalues have the imaginary part zero, and
        the others are exact conjugate pairs.

    Raises:
        ValueError: If the matrix is not square, the iteration fails or an
            eigenvalue is not representable.

    Equation:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001].

    References:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001],
        [REF-GOLUB-VANLOAN-2013, Sections 7.4-7.6], [REF-WILKINSON-1965],
        [REF-PARLETT-REINSCH-1969].

    """
    checked, exponents, exponent = _prepared(
        as_matrix(matrix, name="matrix", square=True)
    )
    n = len(checked)
    weights = [2.0 ** (k - max(exponents)) for k in exponents]
    reduced = _hessenberg([list(row) for row in checked])
    scale = _frobenius(checked) or 1.0
    eigenvalues = _qr_eigenvalues(reduced)
    eigenvalues.sort(key=lambda z: (-abs(z), cmath.phase(z)))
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
        if any(exponents):
            v = [z * w for z, w in zip(v, weights, strict=True)]
            top = max(map(abs, v))
            length = top * math.sqrt(math.fsum(abs(z / top) ** 2 for z in v))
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
