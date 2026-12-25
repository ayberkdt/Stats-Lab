"""Linear algebra with proved error bounds.

A floating-point factorization gives an approximate inverse ``R``. If ``I - R A``
is small, ``A`` is nonsingular and the exact solution of ``A x = b`` lies in a
box that is computed by interval arithmetic ([EQ-VER-LIN-001]). The entries of
``A`` and ``b`` may themselves be intervals; the box then contains the
solutions of all systems with entries in them. The same test applied to ``(A -
lambda I) v = 0`` with one fixed component of ``v`` proves a simple eigenvalue
([EQ-VER-LIN-003]). A Cholesky factorization that runs to the end in floating
point proves that a slightly shifted matrix is positive definite
([EQ-VER-LIN-002]), which costs no interval operation at all.

Main entry points:
    ``verified_solve``: enclosure of the solution of a linear system.
    ``verified_inverse``: enclosure of the inverse matrix.
    ``smallest_eigenvalue_bound``: proved lower bound for a symmetric matrix;
        positive means positive definite.
    ``verified_eigenpair``: enclosure of a simple real or complex eigenvalue.

Assumptions:
    A failed test proves nothing: the matrix may be singular, or only too badly
    conditioned for double precision.

Common pitfalls:
    - Wide interval entries give wide solutions, and intervals of the matrix
      are treated as independent of each other.
    - The bounds hold for the stored doubles. Give a decimal entry as
      ``Interval.parse("0.1")`` when the decimal number is meant.

References:
    [EQ-VER-LIN-001], [EQ-VER-LIN-002], [EQ-VER-LIN-003],
    [REF-RUMP-2010], [REF-HIGHAM-2002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.numerics.verified.interval import Interval, _coerce, _make

__all__ = [
    "VerificationError",
    "VerifiedEigenpair",
    "smallest_eigenvalue_bound",
    "verified_eigenpair",
    "verified_inverse",
    "verified_solve",
]

IntervalVector = tuple[Interval, ...]
IntervalMatrix = tuple[IntervalVector, ...]
_UNIT = 2.0**-53
_TRIES = 15


class VerificationError(ArithmeticError):
    """A proof attempt failed; the statement may still be true.

    References:
        [EQ-VER-LIN-001], [REF-RUMP-2010].

    """


@_source("REF-RUMP-2010", where=None, relation="background")
def _interval_vector(values: Sequence[object], name: str) -> IntervalVector:
    """Return the entries as intervals.

    Raises:
        TypeError: If an entry is neither a number nor an interval.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    result = []
    for value in values:
        entry = _coerce(value)
        if entry is None:
            raise TypeError(f"{name} entries must be real numbers or intervals")
        if math.isinf(entry.lo) or math.isinf(entry.hi):
            raise ValueError(f"{name} entries must be finite")
        result.append(entry)
    return tuple(result)


@_source("REF-RUMP-2010", where=None, relation="background")
def interval_matrix(rows: Sequence[Sequence[object]], name: str) -> IntervalMatrix:
    """Return a square or rectangular matrix with interval entries.

    Raises:
        ValueError: If the matrix is empty or its rows differ in length.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    matrix = tuple(_interval_vector(row, name) for row in rows)
    if not matrix or not matrix[0] or any(len(r) != len(matrix[0]) for r in matrix):
        raise ValueError(f"{name} must be a non-empty matrix with equal rows")
    return matrix


@_equation("EQ-VER-INT-001")
def interval_dot(left: Sequence[object], right: Sequence[Interval]) -> Interval:
    """Return an enclosure of an inner product; exact zeros are skipped.

    References:
        [EQ-VER-INT-001]. Products and sums of intervals are evaluated.

    """
    total = _make(0.0, 0.0)
    for a, b in zip(left, right, strict=True):
        if a.__class__ is float and a == 0.0:
            continue
        total = total + b * a
    return total


@_equation("EQ-VER-INT-001")
def interval_product(
    left: Sequence[Sequence[object]], right: Sequence[Sequence[Interval]]
) -> IntervalMatrix:
    """Return an enclosure of a matrix product.

    References:
        [EQ-VER-INT-001]. Products and sums of intervals are evaluated.

    """
    columns = tuple(zip(*right, strict=True))
    return tuple(tuple(interval_dot(row, c) for c in columns) for row in left)


@_source("REF-HIGHAM-2002", where=None, relation="background")
def approximate_inverse(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the inverse in floating point, without any guarantee.

    Gauss-Jordan elimination with row pivoting on a matrix whose rows are
    scaled by powers of two.

    Raises:
        VerificationError: If a pivot is zero.

    References:
        [REF-HIGHAM-2002]. No error bound is evaluated.

    """
    n = len(rows)
    work = []
    for i, row in enumerate(rows):
        size = max(map(abs, row))
        if size == 0.0 or not math.isfinite(size):
            raise VerificationError("the matrix is singular or not finite")
        scale = math.ldexp(1.0, -math.frexp(size)[1])
        work.append(
            [*(v * scale for v in row), *(scale if j == i else 0.0 for j in range(n))]
        )
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(work[i][k]))
        lead = work[pivot][k]
        if lead == 0.0:
            raise VerificationError("the matrix is singular in floating point")
        work[k], work[pivot] = work[pivot], work[k]
        top = [v / lead for v in work[k]]
        work[k] = top
        for i in range(n):
            factor = work[i][k]
            if i != k and factor != 0.0:
                work[i] = [a - factor * b for a, b in zip(work[i], top, strict=True)]
    return [row[n:] for row in work]


@_source("REF-RUMP-2010", where=None, relation="background")
def midpoints(matrix: Sequence[Sequence[Interval]]) -> list[list[float]]:
    """Return the matrix of midpoints.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    return [[v.midpoint for v in row] for row in matrix]


@_equation("EQ-VER-LIN-001")
@_source("REF-RUMP-2010", where="Section 10", relation="background")
def contract(
    residual: Sequence[Interval], defect: Sequence[Sequence[Interval]]
) -> IntervalVector:
    """Return a box ``X`` with ``z + C X`` in the interior of ``X``.

    The box is enlarged a little before every test, so that a contraction is
    recognized after a few steps.

    Args:
        residual: The interval vector ``z``.
        defect: The interval matrix ``C``.

    Raises:
        VerificationError: If no such box is found.

    Equation:
        [EQ-VER-LIN-001].

    References:
        [EQ-VER-LIN-001], [REF-RUMP-2010, Section 10].

    """
    box = tuple(residual)
    for _ in range(_TRIES):
        larger = tuple(v.inflate(0.1, 1e-300) for v in box)
        # The argument needs a bounded box.
        if any(math.isinf(v.magnitude) for v in larger):
            break
        box = tuple(
            z + interval_dot(row, larger)
            for z, row in zip(residual, defect, strict=True)
        )
        if all(a.interior_contains(b) for a, b in zip(larger, box, strict=True)):
            return box
    raise VerificationError(
        "the enclosure does not contract: the system is singular, badly "
        "conditioned or has intervals that are too wide"
    )


@_equation("EQ-VER-LIN-001")
def _defect(
    inverse: Sequence[Sequence[float]], matrix: Sequence[Sequence[Interval]]
) -> IntervalMatrix:
    """Return an enclosure of ``I - R A``.

    References:
        [EQ-VER-LIN-001]. The matrix is evaluated.

    """
    product = interval_product(inverse, matrix)
    return tuple(
        tuple((1.0 if i == j else 0.0) - v for j, v in enumerate(row))
        for i, row in enumerate(product)
    )


@_equation("EQ-VER-LIN-001")
@_source("REF-RUMP-2010", where="Section 10", relation="background")
def verified_solve(
    matrix: Sequence[Sequence[object]], right_hand_side: Sequence[object]
) -> IntervalVector:
    """Return a box that contains the solution of ``A x = b``.

    Args:
        matrix: Square matrix of numbers or intervals.
        right_hand_side: Vector of numbers or intervals.

    Returns:
        One interval per unknown. For every matrix and right-hand side inside
        the given intervals the system has exactly one solution, and it lies in
        the box.

    Raises:
        VerificationError: If the matrix cannot be proved nonsingular.
        ValueError: If the shapes do not agree.
        TypeError: If an entry is not a number or an interval.

    Equation:
        [EQ-VER-LIN-001].

    References:
        [EQ-VER-LIN-001], [REF-RUMP-2010, Section 10].

    """
    a = interval_matrix(matrix, "matrix")
    b = _interval_vector(right_hand_side, "right_hand_side")
    if len(a) != len(a[0]) or len(b) != len(a):
        raise ValueError("verified_solve needs a square matrix and a matching vector")
    inverse = approximate_inverse(midpoints(a))
    middle = [v.midpoint for v in b]
    guess = [sum(r * v for r, v in zip(row, middle, strict=True)) for row in inverse]
    for _ in range(2):
        rest = [v - interval_dot(guess, row) for v, row in zip(b, a, strict=True)]
        step = [
            sum(r * v.midpoint for r, v in zip(row, rest, strict=True))
            for row in inverse
        ]
        guess = [g + s for g, s in zip(guess, step, strict=True)]
    rest = [v - interval_dot(guess, row) for v, row in zip(b, a, strict=True)]
    residual = [interval_dot(row, rest) for row in inverse]
    box = contract(residual, _defect(inverse, a))
    return tuple(g + v for g, v in zip(guess, box, strict=True))


@_equation("EQ-VER-LIN-001")
@_source("REF-RUMP-2010", where="Section 10", relation="background")
def verified_inverse(matrix: Sequence[Sequence[object]]) -> IntervalMatrix:
    """Return an enclosure of the inverse matrix.

    With ``C = I - R A`` and ``||C|| <= c < 1`` in the maximum norm, ``A^(-1) -
    R = (I - C)^(-1) C R`` is at most ``c / (1 - c)`` times the largest entry
    of the column of ``R``.

    Args:
        matrix: Square matrix of numbers or intervals.

    Returns:
        A matrix of intervals.

    Raises:
        VerificationError: If the matrix cannot be proved nonsingular.
        ValueError: If the matrix is not square.

    Equation:
        [EQ-VER-LIN-001].

    References:
        [EQ-VER-LIN-001], [REF-RUMP-2010, Section 10].

    """
    a = interval_matrix(matrix, "matrix")
    if len(a) != len(a[0]):
        raise ValueError("verified_inverse needs a square matrix")
    inverse = approximate_inverse(midpoints(a))
    norm = matrix_norm(_defect(inverse, a))
    if not norm < 1.0:
        raise VerificationError("the matrix cannot be proved nonsingular")
    factor = Interval(norm) / (1.0 - Interval(norm))
    columns = [
        (factor * max(abs(row[j]) for row in inverse)).hi for j in range(len(a))
    ]
    return tuple(
        tuple(v + _make(-c, c) for v, c in zip(row, columns, strict=True))
        for row in inverse
    )


@_equation("EQ-VER-INT-001")
def matrix_norm(matrix: Sequence[Sequence[Interval]]) -> float:
    """Return an upper bound of the maximum row sum of absolute values.

    References:
        [EQ-VER-INT-001]. Sums of interval magnitudes are evaluated.

    """
    largest = 0.0
    for row in matrix:
        total = _make(0.0, 0.0)
        for v in row:
            total = total + v.magnitude
        largest = max(largest, total.hi)
    return largest


@_equation("EQ-VER-LIN-002")
@_source("REF-HIGHAM-2002", where="Theorem 10.3", relation="background")
def _cholesky_runs(rows: Sequence[Sequence[float]], shift: float) -> bool:
    """Tell whether a floating-point Cholesky factorization of ``A - s I`` ends.

    References:
        [EQ-VER-LIN-002], [REF-HIGHAM-2002, Theorem 10.3].

    """
    lower: list[list[float]] = []
    for i, row in enumerate(rows):
        new: list[float] = []
        for j in range(i):
            head = sum(map(float.__mul__, new, lower[j]))
            new.append((row[j] - head) / lower[j][j])
        pivot = row[i] - shift - sum(v * v for v in new)
        if not pivot > 0.0 or not math.isfinite(pivot):
            return False
        new.append(math.sqrt(pivot))
        lower.append(new)
    return True


@_equation("EQ-VER-LIN-002")
@_source("REF-HIGHAM-2002", where="Theorem 10.3", relation="background")
@_source("REF-RUMP-2010", where=None, relation="background")
def smallest_eigenvalue_bound(
    matrix: Sequence[Sequence[object]], estimate: float | None = None
) -> float:
    """Return a proved lower bound of the smallest eigenvalue.

    If the Cholesky factorization of ``A - s I`` runs to the end in floating
    point, the computed factor is the exact one of a matrix that differs by at
    most ``g d d'`` with ``d_i^2 = a_ii - s`` and ``g = (n + 1) u / (1 - (2 n + 2)
    u)``. That matrix is positive semidefinite, so the eigenvalues of ``A`` are
    at least ``s - g trace(A - s I)``. A bisection finds a large ``s``.

    Args:
        matrix: Symmetric matrix of numbers or intervals. Only the lower
            triangle is read; for intervals the bound holds for every symmetric
            matrix inside them.
        estimate: A guess of the smallest eigenvalue, which saves the search.

    Returns:
        The bound. A positive value proves that the matrix is positive
        definite; a negative one proves nothing about the sign.

    Raises:
        ValueError: If the matrix is not square.

    Equation:
        [EQ-VER-LIN-002].

    References:
        [EQ-VER-LIN-002], [REF-HIGHAM-2002, Theorem 10.3], [REF-RUMP-2010].

    """
    if estimate is not None:
        known_number(estimate, "estimate")
    a = interval_matrix(matrix, "matrix")
    n = len(a)
    if n != len(a[0]):
        raise ValueError("a symmetric matrix must be square")
    middle = [[a[i][j].midpoint for j in range(i + 1)] for i in range(n)]
    full = [[a[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]
    # The distance of any matrix in the intervals from the midpoints, with the
    # products that underflow in the factorization.
    radius = matrix_norm([[_make(0.0, v.radius + 1e-320) for v in row] for row in full])
    size = matrix_norm([[_make(0.0, abs(v.midpoint)) for v in row] for row in full])
    if size == 0.0:
        return -radius
    gamma = Interval((n + 2) * _UNIT) / (1.0 - Interval((2 * n + 4) * _UNIT))

    @_equation("EQ-VER-LIN-002")
    def proved(shift: float) -> float:
        """Return the bound that a completed factorization at ``shift`` gives.

        References:
            [EQ-VER-LIN-002]. The bound of the backward error is evaluated.

        """
        trace = _make(0.0, 0.0)
        for i in range(n):
            # The rounding of a_ii - s is part of the error of the factor.
            trace = trace + abs(middle[i][i] - Interval(shift))
        return (Interval(shift) - gamma * trace - radius).lo

    best = -math.inf
    if estimate is not None and math.isfinite(estimate):
        slack = 16.0 * n * _UNIT * size
        for _ in range(12):
            if _cholesky_runs(middle, estimate - slack):
                return proved(estimate - slack)
            slack *= 8.0
    low, high = -size * (1.0 + 1e-10), min(row[-1] for row in middle)
    for _ in range(60):
        middle_shift = 0.5 * (low + high)
        if _cholesky_runs(middle, middle_shift):
            low = middle_shift
            best = max(best, proved(low))
        else:
            high = middle_shift
        if high - low <= 1e-14 * size:
            break
    return best if math.isfinite(best) else proved(-2.0 * size)


@dataclass(frozen=True, slots=True)
class VerifiedEigenpair:
    """A simple eigenvalue with its eigenvector, both enclosed.

    Attributes:
        real: Enclosure of the real part of the eigenvalue.
        imaginary: Enclosure of its imaginary part; ``[0, 0]`` for a real one.
        vector: Real part of the eigenvector.
        vector_imaginary: Imaginary part; empty for a real eigenvalue.
        pivot: Component of the vector that was fixed at one.

    References:
        [EQ-VER-LIN-003], [REF-RUMP-2010].

    """

    real: Interval
    imaginary: Interval
    vector: IntervalVector
    vector_imaginary: IntervalVector
    pivot: int

    @property
    @_equation("EQ-VER-LIN-003")
    def modulus(self) -> Interval:
        """Return an enclosure of the absolute value of the eigenvalue.

        References:
            [EQ-VER-LIN-003]. The modulus is evaluated.

        """
        if self.imaginary == Interval(0):
            return abs(self.real)
        square: Interval = self.real.square() + self.imaginary.square()
        return square**0.5


@_equation("EQ-VER-LIN-003")
@_source("REF-RUMP-2010", where="Section 13.2", relation="background")
def verified_eigenpair(
    matrix: Sequence[Sequence[object]],
    eigenvalue: complex,
    vector: Sequence[complex],
) -> VerifiedEigenpair:
    """Prove a simple eigenvalue near an approximate one.

    The unknowns are the eigenvalue and all components of the vector except
    the largest, which is fixed at one. The system is quadratic, and its
    derivative is nonsingular exactly when the eigenvalue is simple.

    Args:
        matrix: Real square matrix of numbers or intervals.
        eigenvalue: Approximate eigenvalue.
        vector: Approximate eigenvector.

    Returns:
        The enclosure. Every matrix inside the intervals has exactly one
        eigenpair there, with the fixed component equal to one.

    Raises:
        VerificationError: If the proof fails, for example for a multiple
            eigenvalue.
        ValueError: If the shapes do not agree.

    Equation:
        [EQ-VER-LIN-003].

    References:
        [EQ-VER-LIN-003], [REF-RUMP-2010, Section 13.2].

    """
    a = interval_matrix(matrix, "matrix")
    n = len(a)
    if n != len(a[0]) or len(vector) != n:
        raise ValueError("a square matrix and a vector of its size are needed")
    pivot = max(range(n), key=lambda i: abs(vector[i]))
    if vector[pivot] == 0:
        raise ValueError("the eigenvector must not be zero")
    v = [complex(x) / complex(vector[pivot]) for x in vector]
    v[pivot] = 1.0 + 0.0j
    value = complex(eigenvalue)
    is_real = abs(value.imag) <= 1e-12 * max(abs(value), 1e-300) and all(
        abs(x.imag) <= 1e-8 for x in v
    )
    parts = 1 if is_real else 2
    others = [i for i in range(n) if i != pivot]
    # Unknowns: (Re v_i, Im v_i for i != pivot, Re lambda, Im lambda).
    size = parts * n
    x = [c for i in others for c in (v[i].real, v[i].imag)[:parts]]
    x += [value.real, value.imag][:parts]

    @_equation("EQ-VER-LIN-003")
    def unpack(u: Sequence[Interval]) -> tuple[list[list[Interval]], list[Interval]]:
        """Return the vector and the eigenvalue as lists of real parts.

        References:
            [EQ-VER-LIN-003]. The fixed component is inserted.

        """
        one = [_make(1.0, 1.0), _make(0.0, 0.0)][:parts]
        rows = [list(u[parts * k : parts * (k + 1)]) for k in range(n - 1)]
        rows.insert(pivot, one)
        return rows, list(u[parts * (n - 1) :])

    @_equation("EQ-VER-LIN-003")
    def residual(u: Sequence[Interval]) -> list[Interval]:
        """Return an enclosure of ``A v - lambda v``.

        References:
            [EQ-VER-LIN-003]. The residual is evaluated.

        """
        w, lam = unpack(u)
        out = []
        for i in range(n):
            for part in range(parts):
                total = interval_dot(a[i], [row[part] for row in w])
                if parts == 1:
                    total = total - lam[0] * w[i][0]
                elif part == 0:
                    total = total - lam[0] * w[i][0] + lam[1] * w[i][1]
                else:
                    total = total - lam[0] * w[i][1] - lam[1] * w[i][0]
                out.append(total)
        return out

    @_equation("EQ-VER-LIN-003")
    def derivative(u: Sequence[Interval]) -> list[list[Interval]]:
        """Return an enclosure of the derivative of the residual.

        References:
            [EQ-VER-LIN-003]. The derivative is evaluated.

        """
        w, lam = unpack(u)
        zero = _make(0.0, 0.0)
        rows = []
        for i in range(n):
            for part in range(parts):
                row = []
                for j in others:
                    entry = a[i][j] - (lam[0] if i == j else zero)
                    turn = lam[1] if i == j and parts == 2 else zero
                    if parts == 1:
                        row.append(entry)
                    else:
                        row += [entry, turn] if part == 0 else [-turn, entry]
                if parts == 1:
                    row.append(-w[i][0])
                elif part == 0:
                    row += [-w[i][0], w[i][1]]
                else:
                    row += [-w[i][1], -w[i][0]]
                rows.append(row)
        return rows

    points = [_make(c, c) for c in x]
    for _ in range(3):
        inverse = approximate_inverse(midpoints(derivative(points)))
        rest = [r.midpoint for r in residual(points)]
        x = [
            c - sum(p * q for p, q in zip(row, rest, strict=True))
            for c, row in zip(x, inverse, strict=True)
        ]
        points = [_make(c, c) for c in x]
    inverse = approximate_inverse(midpoints(derivative(points)))
    z = [-interval_dot(row, residual(points)) for row in inverse]
    box = tuple(z)
    for _ in range(_TRIES):
        larger = tuple(b.inflate(0.1, 1e-300) for b in box)
        # The mean-value form needs the derivative on a box with the centre.
        slope = derivative([c + b.hull(0.0) for c, b in zip(x, larger, strict=True)])
        defect = _defect(inverse, slope)
        box = tuple(
            c + interval_dot(row, larger) for c, row in zip(z, defect, strict=True)
        )
        if all(p.interior_contains(q) for p, q in zip(larger, box, strict=True)):
            break
    else:
        raise VerificationError(
            "the eigenvalue cannot be proved simple; it may be multiple or its "
            "matrix entries too wide"
        )
    found = [c + b for c, b in zip(x, box, strict=True)]
    assert len(found) == size
    w, lam = unpack(found)
    return VerifiedEigenpair(
        real=lam[0],
        imaginary=lam[1] if parts == 2 else _make(0.0, 0.0),
        vector=tuple(row[0] for row in w),
        vector_imaginary=tuple(row[1] for row in w) if parts == 2 else (),
        pivot=pivot,
    )
