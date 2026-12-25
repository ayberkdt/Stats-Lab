"""The triangular form of a matrix that keeps lengths, and spaces that a matrix keeps.

Every square matrix is ``A = Q T Q*`` with a unitary matrix ``Q`` and an upper
triangular matrix ``T`` whose diagonal contains the eigenvalues. Unlike eigenvectors
this form always exists, and rounding errors stay as small as those of a change of ``A``
in the last digits. It is the start of all functions of matrices in this package.

Main entry points:
    ``schur_form``: ``Q`` and ``T``, with the eigenvalues in a wanted order.
    ``spectral_projector``: the projection on the space that belongs to some
    eigenvalues.

Assumptions:
    Dense matrices with up to some dozens of rows; the cost grows with the third power.

Common pitfalls:
    - ``T`` is complex for real matrices with complex eigenvalues.
    - The eigenvalues of a matrix that is far from normal can be wrong by much more than
      rounding errors. ``pseudospectral_abscissa`` measures this.

References:
    [EQ-SPEC-SCHUR-001], [EQ-SPEC-SCHUR-002], [REF-GOLUB-VANLOAN-2013],
    [REF-BARTELS-STEWART-1972], [REF-KATO-1995].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.spectral import _matrices as m

__all__ = ["SchurForm", "schur_form", "spectral_projector"]

Rows = list[list[complex]]

_SWEEPS = 60


@dataclass(frozen=True)
class SchurForm:
    """``A = Q T Q*`` with a unitary ``Q`` and an upper triangular ``T``.

    Args:
        unitary: The matrix ``Q``.
        triangular: The matrix ``T``.

    References:
        [EQ-SPEC-SCHUR-001], [REF-GOLUB-VANLOAN-2013].

    """

    unitary: tuple[tuple[complex, ...], ...]
    triangular: tuple[tuple[complex, ...], ...]

    @property
    @_equation("EQ-SPEC-SCHUR-001")
    def eigenvalues(self) -> tuple[complex, ...]:
        """Return the eigenvalues in the order of the diagonal.

        References:
            [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

        """
        return tuple(row[i] for i, row in enumerate(self.triangular))

    @property
    @_equation("EQ-SPEC-SCHUR-001")
    def departure(self) -> float:
        """Return the size of ``T`` above its diagonal; zero for normal matrices.

        References:
            [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

        """
        return math.hypot(
            *(
                p
                for i, row in enumerate(self.triangular)
                for v in row[i + 1 :]
                for p in (v.real, v.imag)
            ),
            0.0,
        )


@_equation("EQ-SPEC-SCHUR-001")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def schur_form(
    matrix: Sequence[Sequence[Any]],
    *,
    first: Callable[[complex], bool] | None = None,
) -> SchurForm:
    """Return the form ``A = Q T Q*``.

    Args:
        matrix: A square matrix.
        first: If given, eigenvalues for which it is true come first on the diagonal.

    Raises:
        ArithmeticError: If the iteration does not converge.

    References:
        [EQ-SPEC-SCHUR-001], [REF-GOLUB-VANLOAN-2013].

    """
    t, q = triangularized(m.checked(matrix))
    if first is not None:
        ordered(t, q, [0 if first(t[i][i]) else 1 for i in range(len(t))])
    return SchurForm(tuple(map(tuple, q)), tuple(map(tuple, t)))


@_equation("EQ-SPEC-SCHUR-002")
@_source("REF-KATO-1995", where=None, relation="background")
@_source("REF-BARTELS-STEWART-1972", where=None, relation="background")
def spectral_projector(
    matrix: Sequence[Sequence[Any]], inside: Callable[[complex], bool]
) -> tuple[tuple[Any, ...], ...]:
    """Return the projection on the space of some eigenvalues along that of the others.

    With the eigenvalues in the left half of the plane this is the projection on the
    motions that decay.

    Args:
        matrix: A square matrix.
        inside: Whether an eigenvalue belongs to the space.

    Raises:
        ArithmeticError: If eigenvalues inside and outside are too close.

    References:
        [EQ-SPEC-SCHUR-002], [REF-KATO-1995], [REF-BARTELS-STEWART-1972].

    """
    rows = m.checked(matrix)
    n = len(rows)
    t, q = triangularized(rows)
    ranks = [0 if inside(t[i][i]) else 1 for i in range(n)]
    ordered(t, q, ranks)
    k = ranks.count(0)
    if k in (0, n):
        value = m.unit(n) if k else m.scaled(m.unit(n), 0.0)
        return m.as_result(value, m.is_real(matrix))
    # T = [[A, C], [0, B]]: the projection is [[I, X], [0, 0]] with A X - X B = C.
    a = [row[:k] for row in t[:k]]
    b = [row[k:] for row in t[k:]]
    c = [row[k:] for row in t[:k]]
    x = triangular_sylvester(a, b, c)
    middle = [
        [*(1.0 if i == j else 0.0 for j in range(k)), *x[i]] for i in range(k)
    ] + [[0.0] * n for _ in range(n - k)]
    found = m.product(m.product(q, middle), m.adjoint(q))
    real = m.is_real(matrix) and _symmetric_choice(t, k)
    return m.as_result(found, real)


@_equation("EQ-SPEC-SCHUR-001")
def triangularized(rows: Rows) -> tuple[Rows, Rows]:
    """Return ``T`` and ``Q`` from reflections and shifted steps with rotations.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    n = len(rows)
    h = [list(row) for row in rows]
    q = m.unit(n)
    scale = m.size(h)
    if scale == 0.0:
        return h, q
    _hessenberg(h, q)
    low = m.UNIT * 2.0
    top = n - 1
    count = 0
    while top > 0:
        for k in range(1, top + 1):
            near = abs(h[k - 1][k - 1]) + abs(h[k][k])
            if abs(h[k][k - 1]) <= low * (near or scale):
                h[k][k - 1] = 0.0j
        if h[top][top - 1] == 0.0:
            top -= 1
            count = 0
            continue
        start = top - 1
        while start > 0 and h[start][start - 1] != 0.0:
            start -= 1
        count += 1
        if count > _SWEEPS:
            raise ArithmeticError("the iteration for the eigenvalues did not converge")
        shift = _shift(h, top)
        if count % 12 == 0:
            # A shift out of the usual row breaks rare cycles.
            shift = h[top][top] + 1.5 * abs(h[top][top - 1])
        _step(h, q, start, top, shift)
    for i in range(n):
        for j in range(i):
            h[i][j] = 0.0j
    return h, q


@_equation("EQ-SPEC-SCHUR-001")
def _hessenberg(h: Rows, q: Rows) -> None:
    """Make all entries below the first subdiagonal zero with reflections.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    n = len(h)
    for k in range(n - 2):
        v = [h[i][k] for i in range(k + 1, n)]
        rest = m.length(v[1:])
        if rest == 0.0:
            continue
        size = math.hypot(abs(v[0]), rest)
        phase = v[0] / abs(v[0]) if v[0] else 1.0 + 0.0j
        v[0] += phase * size
        norm = m.length(v)
        v = [x / norm for x in v]
        back = [x.conjugate() for x in v]
        for j in range(k, n):
            share = 2.0 * sum(b * h[k + 1 + i][j] for i, b in enumerate(back))
            for i, x in enumerate(v):
                h[k + 1 + i][j] -= share * x
        for rows in (h, q):
            for row in rows:
                share = 2.0 * sum(x * row[k + 1 + i] for i, x in enumerate(v))
                for i, b in enumerate(back):
                    row[k + 1 + i] -= share * b
        h[k + 1][k] = -phase * size
        for i in range(k + 2, n):
            h[i][k] = 0.0j


@_equation("EQ-SPEC-SCHUR-001")
def _shift(h: Rows, top: int) -> complex:
    """Return the eigenvalue of the last block of two rows that is nearer to the end.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    a, b = h[top - 1][top - 1], h[top - 1][top]
    c, d = h[top][top - 1], h[top][top]
    half = 0.5 * (a - d)
    root = cmath.sqrt(half * half + b * c)
    if (half.conjugate() * root).real < 0.0:
        root = -root
    lower = half + root
    return d - b * c / lower if lower else d


@_equation("EQ-SPEC-SCHUR-001")
def _step(h: Rows, q: Rows, start: int, top: int, shift: complex) -> None:
    """Do one step ``H - s = Q R, H <- R Q + s`` with rotations.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    n = len(h)
    turns = []
    for i in range(start, top + 1):
        h[i][i] -= shift
    for k in range(start, top):
        c, s = _rotation(h[k][k], h[k + 1][k])
        turns.append((c, s))
        upper, lower = h[k], h[k + 1]
        back = s.conjugate()
        for j in range(k, n):
            x, y = upper[j], lower[j]
            upper[j] = c * x + back * y
            lower[j] = c * y - s * x
        lower[k] = 0.0j
    for k, (c, s) in enumerate(turns, start):
        back = s.conjugate()
        for i in range(min(k + 2, top + 1)):
            row = h[i]
            x, y = row[k], row[k + 1]
            row[k] = c * x + s * y
            row[k + 1] = c * y - back * x
        for row in q:
            x, y = row[k], row[k + 1]
            row[k] = c * x + s * y
            row[k + 1] = c * y - back * x
    for i in range(start, top + 1):
        h[i][i] += shift


@_equation("EQ-SPEC-SCHUR-001")
def _rotation(a: complex, b: complex) -> tuple[float, complex]:
    """Return ``c`` and ``s`` with ``(c a + s* b, c b - s a) = (r, 0)``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    size = math.hypot(abs(a), abs(b))
    if size == 0.0:
        return 1.0, 0.0j
    if a == 0.0:
        return 0.0, b / abs(b)
    c = abs(a) / size
    return c, b * (a.conjugate() / abs(a)) / size


@_equation("EQ-SPEC-SCHUR-001")
def ordered(t: Rows, q: Rows, ranks: list[int]) -> None:
    """Exchange neighbours on the diagonal until their ranks increase, in place.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    n = len(t)
    for stop in range(1, n):
        for k in range(stop, 0, -1):
            if ranks[k - 1] <= ranks[k]:
                break
            _exchanged(t, q, k - 1)
            ranks[k - 1], ranks[k] = ranks[k], ranks[k - 1]


@_equation("EQ-SPEC-SCHUR-001")
def _exchanged(t: Rows, q: Rows, k: int) -> None:
    """Exchange two neighbours on the diagonal with one rotation.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    n = len(t)
    first, second = t[k][k], t[k + 1][k + 1]
    c, s = _rotation(t[k][k + 1], second - first)
    back = s.conjugate()
    for j in range(k, n):
        x, y = t[k][j], t[k + 1][j]
        t[k][j] = c * x + back * y
        t[k + 1][j] = c * y - s * x
    for rows, stop in ((t, k + 2), (q, n)):
        for row in rows[:stop]:
            x, y = row[k], row[k + 1]
            row[k] = c * x + s * y
            row[k + 1] = c * y - back * x
    t[k][k], t[k + 1][k + 1] = second, first
    t[k + 1][k] = 0.0j


@_equation("EQ-SPEC-SCHUR-002")
def triangular_sylvester(a: Rows, b: Rows, c: Rows) -> Rows:
    """Return ``X`` with ``A X - X B = C`` for upper triangular ``A`` and ``B``.

    References:
        [EQ-SPEC-SCHUR-002]. No other equation is evaluated.

    """
    p, r = len(a), len(b)
    x = [[0.0j] * r for _ in range(p)]
    for j in range(r):
        column = [b[k][j] for k in range(j)]
        for i in range(p - 1, -1, -1):
            rest = c[i][j] - sum(a[i][k] * x[k][j] for k in range(i + 1, p))
            rest += sum(x[i][k] * v for k, v in enumerate(column))
            gap = a[i][i] - b[j][j]
            if gap == 0.0:
                raise ArithmeticError("two eigenvalues that must differ are equal")
            x[i][j] = rest / gap
    return x


@_equation("EQ-SPEC-SCHUR-002")
def _symmetric_choice(t: Rows, k: int) -> bool:
    """Return whether the first eigenvalues contain the conjugates of all of them.

    References:
        [EQ-SPEC-SCHUR-002]. No other equation is evaluated.

    """
    chosen = [t[i][i] for i in range(k)]
    scale = max(abs(t[i][i]) for i in range(len(t)))
    rest = list(chosen)
    for v in chosen:
        near = min(rest, key=lambda w: abs(w - v.conjugate()), default=None)
        if near is None or abs(near - v.conjugate()) > 1e-6 * scale:
            return False
        rest.remove(near)
    return True
