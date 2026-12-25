"""Matrix equations for full matrices, through triangular forms.

References:
    [REF-GOLUB-NASH-VAN-LOAN-1979], [REF-HAMMARLING-1982], [REF-SIMONCINI-2016].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.matrix_equations.columns import small_solution
from uncertis.numerics.spectral.schur import triangular_sylvester, triangularized

Matrix = Sequence[Sequence[Any]]
_T = TypeVar("_T")
Work = list[list[complex]]

UNIT = 2.0**-53


@dataclass(frozen=True)
class MatrixSolution:
    """The solution of a linear equation for a matrix.

    Args:
        solution: ``X``.
        residual: Norm of the residual divided by the size of its terms.
        separation: Estimate of the smallest ``|L(X)|/|X|`` for the linear map ``L`` of
            the equation. A change of the right-hand side by ``d`` changes the solution
            by up to ``d/separation``.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """

    solution: tuple[tuple[Any, ...], ...]
    residual: float
    separation: float


@_equation("EQ-MATEQ-SYL-001")
@_source("REF-GOLUB-NASH-VAN-LOAN-1979", where=None, relation="background")
def solve_sylvester(a: Matrix, b: Matrix, c: Matrix) -> MatrixSolution:
    """Solve ``A X + X B = C``.

    Args:
        a: Square matrix ``A``.
        b: Square matrix ``B``.
        c: Right-hand side with the rows of ``A`` and the columns of ``B``.

    Raises:
        ValueError: If shapes do not fit, or if ``A`` and ``-B`` share an eigenvalue.

    References:
        [EQ-MATEQ-SYL-001], [REF-GOLUB-NASH-VAN-LOAN-1979]. No other equation is
        evaluated.

    """
    left, right, goal = _checked(a, "a"), _checked(b, "b"), _fitting(c, a, b)
    t, q = triangularized(left)
    r, u = triangularized([[-v for v in row] for row in right])
    r_turned = _reversed(r)
    t_turned = _reversed(t)

    @_equation("EQ-MATEQ-SYL-001")
    def solve(rows: Work) -> Work:
        """Return the solution for one right-hand side in triangular coordinates.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return triangular_sylvester(t, r, rows)

    @_equation("EQ-MATEQ-SYL-001")
    def back(rows: Work) -> Work:
        """Return the solution of the adjoint equation ``T* Y - Y R* = D``.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        # Reversing rows and columns makes the adjoint matrices upper triangular.
        found = triangular_sylvester(t_turned, r_turned, _flipped(rows))
        return _flipped(found)

    @_equation("EQ-MATEQ-SYL-001")
    def image(x: Work) -> Work:
        """Return ``A X + X B``.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return _sum(_product(left, x), _product(x, right))

    return _refined(
        solve,
        back,
        image,
        goal,
        q,
        u,
        _size(left) + _size(right),
        _is_real(a) and _is_real(b) and _is_real(c),
        "A and -B have a common eigenvalue",
    )


@_equation("EQ-MATEQ-SYL-001")
@_source("REF-SIMONCINI-2016", where=None, relation="background")
def solve_stein(a: Matrix, b: Matrix, c: Matrix) -> MatrixSolution:
    """Solve ``X - A X B = C``.

    With ``B = A'`` this is the equation of the stationary covariance of
    ``x+ = A x + w``.

    Args:
        a: Square matrix ``A``.
        b: Square matrix ``B``.
        c: Right-hand side with the rows of ``A`` and the columns of ``B``.

    Raises:
        ValueError: If shapes do not fit, or if two eigenvalues of ``A`` and ``B`` have
            the product one.

    References:
        [EQ-MATEQ-SYL-001], [REF-SIMONCINI-2016]. No other equation is evaluated.

    """
    left, right, goal = _checked(a, "a"), _checked(b, "b"), _fitting(c, a, b)
    t, q = triangularized(left)
    r, u = triangularized(right)
    t_turned, r_turned = _reversed(t), _reversed(r)

    @_equation("EQ-MATEQ-SYL-001")
    def solve(rows: Work) -> Work:
        """Return the solution for one right-hand side in triangular coordinates.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return _triangular_stein(t, r, rows)

    @_equation("EQ-MATEQ-SYL-001")
    def back(rows: Work) -> Work:
        """Return the solution of the adjoint equation ``Y - T* Y R* = D``.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return _flipped(_triangular_stein(t_turned, r_turned, _flipped(rows)))

    @_equation("EQ-MATEQ-SYL-001")
    def image(x: Work) -> Work:
        """Return ``X - A X B``.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return _sum(x, _product(_product(left, x), right), -1.0)

    return _refined(
        solve,
        back,
        image,
        goal,
        q,
        u,
        1.0 + _size(left) * _size(right),
        _is_real(a) and _is_real(b) and _is_real(c),
        "two eigenvalues of A and B have the product one",
    )


@_equation("EQ-MATEQ-LYAP-001")
@_source("REF-HAMMARLING-1982", where=None, relation="background")
def lyapunov_factor(
    state: Matrix, inputs: Matrix, *, mass: Matrix | None = None
) -> tuple[tuple[float, ...], ...]:
    """Return a triangular ``L`` with ``X = L L'`` and ``A X M' + M X A' + B B' = 0``.

    The factor is computed without ``X``, so small singular values of it are accurate
    although their squares would be lost in ``X``.

    Args:
        state: The stable matrix ``A``.
        inputs: The matrix ``B``.
        mass: The matrix ``M``; the unit matrix if it is left out.

    Raises:
        ValueError: If shapes do not fit or ``A`` is not stable.

    References:
        [EQ-MATEQ-LYAP-001], [REF-HAMMARLING-1982]. No other equation is evaluated.

    """
    return StableForm(state, mass).reached(inputs)


class StableForm:
    """The triangular form of a stable system, for several equations of Lyapunov.

    ``M^(-1) A = Q T Q*``. The transposed matrix has the form ``J T* J`` in the
    coordinates ``Q J``, where ``J`` reverses the order.

    References:
        [EQ-MATEQ-LYAP-001], [REF-HAMMARLING-1982]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LYAP-001")
    def __init__(self, state: Matrix, mass: Matrix | None = None) -> None:
        """Compute the form.

        Raises:
            ValueError: If shapes do not fit or an eigenvalue is not stable.

        References:
            [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

        """
        rows = [[float(v) for v in row] for row in state]
        self.size = n = len(rows)
        if not n or any(len(row) != n for row in rows):
            raise ValueError("the state matrix must be square")
        self.mass = None if mass is None else [[float(v) for v in r] for r in mass]
        if self.mass is not None:
            if len(self.mass) != n or any(len(row) != n for row in self.mass):
                raise ValueError("the mass matrix does not fit")
            columns = [
                small_solution(self.mass, [row[j] for row in rows]) for j in range(n)
            ]
            rows = [list(row) for row in zip(*columns, strict=True)]
        self.triangular, self.unitary = triangularized(
            _checked(rows, "the state matrix")
        )
        worst = max(self.triangular[k][k].real for k in range(n))
        if worst >= -4.0 * n * UNIT * _size(self.triangular):
            raise ValueError("the matrix has an eigenvalue that is not stable")

    @_equation("EQ-MATEQ-LYAP-001")
    def joined(self, other: StableForm) -> StableForm:
        """Return the form of two systems side by side.

        References:
            [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

        """
        n, m = self.size, other.size
        found = object.__new__(StableForm)
        found.size = n + m
        found.triangular = _beside(self.triangular, other.triangular, 0.0j)
        found.unitary = _beside(self.unitary, other.unitary, 0.0j)
        found.mass = None
        if self.mass is not None or other.mass is not None:
            first, second = (
                form.mass
                or [[float(i == j) for j in range(form.size)] for i in range(form.size)]
                for form in (self, other)
            )
            found.mass = _beside(first, second, 0.0)
        return found

    @_equation("EQ-MATEQ-LYAP-001")
    def reached(self, inputs: Matrix) -> tuple[tuple[float, ...], ...]:
        """Return ``L`` with ``X = L L'`` and ``A X M' + M X A' + B B' = 0``.

        References:
            [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

        """
        block = self._block(inputs)
        if self.mass is not None:
            columns = [
                small_solution(self.mass, [row[j] for row in block])
                for j in range(len(block[0]))
            ]
            block = [list(row) for row in zip(*columns, strict=True)]
        start = _product(_adjoint(self.unitary), _checked_rows(block))
        return triangle(_real(self.unitary, _steps(self.triangular, start)))

    @_equation("EQ-MATEQ-LYAP-001")
    def seen(self, outputs: Matrix) -> tuple[tuple[float, ...], ...]:
        """Return ``L`` with ``X = L L'`` and ``A' X M + M' X A + C' C = 0``.

        References:
            [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

        """
        block = self._block([*zip(*outputs, strict=True)])
        turned = [row[::-1] for row in self.unitary]
        start = _product(_adjoint(turned), _checked_rows(block))
        columns = _real(turned, _steps(_reversed(self.triangular), start))
        if self.mass is not None:
            # ``M' X M`` solves the equation for ``M^(-1) A``.
            flipped = [list(row) for row in zip(*self.mass, strict=True)]
            columns = [small_solution(flipped, c) for c in columns]
        return triangle(columns)

    @_equation("EQ-MATEQ-LYAP-001")
    def _block(self, rows: Matrix) -> list[list[float]]:
        """Return the matrix of inputs or outputs with one row per state.

        References:
            [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

        """
        block = [[float(v) for v in row] for row in rows]
        if len(block) != self.size or not block[0]:
            raise ValueError("the matrix of inputs or outputs does not fit")
        return block


@_equation("EQ-MATEQ-LYAP-001")
def _beside(a: list[list[_T]], b: list[list[_T]], zero: _T) -> list[list[_T]]:
    """Return the matrix with two blocks on its diagonal.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    return [[*row, *([zero] * len(b))] for row in a] + [
        [*([zero] * len(a)), *row] for row in b
    ]


@_equation("EQ-MATEQ-LYAP-001")
@_source("REF-HAMMARLING-1982", where=None, relation="background")
def _steps(t: Work, w: Work) -> Work:
    """Return the columns of ``Z`` with ``T Z Z* + Z Z* T* + W W* = 0``.

    ``t`` is upper triangular and ``w`` is changed. In the step for a row, from the last
    one to the first, only one column of ``W`` is involved after a reflection.

    References:
        [EQ-MATEQ-LYAP-001], [REF-HAMMARLING-1982]. No other equation is evaluated.

    """
    n, width = len(t), len(w[0])
    columns: Work = []
    for k in range(n - 1, -1, -1):
        _gathered(w, k, width)
        pole = t[k][k]
        if w[k][width - 1] == 0.0:
            continue
        shift = pole.conjugate()
        v = [0.0j] * n
        for i in range(k, -1, -1):
            rest = w[i][width - 1] - sum(
                map(mul, t[i][i + 1 : k + 1], v[i + 1 : k + 1])
            )
            v[i] = rest / (t[i][i] + shift)
        rate = -2.0 * pole.real
        root = math.sqrt(rate)
        columns.append([root * x for x in v])
        for i in range(k):
            w[i][width - 1] += rate * v[i]
        w[k][width - 1] = 0.0j
    return columns


@_equation("EQ-MATEQ-LYAP-001")
def _real(q: Work, columns: Work) -> list[list[float]]:
    """Return real columns ``Z`` with ``Z Z' = Re(Q Y Y* Q*)`` for columns of ``Y``.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    moved = [_image(q, c) for c in columns] or [[0.0j] * len(q)]
    return [[v.real for v in c] for c in moved] + [[v.imag for v in c] for c in moved]


@_equation("EQ-MATEQ-LYAP-001")
def _checked_rows(rows: list[list[float]]) -> Work:
    """Return finite rows as complex numbers.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    found = [[complex(v) for v in row] for row in rows]
    _finite(found, "the matrix of inputs or outputs")
    return found


@_equation("EQ-MATEQ-LYAP-001")
def triangle(columns: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    """Return a lower triangular ``L`` with ``L L' = Z Z'`` for the columns of ``Z``.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    rows, n = [list(c) for c in columns], len(columns[0])
    while len(rows) < n:
        rows.append([0.0] * n)
    top = max(abs(v) for row in rows for v in row)
    if top == 0.0:
        return tuple((0.0,) * n for _ in range(n))
    r = _upper(rows, n)
    signs = [1.0 if r[k][k] >= 0.0 else -1.0 for k in range(n)]
    return tuple(
        tuple(signs[j] * r[j][i] if j <= i else 0.0 for j in range(n)) for i in range(n)
    )


@_equation("EQ-MATEQ-LYAP-001")
def _upper(rows: list[list[float]], n: int) -> list[list[float]]:
    """Return the triangular factor of ``rows = Q R`` by reflections.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    work = [[row[j] for row in rows] for j in range(n)]
    for k in range(n):
        column = work[k]
        length = math.hypot(*column[k:])
        if length == 0.0:
            continue
        head = column[k]
        pivot = -math.copysign(length, head)
        v = column[k:]
        v[0] = head - pivot
        half = 0.5 * math.fsum(x * x for x in v)
        if half == 0.0:
            continue
        for j in range(k + 1, n):
            other = work[j]
            share = sum(map(mul, v, other[k:])) / half
            if share:
                other[k:] = [y - share * x for x, y in zip(v, other[k:], strict=True)]
        column[k:] = [pivot] + [0.0] * (len(v) - 1)
    return [[work[j][i] for j in range(n)] for i in range(n)]


@_equation("EQ-MATEQ-LYAP-001")
def _gathered(w: Work, k: int, width: int) -> None:
    """Turn the columns of ``W`` so that only the last one has an entry in row ``k``.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    row = w[k]
    length = math.hypot(*(p for v in row for p in (v.real, v.imag)))
    rest = math.hypot(*(p for v in row[:-1] for p in (v.real, v.imag)))
    if rest == 0.0 or length == 0.0:
        return
    last = row[-1]
    turn = last / abs(last) if last else 1.0 + 0.0j
    # A reflection ``1 - 2 v v*/v*v`` applied to the rows.
    v = [x.conjugate() for x in row]
    v[-1] += turn.conjugate() * length
    square = math.fsum(abs(x) ** 2 for x in v)
    for i in range(k + 1):
        share = 2.0 * sum(map(mul, w[i], v)) / square
        w[i] = [x - share * y.conjugate() for x, y in zip(w[i], v, strict=True)]
    for j in range(width - 1):
        w[k][j] = 0.0j


@_equation("EQ-MATEQ-SYL-001")
def _refined(
    solve: Callable[[Work], Work],
    back: Callable[[Work], Work],
    image: Callable[[Work], Work],
    goal: Work,
    q: Work,
    u: Work,
    terms: float,
    real: bool,
    message: str,
) -> MatrixSolution:
    """Solve, correct the solution once with its residual, and measure the map.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    inside, outside = _adjoint(q), _adjoint(u)

    @_equation("EQ-MATEQ-SYL-001")
    def through(rows: Work) -> Work:
        """Return the solution for a right-hand side in the given coordinates.

        References:
            [EQ-MATEQ-SYL-001]. No other equation is evaluated.

        """
        return _product(
            q, _product(solve(_product(_product(inside, rows), u)), outside)
        )

    try:
        x = through(goal)
        for _ in range(2):
            x = _sum(x, through(_sum(goal, image(x), -1.0)))
        separation = _separation(solve, back, len(goal), len(goal[0]))
    except (ArithmeticError, OverflowError):
        raise ValueError(f"the equation has no unique solution: {message}") from None
    if not separation > 4.0 * len(goal) * UNIT * terms:
        raise ValueError(f"the equation has no unique solution: {message}")
    if real:
        x = [[complex(v.real) for v in row] for row in x]
    rest = _size(_sum(goal, image(x), -1.0))
    whole = terms * _size(x) + _size(goal)
    solution = tuple(tuple(v.real if real else v for v in row) for row in x)
    return MatrixSolution(solution, rest / whole if whole else 0.0, separation)


@_equation("EQ-MATEQ-SYL-001")
def _separation(
    solve: Callable[[Work], Work], back: Callable[[Work], Work], rows: int, columns: int
) -> float:
    """Return an estimate of the smallest singular value of the map.

    The power method runs on the inverse map and its adjoint.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    x = [
        [complex(math.cos(1.0 + 3.0 * i + 7.0 * j)) for j in range(columns)]
        for i in range(rows)
    ]
    found = 0.0
    for _ in range(12):
        length = _size(x)
        x = [[v / length for v in row] for row in x]
        y = solve(x)
        size = _size(y)
        if not math.isfinite(size):
            return 0.0
        done = size <= found * (1.0 + 1e-3)
        found = max(found, size)
        if done:
            break
        x = back(y)
    return 1.0 / found


@_equation("EQ-MATEQ-SYL-001")
def _triangular_stein(a: Work, b: Work, c: Work) -> Work:
    """Return ``X`` with ``X - A X B = C`` for upper triangular ``A`` and ``B``.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    p, r = len(a), len(b)
    columns: list[list[complex]] = []
    for j in range(r):
        gathered = [0.0j] * p
        for k in range(j):
            share = b[k][j]
            if share:
                gathered = [
                    x + share * y for x, y in zip(gathered, columns[k], strict=True)
                ]
        moved = [sum(map(mul, a[i][i:], gathered[i:])) for i in range(p)]
        pole = b[j][j]
        x = [0.0j] * p
        for i in range(p - 1, -1, -1):
            rest = c[i][j] + moved[i] + pole * sum(map(mul, a[i][i + 1 :], x[i + 1 :]))
            gap = 1.0 - pole * a[i][i]
            if gap == 0.0:
                raise ArithmeticError("two eigenvalues have the product one")
            x[i] = rest / gap
        columns.append(x)
    return [list(row) for row in zip(*columns, strict=True)]


@_equation("EQ-MATEQ-SYL-001")
def _reversed(t: Work) -> Work:
    """Return ``J T* J``, upper triangular, with ``J`` the reversal of the order.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    n = len(t)
    return [[t[n - 1 - j][n - 1 - i].conjugate() for j in range(n)] for i in range(n)]


@_equation("EQ-MATEQ-SYL-001")
def _flipped(rows: Work) -> Work:
    """Return a matrix with rows and columns in reversed order.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    return [row[::-1] for row in rows[::-1]]


@_equation("EQ-MATEQ-SYL-001")
def _checked(matrix: Matrix, name: str) -> Work:
    """Return a square finite matrix as complex numbers.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    rows = [[complex(v) for v in row] for row in matrix]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{name} must be square")
    _finite(rows, name)
    return rows


@_equation("EQ-MATEQ-SYL-001")
def _fitting(matrix: Matrix, a: Matrix, b: Matrix) -> Work:
    """Return the right-hand side as complex numbers.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    rows = [[complex(v) for v in row] for row in matrix]
    if len(rows) != len(a) or any(len(row) != len(b) for row in rows):
        raise ValueError("the right-hand side does not fit")
    _finite(rows, "the right-hand side")
    return rows


@_equation("EQ-MATEQ-SYL-001")
def _finite(rows: Work, name: str) -> None:
    """Refuse infinite numbers.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    if any(
        not (math.isfinite(v.real) and math.isfinite(v.imag)) for r in rows for v in r
    ):
        raise ValueError(f"{name} must be finite")


@_equation("EQ-MATEQ-SYL-001")
def _is_real(matrix: Matrix) -> bool:
    """Return whether no entry has an imaginary part.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    return not any(isinstance(v, complex) and v.imag for row in matrix for v in row)


@_equation("EQ-MATEQ-SYL-001")
def _size(rows: Work) -> float:
    """Return the norm of Frobenius.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    return math.hypot(*(p for row in rows for v in row for p in (v.real, v.imag)))


@_equation("EQ-MATEQ-SYL-001")
def _product(a: Work, b: Work) -> Work:
    """Return ``A B``.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return [[sum(map(mul, row, c)) for c in columns] for row in a]


@_equation("EQ-MATEQ-LYAP-001")
def _image(a: Work, v: Sequence[complex]) -> list[complex]:
    """Return ``A v``.

    References:
        [EQ-MATEQ-LYAP-001]. No other equation is evaluated.

    """
    return [sum(map(mul, row, v)) for row in a]


@_equation("EQ-MATEQ-SYL-001")
def _sum(a: Work, b: Work, share: float = 1.0) -> Work:
    """Return ``A + s B``.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    return [
        [x + share * y for x, y in zip(r, s, strict=True)]
        for r, s in zip(a, b, strict=True)
    ]


@_equation("EQ-MATEQ-SYL-001")
def _adjoint(a: Work) -> Work:
    """Return the conjugate transpose.

    References:
        [EQ-MATEQ-SYL-001]. No other equation is evaluated.

    """
    return [[v.conjugate() for v in column] for column in zip(*a, strict=True)]
