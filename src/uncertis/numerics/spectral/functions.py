"""Functions of matrices: any analytic function, logarithm, root, sign, and conditions.

``exp(A)``, ``log(A)`` or ``cos(A)`` are not the functions of the entries. They are
defined by power series, or by the values and derivatives of the function at the
eigenvalues. The matrix is brought to triangular form. Eigenvalues that are close to
each other are put into one block, whose function is a power series; the rest follows
from ``A F = F A``. No eigenvectors are needed, so matrices without a full set of them
are no special case.

Main entry points:
    ``matrix_function``, ``matrix_function_with_error``: a function written with
        operators and ``admath``.
    ``matrix_logarithm``, ``matrix_square_root``, ``matrix_power``, ``matrix_sign``:
        functions with special methods.
    ``function_derivative``: the change of ``f(A)`` for a small change of ``A``.
    ``function_condition``: how much relative errors of ``A`` can grow in ``f(A)``.

Assumptions:
    The function is analytic near all eigenvalues. Principal branches are used.

Common pitfalls:
    - Two eigenvalues on both sides of the cut of ``log`` or ``sqrt``, for example a
      pair near the negative axis, have no common power series there. The functions here
      refuse such a matrix.
    - A small residual is not a small error. ``function_condition`` tells the size of
      the error that rounding of ``A`` alone causes.

References:
    [EQ-SPEC-FUN-001], [EQ-SPEC-FUN-002], [EQ-SPEC-FUN-003], [EQ-SPEC-FUN-004],
    [REF-HIGHAM-2008], [REF-DAVIES-HIGHAM-2003].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.differential_algebra import complex_expansion
from uncertis.numerics.spectral import _matrices as m
from uncertis.numerics.spectral.schur import (
    ordered,
    triangular_sylvester,
    triangularized,
)

__all__ = [
    "BranchCutError",
    "FunctionCondition",
    "function_condition",
    "function_derivative",
    "matrix_function",
    "matrix_function_with_error",
    "matrix_logarithm",
    "matrix_power",
    "matrix_sign",
    "matrix_square_root",
]

Rows = list[list[complex]]
Result = tuple[tuple[Any, ...], ...]
Analytic = Callable[[Any], Any]

_LONGEST = 200


class BranchCutError(ValueError):
    """Eigenvalues lie where the wanted branch of a function has no power series.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """


@dataclass(frozen=True)
class FunctionCondition:
    """How errors of a matrix grow in a function of it.

    Args:
        relative: Estimate of the largest quotient of the relative errors of ``f(A)``
            and ``A`` for small changes, in the norm of Frobenius.
        absolute: The same without dividing by the sizes.
        direction: The change of ``A``, with size one, that has the largest effect.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """

    relative: float
    absolute: float
    direction: Result


@_equation("EQ-SPEC-FUN-001")
@_source("REF-DAVIES-HIGHAM-2003", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_function(function: Analytic, matrix: Sequence[Sequence[Any]]) -> Result:
    """Return ``f(A)`` for an analytic function.

    Args:
        function: A program written with operators and ``admath``. It is evaluated on
            complex power series at the eigenvalues.
        matrix: A square matrix.

    Returns:
        The matrix, real if ``matrix`` and the values of the function at real numbers
        are real.

    Raises:
        ArithmeticError: If the rounding errors would leave no digit.

    References:
        [EQ-SPEC-FUN-001], [REF-DAVIES-HIGHAM-2003], [REF-HIGHAM-2008].

    """
    return matrix_function_with_error(function, matrix)[0]


@_equation("EQ-SPEC-FUN-001")
@_source("REF-DAVIES-HIGHAM-2003", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_function_with_error(
    function: Analytic, matrix: Sequence[Sequence[Any]]
) -> tuple[Result, float]:
    """Return ``f(A)`` and an estimate of the rounding errors of the method.

    Eigenvalues are grouped in several ways. All rounding errors are followed through
    the computation with their moduli, and the way with the smallest sum is used. The
    error that belongs to the matrix itself, ``function_condition``, comes on top.

    Args:
        function: A program written with operators and ``admath``.
        matrix: A square matrix.

    Returns:
        The matrix and the estimate in the norm of Frobenius.

    Raises:
        ArithmeticError: If the rounding errors would leave no digit.

    References:
        [EQ-SPEC-FUN-001], [REF-DAVIES-HIGHAM-2003], [REF-HIGHAM-2008].

    """
    t, q = triangularized(m.checked(matrix))
    value, error, _ = _triangular_function(function, t, q)
    if not math.isfinite(m.size(value)):
        raise ArithmeticError("the function is not finite at an eigenvalue")
    if not error <= 0.1 * m.size(value) and error > 0.0:
        raise ArithmeticError(
            "the eigenvalues are too close and the matrix is too far from normal"
        )
    return _realized(_back(q, value), matrix, function), error


@_equation("EQ-SPEC-FUN-002")
@_source("REF-AL-MOHY-HIGHAM-2012", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_logarithm(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the principal logarithm, whose eigenvalues have angles below ``pi``.

    Roots are taken until the matrix is close to the unit matrix. The logarithm of that
    root is an integral that a rule of Gauss computes, and the powers of two bring it
    back.

    Raises:
        BranchCutError: If an eigenvalue is zero or on the negative real axis.

    References:
        [EQ-SPEC-FUN-002], [REF-AL-MOHY-HIGHAM-2012], [REF-HIGHAM-2008].

    """
    t, q = triangularized(m.checked(matrix))
    _off_the_cut(t, "logarithm")
    n = len(t)
    start = t
    count = 0
    while m.size(m.combined(t, m.unit(n), -1.0)) > 0.25:
        t = _triangular_root(t)
        count += 1
        if count > 100:
            raise ArithmeticError("the roots do not approach the unit matrix")
    near = m.combined(t, m.unit(n), -1.0)
    _exact_differences(near, start, count)
    # log(I + X) = integral_0^1 X (I + s X)^(-1) ds with Gauss's rule.
    total = m.scaled(near, 0.0)
    for node, weight in _GAUSS:
        lower = m.combined(m.unit(n), near, node)
        total = m.combined(total, _upper_solved(lower, near), weight)
    total = m.scaled(total, 2.0**count)
    for i in range(n):
        total[i][i] = cmath.log(start[i][i])
    return _realized(_back(q, total), matrix, None)


@_equation("EQ-SPEC-FUN-003")
@_source("REF-BJORCK-HAMMARLING-1983", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_square_root(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the principal square root, whose eigenvalues have no negative real part.

    Raises:
        BranchCutError: If an eigenvalue is on the negative real axis, or if zero is an
            eigenvalue more than once.

    References:
        [EQ-SPEC-FUN-003], [REF-BJORCK-HAMMARLING-1983], [REF-HIGHAM-2008].

    """
    t, q = triangularized(m.checked(matrix))
    _off_the_cut(t, "square root", zero=True)
    return _realized(_back(q, _triangular_root(t)), matrix, None)


@_equation("EQ-SPEC-FUN-003")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_power(matrix: Sequence[Sequence[Any]], exponent: float) -> Result:
    """Return ``A^p = exp(p log(A))`` on the principal branch.

    Whole exponents use repeated products and allow every matrix with an inverse, and
    every matrix if ``p >= 0``.

    Raises:
        BranchCutError: If the exponent is not whole and an eigenvalue is zero or on the
            negative real axis.

    References:
        [EQ-SPEC-FUN-003], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    if not math.isfinite(exponent):
        raise ValueError("the exponent must be finite")
    if float(exponent).is_integer():
        steps = abs(int(exponent))
        found, base = m.unit(len(rows)), rows
        if exponent < 0:
            t, q = triangularized(rows)
            if any(t[i][i] == 0.0 for i in range(len(t))):
                raise ZeroDivisionError("the matrix has no inverse")
            base = _back(q, _upper_solved(t, m.unit(len(t))))
        while steps:
            if steps & 1:
                found = m.product(found, base)
            steps >>= 1
            if steps:
                base = m.product(base, base)
        return m.as_result(found, m.is_real(matrix))
    t, q = triangularized(rows)
    _off_the_cut(t, "power")
    value, _, _ = _triangular_function(lambda x: x**exponent, t, q)
    return _realized(_back(q, value), matrix, None)


@_equation("EQ-SPEC-SCHUR-002")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def matrix_sign(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the matrix with ``+1`` and ``-1`` for the two halves of the plane.

    ``sign(A)`` has the eigenvectors of ``A``. The eigenvalue is ``1`` where that of
    ``A`` has a positive real part and ``-1`` where it is negative.

    Raises:
        BranchCutError: If an eigenvalue is on the imaginary axis.

    References:
        [EQ-SPEC-SCHUR-002], [REF-HIGHAM-2008].

    """
    t, q = triangularized(m.checked(matrix))
    n = len(t)
    scale = m.size(t)
    values = [t[i][i] for i in range(n)]
    if any(abs(v.real) <= 4.0 * n * m.UNIT * scale for v in values):
        raise BranchCutError("an eigenvalue is on the imaginary axis")
    signs = [1 if v.real > 0.0 else 0 for v in values]
    ordered(t, q, signs)
    k = signs.count(0)
    found = m.unit(n)
    for i in range(k):
        found[i][i] = -1.0 + 0.0j
    if 0 < k < n:
        a = [row[:k] for row in t[:k]]
        b = [row[k:] for row in t[k:]]
        c = [[-2.0 * v for v in row[k:]] for row in t[:k]]
        for i, row in enumerate(triangular_sylvester(a, b, c)):
            found[i][k:] = row
    return _realized(_back(q, found), matrix, None)


@_equation("EQ-SPEC-FUN-004")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def function_derivative(
    function: Analytic,
    matrix: Sequence[Sequence[Any]],
    change: Sequence[Sequence[Any]],
) -> Result:
    """Return ``L`` with ``f(A + s E) = f(A) + s L + O(s^2)``.

    Args:
        function: A program written with operators and ``admath``.
        matrix: The matrix ``A``.
        change: The matrix ``E``.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    move = m.checked(change, "change")
    if len(move) != len(rows):
        raise ValueError("the matrices have different sizes")
    t, q = triangularized(rows)
    _, _, way = _triangular_function(function, *_copies(t))
    inner = m.product(m.product(m.adjoint(q), move), q)
    found = _back(q, _derivative(function, t, inner, way))
    real = m.is_real(change) and m.is_real(matrix)
    return m.as_result(found, real and _is_real_function(function, t))


@_equation("EQ-SPEC-FUN-004")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def function_condition(
    function: Analytic, matrix: Sequence[Sequence[Any]], *, steps: int = 12
) -> FunctionCondition:
    """Estimate how much errors of a matrix grow in a function of it.

    The largest factor of the linear map from changes of ``A`` to changes of ``f(A)`` is
    found by powers. The result is a lower bound that is usually right to some digits.

    Args:
        function: A program written with operators and ``admath``.
        matrix: The matrix.
        steps: Largest number of steps.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """
    if steps < 1:
        raise ValueError("steps must be positive")
    rows = m.checked(matrix)
    t, q = triangularized(rows)
    n = len(t)
    value, _, way = _triangular_function(function, *_copies(t))
    # The adjoint map belongs to the conjugate transpose with conjugate coefficients.
    # A turn by the matrix that reverses the order makes it upper triangular again.
    back = [[t[n - 1 - j][n - 1 - i].conjugate() for j in range(n)] for i in range(n)]

    @_equation("EQ-SPEC-FUN-004")
    def turned(x: Rows) -> Rows:
        """Reverse the order of rows and columns.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        return [row[::-1] for row in x[::-1]]

    @_equation("EQ-SPEC-FUN-004")
    def mirrored(x: Any) -> Any:
        """Return the function whose values are conjugate at conjugate numbers.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        terms = complex_expansion(
            function, x.coefficients[0].conjugate(), len(x.coefficients) - 1
        )
        return type(x)([c.conjugate() for c in terms])

    move = [
        [complex(math.cos(1.0 + 3.0 * i + 7.0 * j), 0.0) for j in range(n)]
        for i in range(n)
    ]
    # Real changes of a real matrix stay real in the powers of a real map.
    move = m.product(m.product(m.adjoint(q), move), q)
    move = m.scaled(move, 1.0 / m.size(move))
    best, direction = 0.0, move
    for _ in range(steps):
        image = _derivative(function, t, move, way)
        found = m.size(image)
        if found > best:
            gain, best, direction = found - best, found, move
            if gain <= 1e-3 * found and best > 0.0:
                break
        elif best > 0.0:
            break
        if found == 0.0:
            break
        pulled = turned(
            _derivative(mirrored, back, turned(m.scaled(image, 1.0 / found)), way[::-1])
        )
        size = m.size(pulled)
        if size == 0.0:
            break
        move = m.scaled(pulled, 1.0 / size)
    whole = m.size(value)
    relative = best * m.size(rows) / whole if whole else math.inf
    change = _back(q, direction)
    rest = math.hypot(*(v.imag for row in change for v in row))
    return FunctionCondition(relative, best, m.as_result(change, rest <= 1e-9))


# --------------------------------------------------------------------------


@_equation("EQ-SPEC-FUN-001")
def _back(q: Rows, middle: Rows) -> Rows:
    """Return ``Q M Q*``.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    return m.product(m.product(q, middle), m.adjoint(q))


@_equation("EQ-SPEC-FUN-001")
def _is_real_function(function: Analytic, t: Rows) -> bool:
    """Return whether a function has conjugate values at conjugate eigenvalues.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    for i in range(len(t)):
        z = t[i][i]
        first = complex_expansion(function, z, 0)[0]
        second = complex_expansion(function, z.conjugate(), 0)[0]
        if abs(first - second.conjugate()) > 1e-8 * (abs(first) + abs(second)):
            return False
    return True


@_equation("EQ-SPEC-FUN-001")
def _realized(found: Rows, matrix: Any, function: Analytic | None) -> Result:
    """Return a result with real numbers if its imaginary parts are rounding errors.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    real = m.is_real(matrix)
    if real:
        whole = m.size(found)
        rest = math.hypot(*(v.imag for row in found for v in row))
        limit = 1e-6 if function is not None else 1e-3
        real = rest <= limit * whole
    return m.as_result(found, real)


@_equation("EQ-SPEC-FUN-002")
def _off_the_cut(t: Rows, name: str, *, zero: bool = False) -> None:
    """Refuse eigenvalues on the negative real axis.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    n = len(t)
    small = n * m.UNIT * m.size(t)
    zeros = 0
    for i in range(n):
        v = t[i][i]
        if zero and v == 0.0:
            zeros += 1
            if zeros > 1:
                raise BranchCutError(
                    f"the {name} may not exist: zero is a double value"
                )
            continue
        if v.real <= 0.0 and abs(v.imag) <= small:
            raise BranchCutError(
                f"the principal {name} does not exist: {v:.3g} is an eigenvalue"
            )


@_equation("EQ-SPEC-FUN-003")
def _triangular_root(t: Rows) -> Rows:
    """Return the principal root of an upper triangular matrix, column by column.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    n = len(t)
    root = [[0.0j] * n for _ in range(n)]
    for j in range(n):
        root[j][j] = cmath.sqrt(t[j][j])
        for i in range(j - 1, -1, -1):
            if t[i][j] == 0.0 and all(
                root[i][k] * root[k][j] == 0.0 for k in range(i + 1, j)
            ):
                continue
            rest = t[i][j] - sum(root[i][k] * root[k][j] for k in range(i + 1, j))
            root[i][j] = rest / (root[i][i] + root[j][j])
    return root


@_equation("EQ-SPEC-FUN-002")
def _exact_differences(near: Rows, start: Rows, count: int) -> None:
    """Replace the diagonal of ``T^(1/2^k) - I`` by accurate numbers, in place.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    for i, row in enumerate(near):
        turn = cmath.log(start[i][i]) / 2.0**count
        # exp(z) - 1 without cancellation.
        real = math.expm1(turn.real)
        half = math.sin(0.5 * turn.imag)
        row[i] = complex(
            real * math.cos(turn.imag) - 2.0 * half * half,
            (1.0 + real) * math.sin(turn.imag),
        )


@_equation("EQ-SPEC-FUN-002")
def _upper_solved(t: Rows, right: Rows) -> Rows:
    """Return ``T^(-1) B`` for an upper triangular matrix.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    n = len(t)
    found = [list(row) for row in right]
    for i in range(n - 1, -1, -1):
        row = found[i]
        for k in range(i + 1, n):
            share = t[i][k]
            if share:
                row = [a - share * b for a, b in zip(row, found[k], strict=True)]
        head = t[i][i]
        found[i] = [v / head for v in row]
    return found


@_equation("EQ-SPEC-FUN-002")
def _gauss_nodes(count: int) -> tuple[tuple[float, float], ...]:
    """Return nodes and weights of Gauss's rule on the interval from zero to one.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    found = []
    for k in range(count):
        x = math.cos(math.pi * (k + 0.75) / (count + 0.5))
        slope = 1.0
        for _ in range(8):
            low, high = 1.0, x
            for j in range(2, count + 1):
                low, high = high, ((2 * j - 1) * x * high - (j - 1) * low) / j
            slope = count * (x * high - low) / (x * x - 1.0)
            x -= high / slope
        found.append((0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope)))
    return tuple(found)


_GAUSS = _gauss_nodes(9)


@_equation("EQ-SPEC-FUN-001")
def _copies(t: Rows) -> tuple[Rows, Rows]:
    """Return a copy of a matrix and the unit matrix.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    return [list(row) for row in t], m.unit(len(t))


@_equation("EQ-SPEC-FUN-001")
def _reach(function: Analytic, center: complex) -> float:
    """Return about the radius of the power series at a number.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    terms = complex_expansion(function, center, 24)
    top = max(abs(c) ** (1.0 / k) if c else 0.0 for k, c in enumerate(terms) if k >= 20)
    return 1.0 / max(top, 1e-6)


@_equation("EQ-SPEC-FUN-001")
def _groups(values: Sequence[complex], reach: Sequence[float]) -> tuple[int, ...]:
    """Return the number of the group of each eigenvalue; close ones share a group.

    Two eigenvalues are close if their distance is below the reach of both of them.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(values)
    parent = list(range(n))

    @_equation("EQ-SPEC-FUN-001")
    def root(i: int) -> int:
        """Return the representative of a group.

        References:
            [EQ-SPEC-FUN-001]. No other equation is evaluated.

        """
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i):
            if abs(values[i] - values[j]) <= min(reach[i], reach[j]):
                parent[root(i)] = root(j)
    names: dict[int, int] = {}
    return tuple(names.setdefault(root(i), len(names)) for i in range(n))


@_equation("EQ-SPEC-FUN-001")
def _triangular_function(
    function: Analytic, t: Rows, q: Rows
) -> tuple[Rows, float, tuple[int, ...]]:
    """Return a function of an upper triangular matrix, its errors, and the groups.

    The eigenvalues are brought into another order, and ``t`` and ``q`` change in place.
    The groups belong to the order before.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    values = [t[i][i] for i in range(n)]
    reach = [_reach(function, v) for v in values]
    ways = []
    for share, most in ((0.1, 1.0), (0.1, math.inf), (0.4, math.inf), (0.02, 1.0)):
        way = _groups(values, [share * min(most, r) for r in reach])
        if way not in ways:
            ways.append(way)
    best: tuple[Rows, Rows, Rows, tuple[int, ...]] | None = None
    least = math.inf
    for way in ways:
        turned = [list(row) for row in t]
        basis = [list(row) for row in q]
        groups = list(way)
        ordered(turned, basis, groups)
        try:
            value, error = _blocked(function, turned, groups)
        except ArithmeticError:
            continue
        if error < least or best is None:
            best, least = (value, turned, basis, way), error
    if best is None:
        raise ArithmeticError("the power series does not converge on close eigenvalues")
    t[:], q[:] = best[1], best[2]
    return best[0], least, best[3]


@_equation("EQ-SPEC-FUN-001")
def _blocked(
    function: Analytic, t: Rows, groups: Sequence[int], *, follow: bool = True
) -> tuple[Rows, float]:
    """Return a function of a triangular matrix whose close eigenvalues are neighbours.

    With ``follow`` the rounding errors are estimated as well.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    cuts = [0] + [i for i in range(1, n) if groups[i] != groups[i - 1]] + [n]
    blocks = list(zip(cuts[:-1], cuts[1:], strict=True))
    found = [[0.0j] * n for _ in range(n)]
    errors = [[0.0j] * n for _ in range(n)]
    for a, b in blocks:
        part, rest = _atomic(function, [row[a:b] for row in t[a:b]])
        for i in range(b - a):
            found[a + i][a:b] = part[i]
            errors[a + i][a:b] = rest[i]
    sizes = [[complex(abs(v)) for v in row] for row in t]
    for distance in range(1, len(blocks)):
        for k in range(len(blocks) - distance):
            (a, b), (c, d) = blocks[k], blocks[k + distance]
            first, second = _commutator(t, found, a, b, c, d)
            upper = [row[a:b] for row in t[a:b]]
            lower = [row[c:d] for row in t[c:d]]
            part = triangular_sylvester(upper, lower, m.combined(first, second, -1.0))
            for i, row in enumerate(part):
                found[a + i][c:d] = row
            if not follow:
                continue
            # The same steps with moduli carry the rounding errors along.
            moduli = [[complex(abs(v)) for v in row] for row in found]
            one, two = _commutator(sizes, errors, a, b, c, d)
            three, four = _commutator(sizes, moduli, a, b, c, d)
            total = m.combined(one, two)
            total = m.combined(total, m.combined(three, four), (d - a) * m.UNIT)
            for i, row in enumerate(_grown(upper, lower, total)):
                errors[a + i][c:d] = row
    return found, m.size(errors)


@_equation("EQ-SPEC-FUN-001")
def _commutator(t: Rows, f: Rows, a: int, b: int, c: int, d: int) -> tuple[Rows, Rows]:
    """Return the known parts of ``F T`` and ``T F`` for one block.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    first = m.product([row[a:c] for row in f[a:b]], [row[c:d] for row in t[a:c]])
    second = m.product([row[b:d] for row in t[a:b]], [row[c:d] for row in f[b:d]])
    return first, second


@_equation("EQ-SPEC-FUN-001")
def _grown(a: Rows, b: Rows, c: Rows) -> Rows:
    """Return the errors of the solution of ``A X - X B = C`` for errors of ``C``.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    p, r = len(a), len(b)
    x = [[0.0j] * r for _ in range(p)]
    for j in range(r):
        for i in range(p - 1, -1, -1):
            rest = c[i][j] + sum(abs(a[i][k]) * x[k][j] for k in range(i + 1, p))
            rest += sum(x[i][k] * abs(b[k][j]) for k in range(j))
            x[i][j] = rest / abs(a[i][i] - b[j][j])
    return x


@_equation("EQ-SPEC-FUN-001")
def _atomic(function: Analytic, t: Rows) -> tuple[Rows, Rows]:
    """Return a function of a triangular matrix with close eigenvalues, and errors.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    if n == 1:
        value = complex_expansion(function, t[0][0], 0)[0]
        return [[value]], [[complex(m.UNIT * abs(value))]]
    center = sum(t[i][i] for i in range(n)) / n
    rest = [list(row) for row in t]
    for i in range(n):
        rest[i][i] -= center
    sizes = [[complex(abs(v)) for v in row] for row in rest]
    order = n + 8
    terms = complex_expansion(function, center, order)
    total = m.scaled(m.unit(n), terms[0])
    errors = m.scaled(m.unit(n), abs(terms[0]))
    power, moduli = m.unit(n), m.unit(n)
    quiet = 0
    k = 0
    while quiet < n:
        k += 1
        if k > order:
            order *= 2
            if order > _LONGEST:
                raise ArithmeticError(
                    "the power series does not converge on close eigenvalues"
                )
            terms = complex_expansion(function, center, order)
        power = m.product(power, rest)
        size = m.size(power)
        if size == 0.0:
            break
        total = m.combined(total, power, terms[k])
        if k < 2 * n:
            moduli = m.product(moduli, sizes)
            errors = m.combined(errors, moduli, abs(terms[k]))
        small = abs(terms[k]) * size <= m.UNIT * m.size(total)
        quiet = quiet + 1 if small else 0
    return total, m.scaled(errors, n * m.UNIT)


@_equation("EQ-SPEC-FUN-004")
def _derivative(function: Analytic, t: Rows, change: Rows, way: Sequence[int]) -> Rows:
    """Return the derivative of a function at a triangular matrix.

    It is the upper right block of ``f([[A, E], [0, A]])``. The change is scaled to the
    size of the matrix first. The groups ``way`` are those of ``A``.

    References:
        [EQ-SPEC-FUN-004]. No other equation is evaluated.

    """
    n = len(t)
    unit = max(m.size(t), 1e-300) / max(m.size(change), 1e-300)
    whole = [[0.0j] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        whole[i][:n] = t[i]
        whole[n + i][n:] = t[i]
        whole[i][n:] = [unit * v for v in change[i]]
    q = m.unit(2 * n)
    groups = [*way, *way]
    ordered(whole, q, groups)
    value, _ = _blocked(function, whole, groups, follow=False)
    # Only the upper right block of Q V Q* is needed.
    left = m.product(q[:n], value)
    right = m.adjoint(q[n:])
    return m.scaled(m.product(left, right), 1.0 / unit)
