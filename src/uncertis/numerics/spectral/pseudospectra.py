"""What the eigenvalues of a matrix that is far from normal do not say.

Eigenvalues with negative real parts mean that ``y' = A y`` decays in the end. Before
that the solution can grow by large factors, and a small change of ``A`` can move an
eigenvalue across the axis. Both are measured by the resolvent ``(z - A)^(-1)``: its
norm is ``1/s``, where ``s`` is the size of the smallest change of ``A`` that makes
``z`` an eigenvalue.

All quantities here are suprema over a line. They are returned with a lower and an upper
bound. The lower bound is a value at a point. For the upper bound the whole line is
covered with discs on which the norm cannot become larger than the bound
([EQ-SPEC-PSEUDO-002]). So the bounds hold without any assumption about the sampling, up
to an allowance for rounding errors.

Main entry points:
    ``resolvent_norm``: the norm of ``(z - A)^(-1)``.
    ``pseudospectral_abscissa``: how far to the right eigenvalues of ``A + E`` can lie
    for
        ``|E| <= e``.
    ``distance_to_instability``: the smallest change that makes a system unstable.
    ``transient_growth``, ``power_growth``: the largest norm of ``exp(t A)`` and
    ``A^k``. ``kreiss_constant``: the lower bound of growth that the resolvent shows.
    ``numerical_range``: values ``x* A x`` with an inner and an outer polygon.
    ``h_infinity_norm``: the largest gain of a linear system.

Assumptions:
    Dense matrices with up to some dozens of rows, and the Euclidean norm.

Common pitfalls:
    - The norm depends on the units of the states. Scale them such that equal numbers
      mean equal importance.
    - A small tolerance is expensive: the number of discs grows like its inverse root.

References:
    [EQ-SPEC-PSEUDO-001], [EQ-SPEC-PSEUDO-002], [EQ-SPEC-PSEUDO-003],
    [EQ-SPEC-PSEUDO-004], [EQ-SPEC-PSEUDO-005], [REF-TREFETHEN-EMBREE-2005],
    [REF-BURKE-LEWIS-OVERTON-2003].

"""

from __future__ import annotations

import cmath
import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.autodiff.forward import admath
from uncertis.numerics.spectral import _matrices as m
from uncertis.numerics.spectral.functions import matrix_function
from uncertis.numerics.spectral.schur import triangularized

__all__ = [
    "NumericalRange",
    "SpectralBounds",
    "distance_to_instability",
    "h_infinity_norm",
    "kreiss_constant",
    "numerical_range",
    "power_growth",
    "pseudospectral_abscissa",
    "resolvent_norm",
    "transient_growth",
]

Rows = list[list[complex]]
Matrix = Sequence[Sequence[Any]]

_MOST = 20_000
_POWERS = 6


@dataclass(frozen=True)
class SpectralBounds:
    """A number between two bounds.

    Args:
        lower: Lower bound, the value at ``point``.
        upper: Upper bound.
        point: The place where the lower bound is reached: a complex number, a
            frequency or a time.
        evaluations: Number of points that were looked at.

    References:
        [EQ-SPEC-PSEUDO-002], [REF-TREFETHEN-EMBREE-2005].

    """

    lower: float
    upper: float
    point: complex | float
    evaluations: int

    @property
    @_equation("EQ-SPEC-PSEUDO-002")
    def middle(self) -> float:
        """Return the mean of both bounds.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        return 0.5 * (self.lower + self.upper)


@dataclass(frozen=True)
class NumericalRange:
    """The set of all numbers ``x* A x`` for vectors of length one.

    Args:
        inner: Corners of a polygon inside the set; they are values of the set.
        outer: Corners of a polygon that contains the set.
        abscissa: Largest real part, the growth rate of ``|exp(t A)|`` at the start.

    References:
        [EQ-SPEC-PSEUDO-005], [REF-JOHNSON-1978].

    """

    inner: tuple[complex, ...]
    outer: tuple[complex, ...]
    abscissa: float


@_equation("EQ-SPEC-PSEUDO-001")
@_source("REF-TREFETHEN-EMBREE-2005", where=None, relation="background")
def resolvent_norm(matrix: Matrix, point: complex) -> SpectralBounds:
    """Return the norm of ``(z - A)^(-1)`` with an allowance for rounding errors.

    Args:
        matrix: The matrix ``A``.
        point: The number ``z``.

    References:
        [EQ-SPEC-PSEUDO-001], [REF-TREFETHEN-EMBREE-2005].

    """
    finite_entries([point], "point")
    t, _ = triangularized(m.checked(matrix))
    low, high = _resolvent(t, complex(point))
    return SpectralBounds(low, high, complex(point), 1)


@_equation("EQ-SPEC-PSEUDO-002")
@_equation("EQ-SPEC-PSEUDO-003")
@_source("REF-BURKE-LEWIS-OVERTON-2003", where=None, relation="background")
def pseudospectral_abscissa(
    matrix: Matrix, size: float, *, tolerance: float = 1e-3
) -> SpectralBounds:
    """Return the largest real part of eigenvalues of ``A + E`` for ``|E| <= size``.

    Args:
        matrix: The matrix ``A``.
        size: Largest norm of the change ``E``.
        tolerance: Distance of the bounds relative to the distance of the lower one from
            the eigenvalues.

    Raises:
        ArithmeticError: If the line cannot be covered.

    References:
        [EQ-SPEC-PSEUDO-002], [EQ-SPEC-PSEUDO-003], [REF-BURKE-LEWIS-OVERTON-2003].

    """
    if not 0.0 < size < math.inf:
        raise ValueError("size must be positive")
    _check_tolerance(tolerance)
    t, _ = triangularized(m.checked(matrix))
    found = _rightmost(t, size)
    values = [t[i][i].real for i in range(len(t))]
    reach = max(found.real - max(values), size)
    total = 0
    move = tolerance * reach
    for _ in range(20):
        line = found.real + move
        count = _line_is_free(t, line, size)
        total += abs(count)
        if count > 0:
            return SpectralBounds(found.real, line, found, total)
        move *= 2.0
    raise ArithmeticError("the line next to the abscissa cannot be covered")


@_equation("EQ-SPEC-PSEUDO-002")
@_source("REF-BYERS-1988", where=None, relation="background")
def distance_to_instability(
    matrix: Matrix, *, tolerance: float = 1e-3
) -> SpectralBounds:
    """Return the size of the smallest change that puts an eigenvalue on the axis.

    Args:
        matrix: A matrix whose eigenvalues have negative real parts.
        tolerance: Relative distance of the bounds.

    Returns:
        Bounds of the size. ``point`` is the frequency of the new eigenvalue; the lower
        and the upper bound have changed their roles: the upper one is a value.

    Raises:
        ValueError: If the matrix is not stable.

    References:
        [EQ-SPEC-PSEUDO-002], [REF-BYERS-1988].

    """
    _check_tolerance(tolerance)
    t, _ = triangularized(m.checked(matrix))
    if max(t[i][i].real for i in range(len(t))) >= 0.0:
        raise ValueError("the matrix has an eigenvalue that is not stable")
    # The smallest singular value on the axis, by the largest norm of the resolvent.
    best, place = _highest_on_axis(t)
    upper = 1.0 / best
    total = 0
    share = tolerance
    for _ in range(20):
        lower = upper * (1.0 - share)
        count = _line_is_free(t, 0.0, lower)
        total += abs(count)
        if count > 0:
            return SpectralBounds(lower, upper, place, total)
        share = min(0.9, 2.0 * share)
    raise ArithmeticError("the axis cannot be covered")


@_equation("EQ-SPEC-PSEUDO-004")
@_source("REF-TREFETHEN-EMBREE-2005", where=None, relation="background")
def transient_growth(matrix: Matrix, *, tolerance: float = 1e-3) -> SpectralBounds:
    """Return the largest norm of ``exp(t A)`` for all times ``t >= 0``.

    Args:
        matrix: A matrix whose eigenvalues have negative real parts.
        tolerance: Relative distance of the bounds.

    Returns:
        Bounds and the time of the largest norm that was found.

    Raises:
        ValueError: If the matrix is not stable.

    References:
        [EQ-SPEC-PSEUDO-004], [REF-TREFETHEN-EMBREE-2005].

    """
    _check_tolerance(tolerance)
    rows = m.checked(matrix)
    n = len(rows)
    t, _ = triangularized(rows)
    slowest = max(t[i][i].real for i in range(n))
    if slowest >= 0.0:
        raise ValueError("the matrix has an eigenvalue that is not stable")
    forward = _growth_rate(t)
    backward = _growth_rate(m.scaled(t, -1.0))
    if forward <= 0.0:
        return SpectralBounds(1.0, 1.0, 0.0, 0)
    # Double the time until the norm is below one half.
    step = min(1.0 / abs(slowest), 1.0 / max(forward, 1e-300))
    known: dict[float, Rows] = {0.0: m.unit(n)}
    norms = {0.0: 1.0}
    exponentials: dict[float, Rows] = {}

    @_equation("EQ-SPEC-PSEUDO-004")
    def advance(size: float) -> Rows:
        """Return ``exp(h A)``, computed once for every ``h``.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        if size not in exponentials:
            value = matrix_function(admath.exp, m.scaled(t, size))
            exponentials[size] = [[complex(v) for v in row] for row in value]
        return exponentials[size]

    times = [0.0]
    while True:
        last = times[-1]
        times.append(last + step)
        known[times[-1]] = m.product(known[last], advance(step))
        norms[times[-1]] = _norm(known[times[-1]])[1]
        if norms[times[-1]] <= 0.5:
            break
        if len(times) > _MOST:
            raise ArithmeticError("the decay is too slow for a bound")
    allowance = 1.0 + 1e-12 * n
    best = max(times, key=norms.__getitem__)
    queue: list[tuple[float, float, float]] = []

    @_equation("EQ-SPEC-PSEUDO-004")
    def push(a: float, b: float) -> None:
        """Store an interval with the bound of the norm inside.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        h = b - a
        p, q = norms[a], norms[b]
        rate, back = forward, max(backward, 0.0)
        # The smaller one of p exp(rate s) and q exp(back (h - s)) is largest where both
        # are equal.
        cross = (math.log(q / p) + back * h) / (rate + back)
        if cross < 0.0:
            bound = q * math.exp(back * h)
        else:
            bound = p * math.exp(rate * min(h, cross))
        heapq.heappush(queue, (-bound * allowance, a, b))

    for a, b in zip(times[:-1], times[1:], strict=True):
        push(a, b)
    while -queue[0][0] > norms[best] * (1.0 + tolerance):
        _, a, b = heapq.heappop(queue)
        middle = 0.5 * (a + b)
        known[middle] = m.product(known[a], advance(middle - a))
        norms[middle] = _norm(known[middle])[1]
        if norms[middle] > norms[best]:
            best = middle
        push(a, middle)
        push(middle, b)
        if len(norms) > _MOST:
            raise ArithmeticError("the tolerance is too small")
    lower = _norm(known[best])[0] / allowance
    return SpectralBounds(lower, max(-queue[0][0], lower), best, len(norms))


@_equation("EQ-SPEC-PSEUDO-004")
@_source("REF-TREFETHEN-EMBREE-2005", where=None, relation="background")
def power_growth(matrix: Matrix) -> SpectralBounds:
    """Return the largest norm of the powers ``A^k`` for ``k = 0, 1, 2, ...``.

    Raises:
        ValueError: If an eigenvalue has a modulus of one or more.

    References:
        [EQ-SPEC-PSEUDO-004], [REF-TREFETHEN-EMBREE-2005].

    """
    t, _ = triangularized(m.checked(matrix))
    n = len(t)
    if max(abs(t[i][i]) for i in range(n)) >= 1.0:
        raise ValueError("an eigenvalue does not lie inside the unit circle")
    power = m.unit(n)
    low = high = 1.0
    place = 0
    for k in range(1, _MOST):
        power = m.product(power, t)
        a, b = _norm(power)
        high = max(high, b)
        if a > low:
            low, place = a, k
        if b < 1.0:
            # All later powers are products of this one with earlier ones.
            allowance = 1.0 + 1e-14 * n * k
            return SpectralBounds(low / allowance, high * allowance, float(place), k)
    raise ArithmeticError("the powers decay too slowly for a bound")


@_equation("EQ-SPEC-PSEUDO-004")
@_source("REF-TREFETHEN-EMBREE-2005", where=None, relation="background")
def kreiss_constant(matrix: Matrix, *, tolerance: float = 1e-2) -> SpectralBounds:
    """Return bounds of ``sup Re(z) |(z - A)^(-1)|`` over the right half of the plane.

    The largest norm of ``exp(t A)`` is at least this number and at most ``e n`` times
    it.

    Args:
        matrix: A matrix whose eigenvalues have negative real parts.
        tolerance: Accuracy of the search and of the upper bound.

    Raises:
        ValueError: If the matrix is not stable.

    References:
        [EQ-SPEC-PSEUDO-004], [REF-TREFETHEN-EMBREE-2005].

    """
    _check_tolerance(tolerance)
    t, _ = triangularized(m.checked(matrix))
    upper = transient_growth(matrix, tolerance=tolerance).upper
    scale = m.size(t)
    best, place = 1.0, complex(math.inf)
    count = 0

    @_equation("EQ-SPEC-PSEUDO-004")
    def value(level: float) -> float:
        """Return the quotient of abscissa and size of the change.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        nonlocal best, place, count
        z = _rightmost(t, math.exp(level))
        count += 1
        if z.real <= 0.0:
            return 0.0
        found = z.real * _resolvent(t, z)[0]
        if found > best:
            best, place = found, z
        return found

    low, high = math.log(1e-8 * scale), math.log(10.0 * scale)
    grid = [low + (high - low) * k / 24 for k in range(25)]
    values = [value(g) for g in grid]
    top = max(range(25), key=values.__getitem__)
    a, b = grid[max(top - 1, 0)], grid[min(top + 1, 24)]
    for _ in range(40):
        p, q = a + 0.382 * (b - a), a + 0.618 * (b - a)
        if value(p) >= value(q):
            b = q
        else:
            a = p
        if b - a < 0.1 * tolerance:
            break
    return SpectralBounds(best, max(upper, best), place, count)


@_equation("EQ-SPEC-PSEUDO-005")
@_source("REF-JOHNSON-1978", where=None, relation="background")
def numerical_range(matrix: Matrix, *, directions: int = 64) -> NumericalRange:
    """Return the set of all ``x* A x`` between two polygons.

    Args:
        matrix: The matrix ``A``.
        directions: Number of directions in which the set is touched.

    References:
        [EQ-SPEC-PSEUDO-005], [REF-JOHNSON-1978].

    """
    if directions < 3:
        raise ValueError("at least three directions are needed")
    rows = m.checked(matrix)
    inner, support = [], []
    for k in range(directions):
        turn = cmath.exp(-2j * math.pi * k / directions)
        half = m.scaled(rows, 0.5 * turn)
        value, vector, error = _largest_eigenvalue(m.combined(half, m.adjoint(half)))
        support.append((turn, value + error))
        inner.append(m.inner(vector, m.image(rows, vector)) / m.inner(vector, vector))
    outer = []
    for (turn, a), (other, b) in zip(support, support[1:] + support[:1], strict=True):
        # Re(turn z) = a and Re(other z) = b.
        det = turn.imag * other.real - turn.real * other.imag
        x = (b * turn.imag - a * other.imag) / det
        y = (b * turn.real - a * other.real) / det
        outer.append(complex(x, y))
    return NumericalRange(tuple(inner), tuple(outer), support[0][1])


@_equation("EQ-SPEC-PSEUDO-002")
@_source("REF-BOYD-BALAKRISHNAN-KABAMBA-1989", where=None, relation="background")
@_source("REF-BRUINSMA-STEINBUCH-1990", where=None, relation="background")
def h_infinity_norm(
    a: Matrix, b: Matrix, c: Matrix, d: Matrix | None = None, *, tolerance: float = 1e-3
) -> SpectralBounds:
    """Return the largest gain of ``x' = A x + B u``, ``y = C x + D u`` for all inputs.

    This is the largest norm of ``C (i w - A)^(-1) B + D`` over all frequencies ``w``.

    Args:
        a: The matrix ``A``, whose eigenvalues have negative real parts.
        b: The matrix ``B``.
        c: The matrix ``C``.
        d: The matrix ``D``; zero if it is left out.
        tolerance: Relative distance of the bounds.

    Returns:
        Bounds and the frequency of the largest gain.

    Raises:
        ValueError: If the system is not stable or the matrices do not fit.

    References:
        [EQ-SPEC-PSEUDO-002], [REF-BOYD-BALAKRISHNAN-KABAMBA-1989],
        [REF-BRUINSMA-STEINBUCH-1990].

    """
    _check_tolerance(tolerance)
    t, q = triangularized(m.checked(a))
    n = len(t)
    if max(t[i][i].real for i in range(n)) >= 0.0:
        raise ValueError("the matrix has an eigenvalue that is not stable")
    inputs = [[complex(v) for v in row] for row in b]
    outputs = [[complex(v) for v in row] for row in c]
    if len(inputs) != n or not outputs or any(len(row) != n for row in outputs):
        raise ValueError("the matrices of inputs and outputs do not fit")
    width = len(inputs[0])
    if not width or any(len(row) != width for row in inputs):
        raise ValueError("the matrices of inputs and outputs do not fit")
    direct = (
        [[0.0j] * width for _ in outputs]
        if d is None
        else [[complex(v) for v in row] for row in d]
    )
    if len(direct) != len(outputs) or any(len(row) != width for row in direct):
        raise ValueError("the matrix D does not fit")
    finite_entries((*inputs, *outputs, *direct), "the matrices B, C and D")
    left = m.product(m.adjoint(q), inputs)
    right = m.product(outputs, q)
    system = _Transfer(t, left, right, direct)
    best, place = system.search()
    bound = best * (1.0 + tolerance)
    count = 0
    for _ in range(30):
        ok, used = system.stays_below(bound)
        count += used
        if ok:
            return SpectralBounds(best, bound, place, count)
        bound *= 1.0 + 2.0 * tolerance
        tolerance *= 2.0
    raise ArithmeticError("the axis cannot be covered")


# --------------------------------------------------------------------------


@_equation("EQ-SPEC-PSEUDO-002")
def _check_tolerance(tolerance: float) -> None:
    """Refuse tolerances outside of the range between rounding errors and one.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    if not 1e-10 <= tolerance < 1.0:
        raise ValueError("tolerance must be between 1e-10 and one")


@_equation("EQ-SPEC-PSEUDO-005")
def _largest_eigenvalue(h: Rows) -> tuple[float, list[complex], float]:
    """Return the largest eigenvalue of a Hermitian matrix, its vector, and an error.

    References:
        [EQ-SPEC-PSEUDO-005]. No other equation is evaluated.

    """
    t, q = triangularized(h)
    n = len(t)
    top = max(range(n), key=lambda i: t[i][i].real)
    rest = math.hypot(
        *(abs(v) for i, row in enumerate(t) for v in row[i + 1 :]),
        *(row[i].imag for i, row in enumerate(t)),
        0.0,
    )
    error = rest + 16.0 * n * m.UNIT * m.size(h)
    return t[top][top].real, [row[top] for row in q], error


@_equation("EQ-SPEC-PSEUDO-001")
def _norm(a: Rows) -> tuple[float, float]:
    """Return a lower and an upper bound of the norm of a matrix.

    References:
        [EQ-SPEC-PSEUDO-001]. No other equation is evaluated.

    """
    size = m.size(a)
    if size == 0.0:
        return 0.0, 0.0
    scaled = m.scaled(a, 1.0 / size)
    columns = m.product(m.adjoint(scaled), scaled)
    _, vector, error = _largest_eigenvalue(columns)
    low = m.length(m.image(scaled, vector)) / m.length(vector)
    n = len(a)
    allowance = 8.0 * n * m.UNIT
    high = math.sqrt(low * low + 2.0 * error) + allowance
    return size * max(0.0, low - allowance), size * min(1.0 + allowance, high)


@_equation("EQ-SPEC-PSEUDO-004")
def _growth_rate(t: Rows) -> float:
    """Return an upper bound of the largest eigenvalue of ``(A + A*) / 2``.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    half = m.scaled(t, 0.5)
    value, _, error = _largest_eigenvalue(m.combined(half, m.adjoint(half)))
    return value + error


@_equation("EQ-SPEC-PSEUDO-001")
def _inverse(t: Rows, z: complex) -> Rows | None:
    """Return ``(z - T)^(-1)``, or nothing if ``z`` is an eigenvalue.

    References:
        [EQ-SPEC-PSEUDO-001]. No other equation is evaluated.

    """
    n = len(t)
    found = [[0.0j] * n for _ in range(n)]
    for j in range(n):
        head = z - t[j][j]
        if head == 0.0:
            return None
        found[j][j] = 1.0 / head
        for i in range(j - 1, -1, -1):
            row = t[i]
            total = sum(row[k] * found[k][j] for k in range(i + 1, j + 1))
            found[i][j] = total / (z - row[i])
    return found


@_equation("EQ-SPEC-PSEUDO-001")
def _resolvent(t: Rows, z: complex) -> tuple[float, float]:
    """Return bounds of the norm of ``(z - T)^(-1)``.

    References:
        [EQ-SPEC-PSEUDO-001]. No other equation is evaluated.

    """
    inverse = _inverse(t, z)
    if inverse is None:
        return math.inf, math.inf
    low, high = _norm(inverse)
    share = _noise(t, z, high)
    if share >= 0.5:
        return low / (1.0 + share), math.inf
    return low / (1.0 + share), high / (1.0 - share)


@_equation("EQ-SPEC-PSEUDO-001")
def _noise(t: Rows, z: complex, high: float) -> float:
    """Return the relative allowance for rounding errors of an inverse.

    The residual of the solution by columns is small with respect to ``|z - T| |R|``.

    References:
        [EQ-SPEC-PSEUDO-001]. No other equation is evaluated.

    """
    n = len(t)
    return 8.0 * n * m.UNIT * (abs(z) * math.sqrt(n) + m.size(t)) * high


@_equation("EQ-SPEC-PSEUDO-002")
def _triangular_product(a: Rows, b: Rows) -> Rows:
    """Return the product of two upper triangular matrices.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    n = len(a)
    found = [[0.0j] * n for _ in range(n)]
    for i in range(n):
        row = a[i]
        for j in range(i, n):
            found[i][j] = sum(row[k] * b[k][j] for k in range(i, j + 1))
    return found


@_equation("EQ-SPEC-PSEUDO-002")
def _free_distance(t: Rows, z: complex, limit: float) -> float:
    """Return a distance over which the norm of the resolvent stays below a limit.

    ``|R(z + d)| <= (r_1 + d r_2 + ... + d^(p-1) r_p) / (1 - d^p r_p)`` with the norms
    ``r_k`` of the powers of ``R(z)``.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    inverse = _inverse(t, z)
    if inverse is None:
        return 0.0
    high = _norm(inverse)[1]
    share = _noise(t, z, high)
    if share >= 0.1 or high * (1.0 + 2.0 * share) >= limit:
        return 0.0
    sizes = [high * (1.0 + 2.0 * share)]
    power = inverse
    for k in range(2, _POWERS + 1):
        power = _triangular_product(power, inverse)
        sizes.append(m.size(power) * (1.0 + 4.0 * k * share))

    @_equation("EQ-SPEC-PSEUDO-002")
    def fits(d: float) -> bool:
        """Return whether the bound at a distance is below the limit.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        rest = 1.0 - d**_POWERS * sizes[-1]
        total = math.fsum(d**k * r for k, r in enumerate(sizes))
        return rest > 0.0 and total <= limit * rest

    return _largest(fits, 1.0 / high)


@_equation("EQ-SPEC-PSEUDO-002")
def _largest(fits: Callable[[float], bool], start: float) -> float:
    """Return nearly the largest distance for which a condition holds.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    low, high = 0.0, start
    while fits(high):
        low, high = high, 2.0 * high
    for _ in range(30):
        middle = 0.5 * (low + high)
        if fits(middle):
            low = middle
        else:
            high = middle
        if high - low <= 0.02 * high:
            break
    return low


@_equation("EQ-SPEC-PSEUDO-003")
def _real_crossings(t: Rows, height: float, size: float) -> list[float]:
    """Return the ``x`` where a singular value of ``x + i y - A`` is ``size``.

    References:
        [EQ-SPEC-PSEUDO-003]. No other equation is evaluated.

    """
    n = len(t)
    whole = [[0.0j] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            whole[i][j] = t[i][j]
            whole[n + i][n + j] = t[j][i].conjugate()
        whole[i][i] -= 1j * height
        whole[n + i][n + i] += 1j * height
        whole[i][n + i] += size
        whole[n + i][i] += size
    s, _ = triangularized(whole)
    limit = 1e-7 * m.size(whole)
    return [s[i][i].real for i in range(2 * n) if abs(s[i][i].imag) <= limit]


@_equation("EQ-SPEC-PSEUDO-003")
def _imaginary_crossings(t: Rows, line: float, size: float) -> list[float]:
    """Return the ``y`` where a singular value of ``x + i y - A`` is ``size``.

    References:
        [EQ-SPEC-PSEUDO-003]. No other equation is evaluated.

    """
    n = len(t)
    whole = [[0.0j] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            whole[i][j] = t[i][j]
            whole[n + i][n + j] = -t[j][i].conjugate()
        whole[i][i] -= line
        whole[n + i][n + i] += line
        whole[i][n + i] += size
        whole[n + i][i] -= size
    s, _ = triangularized(whole)
    limit = 1e-7 * m.size(whole)
    return sorted(s[i][i].imag for i in range(2 * n) if abs(s[i][i].real) <= limit)


@_equation("EQ-SPEC-PSEUDO-003")
def _rightmost(t: Rows, size: float) -> complex:
    """Return the point farthest to the right where the resolvent is ``1/size``.

    Searches along horizontal and vertical lines are repeated in turn.

    References:
        [EQ-SPEC-PSEUDO-003]. No other equation is evaluated.

    """
    values = [t[i][i] for i in range(len(t))]
    start = max(values, key=lambda v: v.real)
    heights = {v.imag for v in values if v.real >= start.real - size}
    best = start
    for _ in range(40):
        old = best.real
        for y in heights:
            crossings = _real_crossings(t, y, size)
            if crossings and max(crossings) > best.real:
                best = complex(max(crossings), y)
        if best.real - old <= 1e-13 * (abs(best) + size):
            break
        crossings = _imaginary_crossings(t, best.real, size)
        heights = {
            0.5 * (a + b) for a, b in zip(crossings[:-1], crossings[1:], strict=True)
        } or {best.imag}
    # The point has to belong to the set for certain.
    move = 1e-14 * (abs(best) + size)
    while 1.0 / max(_resolvent(t, best)[0], 1e-300) > size and best.real > start.real:
        best = complex(max(best.real - move, start.real), best.imag)
        move *= 4.0
    return best


@_equation("EQ-SPEC-PSEUDO-002")
def _covered(
    radius: Callable[[float], float], low: float, high: float
) -> tuple[bool, int]:
    """Return whether discs with the given radii cover an interval, and their number.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    stack = [(low, high)]
    count = 0
    least = 1e-13 * (high - low)
    while stack:
        a, b = stack.pop()
        middle = 0.5 * (a + b)
        r = radius(middle)
        count += 1
        if count > _MOST or r <= least:
            return False, count
        if r < 0.5 * (b - a):
            stack += [(a, middle - r), (middle + r, b)]
    return True, count


@_equation("EQ-SPEC-PSEUDO-002")
def _line_is_free(t: Rows, line: float, size: float) -> int:
    """Return the number of discs that prove the resolvent below ``1/size`` on a line.

    Far from the origin the smallest singular value is large. A negative number means
    that the proof failed.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """
    far = m.size(t) * (1.0 + 1e-10) + 2.0 * size

    @_equation("EQ-SPEC-PSEUDO-002")
    def radius(y: float) -> float:
        """Return the distance over which the norm stays below the limit.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        return _free_distance(t, complex(line, y), 1.0 / size)

    ok, count = _covered(radius, -far, far)
    return count if ok else -count


@_equation("EQ-SPEC-PSEUDO-003")
def _highest_on_axis(t: Rows) -> tuple[float, float]:
    """Return the largest norm of the resolvent on the imaginary axis and its place.

    References:
        [EQ-SPEC-PSEUDO-003]. No other equation is evaluated.

    """
    best, place = 0.0, 0.0
    for y in {0.0, *(t[i][i].imag for i in range(len(t)))}:
        value = _resolvent(t, 1j * y)[0]
        if value > best:
            best, place = value, y
    for _ in range(40):
        crossings = _imaginary_crossings(t, 0.0, (1.0 - 1e-9) / best)
        old = best
        for a, b in zip(crossings[:-1], crossings[1:], strict=True):
            y = 0.5 * (a + b)
            value = _resolvent(t, 1j * y)[0]
            if value > best:
                best, place = value, y
        if best <= old * (1.0 + 1e-10):
            break
    return best, place


class _Transfer:
    """The matrix ``C (i w - T)^(-1) B + D`` for all frequencies.

    References:
        [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

    """

    @_equation("EQ-SPEC-PSEUDO-002")
    def __init__(self, t: Rows, b: Rows, c: Rows, d: Rows) -> None:
        """Store the matrices and their sizes.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        self.t, self.b, self.c, self.d = t, b, c, d
        self.direct = _norm(d)
        self.far = _norm(b)[1] * _norm(c)[1]
        self.scale = m.size(t)

    @_equation("EQ-SPEC-PSEUDO-002")
    def gain(self, w: float) -> tuple[float, float, Rows]:
        """Return bounds of the gain and the inverse behind it.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        inverse = _inverse(self.t, 1j * w)
        assert inverse is not None
        value = m.combined(m.product(m.product(self.c, inverse), self.b), self.d)
        low, high = _norm(value)
        share = _noise(self.t, 1j * w, m.size(inverse)) * m.size(inverse) * self.far
        return max(low - share, 0.0), high + share, inverse

    @_equation("EQ-SPEC-PSEUDO-002")
    def distance(self, w: float, bound: float) -> float:
        """Return a distance over which the gain stays below a bound.

        With ``R = R(w)`` the gain at ``w + d`` is ``D + sum_k (-i d)^k C R^(k+1) B`` up
        to a rest that the norms of ``C R^p`` and ``R^k B`` limit.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        _, high, inverse = self.gain(w)
        if high >= bound:
            return 0.0
        share = 1.0 + 8.0 * _noise(self.t, 1j * w, m.size(inverse))
        if share > 1.5:
            return 0.0
        left = m.product(self.c, inverse)
        right = m.product(inverse, self.b)
        through, behind, own = [high], [m.size(right) * share], m.size(inverse)
        for _ in range(2, _POWERS + 1):
            through.append(m.size(m.product(left, right)) * share)
            right = m.product(inverse, right)
            behind.append(m.size(right) * share)
        for _ in range(_POWERS - 1):
            left = m.product(left, inverse)
        ahead = m.size(left) * share
        power = inverse
        for _ in range(_POWERS - 1):
            power = _triangular_product(power, inverse)
        own = m.size(power) * share

        @_equation("EQ-SPEC-PSEUDO-002")
        def fits(d: float) -> bool:
            """Return whether the bound of the gain at a distance is small enough.

            References:
                [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

            """
            top = d**_POWERS
            rest = 1.0 - top * own
            if rest <= 0.0:
                return False
            tail = math.fsum(d**k * r for k, r in enumerate(behind)) / rest
            total = math.fsum(d**k * r for k, r in enumerate(through))
            return total + top * ahead * tail <= bound

        return _largest(fits, 1.0 / m.size(inverse))

    @_equation("EQ-SPEC-PSEUDO-002")
    def search(self) -> tuple[float, float]:
        """Return a large gain and its frequency from samples and golden sections.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        spots = {0.0}
        for i in range(len(self.t)):
            v = self.t[i][i]
            for share in (0.0, -1.0, 1.0):
                spots.add(v.imag + share * abs(v.real))
        places = sorted(spots)
        places = sorted(
            {
                *places,
                *(0.5 * (a + b) for a, b in zip(places[:-1], places[1:], strict=True)),
            }
        )
        values = [self.gain(w)[0] for w in places]
        order = sorted(range(len(places)), key=lambda k: -values[k])
        best, place = values[order[0]], places[order[0]]
        for k in order[:4]:
            a = places[k - 1] if k else places[0] - self.scale
            b = places[k + 1] if k + 1 < len(places) else places[-1] + self.scale
            for _ in range(60):
                p, q = a + 0.382 * (b - a), a + 0.618 * (b - a)
                x, y = self.gain(p)[0], self.gain(q)[0]
                for w, v in ((p, x), (q, y)):
                    if v > best:
                        best, place = v, w
                if x >= y:
                    b = q
                else:
                    a = p
                if b - a <= 1e-9 * (self.scale + abs(a)):
                    break
        if self.direct[0] > best:
            best, place = self.direct[0], math.inf
        return best, place

    @_equation("EQ-SPEC-PSEUDO-002")
    def stays_below(self, bound: float) -> tuple[bool, int]:
        """Prove that the gain is below a bound at every frequency.

        References:
            [EQ-SPEC-PSEUDO-002]. No other equation is evaluated.

        """
        room = bound - self.direct[1]
        if room <= 0.0:
            return False, 0
        far = self.scale * (1.0 + 1e-10) + 1.0000001 * self.far / room

        return _covered(lambda w: self.distance(w, bound), -far, far)
