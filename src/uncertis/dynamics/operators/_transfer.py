"""Bounds for the transfer operator of an expanding map, on cells and for polynomials.

``(L f)(y) = sum over T(x) = y of f(x)/|T'(x)|`` moves densities. This module holds what
the proofs in :mod:`uncertis.dynamics.operators.invariant` need: the matrix of Ulam with
a bound of its errors, how fast the operator forgets functions with mean zero, and two
ways to write approximate solutions of ``w = s + L w`` together with bounds of what is
left over.

References:
    [EQ-OPER-ULAM-002], [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004],
    [REF-GALATOLO-NISOLI-2014], [REF-GALATOLO-ETAL-2023], [REF-WORMELL-2019].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.operators.expanding import Branch, ExpandingMap
from uncertis.numerics.approximation import ChebyshevSeries
from uncertis.numerics.autodiff.graph import Program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.differential_algebra import TruncatedSeries
from uncertis.numerics.verified import Interval, TaylorModel, taylor_model_variables
from uncertis.numerics.verified.interval import enclose_constant

Function = Callable[[Any], Any]

_UNIT = 2.0**-53
_SIGNED = Interval(-1.0, 1.0)
_LOCAL_ORDER = 12


@dataclass(frozen=True, slots=True)
class UlamMatrix:
    """The matrix of Ulam: shares of each cell that go to the others.

    ``columns[j]`` lists the cells that reach ``j`` with their shares; ``error`` bounds
    the sum of the errors in a row.

    References:
        [EQ-OPER-ULAM-002]. No other equation is evaluated.

    """

    size: int
    columns: tuple[tuple[tuple[int, float], ...], ...]
    error: float

    @_equation("EQ-OPER-ULAM-002")
    def applied(self, masses: Sequence[float]) -> list[float]:
        """Return the masses after one step.

        References:
            [EQ-OPER-ULAM-002]. No other equation is evaluated.

        """
        return [
            sum([masses[i] * share for i, share in column]) for column in self.columns
        ]


@_equation("EQ-OPER-ULAM-002")
@_source("REF-LI-1976", where=None, relation="background")
def ulam_matrix(system: ExpandingMap, size: int) -> UlamMatrix:
    """Return the matrix for equal cells with a bound of its errors.

    References:
        [EQ-OPER-ULAM-002], [REF-LI-1976]. No other equation is evaluated.

    """
    a, b = system.domain
    cell = (Interval(b) - a) / size
    length = cell.midpoint
    shares: list[dict[int, float]] = [{} for _ in range(size)]
    doubt, crowd = 0.0, [0] * size
    for branch in system.branches:
        # Lines of the grid inside of the image, traced back.
        first = math.floor((branch.low.midpoint - a) / length) + 1
        while (Interval(a) + first * cell).lo <= branch.low.hi:
            first += 1
        points = [branch.left if branch.sign > 0.0 else branch.right]
        guess, targets = points[0].midpoint, []
        for j in range(first, size + 1):
            y = Interval(a) + j * cell
            if y.hi >= branch.high.lo:
                break
            points.append(branch.preimage(y, guess))
            guess = points[-1].midpoint
            targets.append(j - 1)
        points.append(branch.right if branch.sign > 0.0 else branch.left)
        targets.append((targets[-1] + 1) if targets else first - 1)
        slack = branch.stretch * max(branch.low.width, branch.high.width)
        doubt = max(doubt, slack, *(p.radius for p in points))
        for u, v, target in zip(points[:-1], points[1:], targets, strict=True):
            low, high = sorted((u.midpoint, v.midpoint))
            i = min(max(math.floor((low - a) / length), 0), size - 1)
            while low < high and i < size:
                end = min(high, a + (i + 1) * length)
                if end > low:
                    row = shares[min(target, size - 1)]
                    row[i] = row.get(i, 0.0) + (end - low) / length
                    crowd[i] += 1
                    low = end
                i += 1
    # Every end of a piece may be off by the largest radius and by rounding.
    scale = max(abs(a), abs(b))
    error = (max(crowd) + 2) * 2.0 * (doubt + 8.0 * _UNIT * scale) / length
    columns = tuple(tuple(sorted(row.items())) for row in shares)
    return UlamMatrix(size, columns, error * (1.0 + 1e-9))


@dataclass(frozen=True, slots=True)
class Memory:
    """How fast functions with mean zero are forgotten.

    ``growth[j]`` bounds ``L^j`` as in ``Var(L^j h) <= A_j Var(h) + B_j |h|_1``, and
    ``shrink[j]`` bounds the sum norm of the coarse matrix after ``j`` steps.

    References:
        [EQ-OPER-ULAM-003]. No other equation is evaluated.

    """

    growth: tuple[tuple[Interval, Interval], ...]
    shrink: tuple[float, ...]
    cell: Interval

    @_equation("EQ-OPER-ULAM-003")
    def block(self, steps: int) -> tuple[Interval, Interval, Interval, Interval]:
        """Return ``M`` with ``(|L^N h|_1, Var(L^N h)) <= M (|h|_1, Var(h))``.

        References:
            [EQ-OPER-ULAM-003]. No other equation is evaluated.

        """
        spread = weight = Interval(0.0)
        for j in range(steps):
            weight = weight + self.growth[j][1] + self.growth[j + 1][1]
            spread = spread + self.growth[j][0] + self.growth[j + 1][0]
        half = 0.5 * self.cell
        return (
            half * weight + self.shrink[steps],
            half * spread,
            self.growth[steps][1],
            self.growth[steps][0],
        )

    @_equation("EQ-OPER-ULAM-003")
    def solved(
        self, steps: int, mass: Interval, variation: Interval
    ) -> tuple[Interval, Interval] | None:
        """Return bounds of ``h = r + L h`` from those of ``r``, or nothing.

        References:
            [EQ-OPER-ULAM-003]. No other equation is evaluated.

        """
        p, q, r, s = self.block(steps)
        determinant = (1.0 - p) * (1.0 - s) - q * r
        if not (p.hi < 1.0 and s.hi < 1.0 and determinant.lo > 0.0):
            return None
        first, second = steps * mass, Interval(0.0)
        for j in range(steps):
            second = second + self.growth[j][0] * variation + self.growth[j][1] * mass
        return (
            ((1.0 - s) * first + q * second) / determinant,
            (r * first + (1.0 - p) * second) / determinant,
        )

    @_equation("EQ-OPER-ULAM-003")
    def inverse(self, mass: Interval, variation: Interval) -> tuple[Interval, Interval]:
        """Return bounds of the size and variation of ``(1 - L)^(-1) r``.

        A few steps are taken before the bound of the coarse grid is used, so that jumps
        of ``r`` have become small.

        Raises:
            ArithmeticError: If no number of steps gives a bound.

        References:
            [EQ-OPER-ULAM-003]. No other equation is evaluated.

        """
        best: tuple[Interval, Interval] | None = None
        limit = len(self.shrink) - 1
        for steps in range(1, limit + 1):
            for wait in range(0, len(self.growth) - limit, 2):
                a, b = self.growth[wait]
                found = self.solved(steps, mass, a * variation + b * mass)
                if found is None:
                    break
                size, change = found[0] + wait * mass, found[1]
                for j in range(wait):
                    change = (
                        change
                        + self.growth[j][0] * variation
                        + self.growth[j][1] * mass
                    )
                if best is None or size.hi < best[0].hi:
                    best = size, change
        if best is None:
            raise ArithmeticError("the grid is too coarse for a bound")
        return best

    @_equation("EQ-OPER-ULAM-003")
    def rate(self) -> tuple[int, float]:
        """Return a number of steps and the factor by which they shrink functions.

        References:
            [EQ-OPER-ULAM-003]. No other equation is evaluated.

        """
        best = (1, math.inf)
        for steps in range(1, len(self.shrink)):
            p, q, r, s = (v.hi for v in self.block(steps))
            root = 0.5 * (p + s) + math.sqrt(0.25 * (p - s) ** 2 + q * r)
            if root < 1.0 and (
                best[1] == math.inf
                or root ** (1.0 / steps) < best[1] ** (1.0 / best[0])
            ):
                best = steps, root * (1.0 + 1e-12)
        return best


@_equation("EQ-OPER-ULAM-003")
@_source("REF-GALATOLO-ETAL-2023", where=None, relation="background")
def memory_of(
    system: ExpandingMap, sizes: Sequence[int] = (64, 128, 256, 512)
) -> Memory:
    """Return bounds for the memory of a map, on a grid that is fine enough.

    Raises:
        ArithmeticError: If the map does not forget, or too slowly.

    References:
        [EQ-OPER-ULAM-003], [REF-GALATOLO-ETAL-2023]. No other equation is evaluated.

    """
    bases = []
    for steps in range(1, 13):
        try:
            kappa, rest = system.variation_constants(steps)
        except ValueError:
            # The iterated map has too many pieces; the constants so far may do.
            break
        bases.append((steps, kappa, rest))
        if (
            kappa.hi < (0.6 if system.covering else 0.1)
            or 2.0 * system.expansion**steps > 2000.0
        ):
            break
    if not min((kappa.hi for _, kappa, _ in bases), default=1.0) < 1.0:
        raise ArithmeticError("no bound of the variation was found")
    growth = [(Interval(1.0), Interval(0.0))]
    for j in range(1, 90):
        found = []
        for steps, kappa, rest in bases:
            if steps <= j:
                a, b = growth[j - steps]
                found.append(((kappa * a).hi, (kappa * b + rest).hi))
        # The variation of what is left matters more than the constant part.
        first = min(found, key=lambda pair: pair[0] + 0.01 * pair[1])
        growth.append((Interval(first[0]), Interval(first[1])))
    for size in sizes:
        matrix = ulam_matrix(system, size)
        cell = (Interval(system.domain[1]) - system.domain[0]) / size
        memory = Memory(tuple(growth), tuple(_shrinkage(matrix, 40)), cell)
        factor = memory.rate()[1]
        if factor < 0.5 or (factor < 0.97 and size == sizes[-1]):
            return memory
    raise ArithmeticError("the map forgets too slowly for a bound; does it mix?")


@_equation("EQ-OPER-ULAM-002")
def _shrinkage(matrix: UlamMatrix, steps: int) -> list[float]:
    """Return bounds of ``|u P^j|_1/|u|_1`` for ``u`` with sum zero, for all ``j``.

    It is at most the largest distance of a row of ``P^j`` to any fixed vector.

    References:
        [EQ-OPER-ULAM-002]. No other equation is evaluated.

    """
    n = matrix.size
    center = [1.0 / n] * n
    for _ in range(200):
        center = matrix.applied(center)
    rows = [[float(i == j) for j in range(n)] for i in range(n)]
    found, slip = [1.0], matrix.error + 64.0 * _UNIT
    for j in range(1, steps + 1):
        rows = [matrix.applied(row) for row in rows]
        gap = max(sum(map(abs, map(float.__sub__, row, center))) for row in rows)
        found.append(min(found[-1], gap * (1.0 + n * _UNIT) + 1.01 * j * slip))
        if found[-1] < 1e-3:
            break
    return found


@_equation("EQ-OPER-ULAM-004")
def moved_variation(
    system: ExpandingMap,
    value: Callable[[Sequence[float], Interval], Interval],
    w: Sequence[float],
    size: Interval,
    variation: Interval,
) -> Interval:
    """Return a bound of the variation of ``L w``.

    Jumps are divided by the slope, bent branches add their distortion, and ends of
    branches inside of the interval add the value there.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    total = variation / system.expansion + system.distortion * size
    for branch in system.branches:
        for x, y in ((branch.left, branch.image(0)), (branch.right, branch.image(1))):
            if not (y.lo == y.hi and y.lo in system.domain):
                total = total + value(w, x).magnitude * branch.stretch
    return total


@_equation("EQ-OPER-ULAM-004")
def model_integral(function: Function, start: float, stop: float) -> Interval:
    """Return the integral of a smooth function between two numbers.

    References:
        [EQ-OPER-ULAM-004]. Taylor models on pieces that are halved as needed.

    """
    total, waiting = Interval(0.0), [(start, stop, 6)]
    while waiting:
        low, high, depth = waiting.pop()
        y = taylor_model_variables([Interval(low, high)], _LOCAL_ORDER)[0]
        found = function(y)
        if not isinstance(found, TaylorModel):
            total = total + enclose_constant(found) * (Interval(high) - low)
            continue
        row = [float(c) for c in found.polynomial.dense_coefficients()]
        # Smaller pieces help against the terms above the order, not against rounding.
        if depth and found.remainder.magnitude > 1e-12 * max(map(abs, row)):
            middle = 0.5 * (low + high)
            waiting += [(low, middle, depth - 1), (middle, high, depth - 1)]
            continue
        inside = 2.0 * found.remainder
        for k, c in enumerate(row):
            if k % 2 == 0:
                inside = inside + Interval(2.0) * c / (k + 1)
        # The scaled variable of the model reaches the ends up to rounding.
        slack = 8.0 * _UNIT * found.bound().magnitude
        total = total + (inside * 0.5 + _SIGNED * slack) * (Interval(high) - low)
    return total


class Steps:
    """Functions that are constant on equal cells.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """

    @_equation("EQ-OPER-ULAM-004")
    def __init__(self, system: ExpandingMap, size: int) -> None:
        """Form the matrix of the transfer operator for the cells.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        self.system = system
        self.matrix = ulam_matrix(system, size)
        self.a, b = system.domain
        self.cell = (Interval(b) - self.a) / size

    @_equation("EQ-OPER-ULAM-004")
    def solved(self, source: Sequence[float] | None) -> list[float]:
        """Return ``w = source + L w`` on the cells, or the density without a source.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n = self.matrix.size
        w = [1.0 / (n * self.cell.midpoint)] * n if source is None else list(source)
        term = w
        for _ in range(400):
            fresh = self.matrix.applied(term)
            change = sum(map(abs, fresh if source else map(float.__sub__, fresh, term)))
            term = fresh
            w = [x + y for x, y in zip(w, term, strict=True)] if source else term
            if change <= 1e-15 * sum(map(abs, w)):
                break
        return w

    @_equation("EQ-OPER-ULAM-004")
    def value(self, w: Sequence[float], x: Interval) -> Interval:
        """Return the values of a function near a point.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n = self.matrix.size
        first = math.floor(((x.lo - self.a) / self.cell).lo)
        last = math.floor(((x.hi - self.a) / self.cell).hi)
        found = [w[min(max(k, 0), n - 1)] for k in range(first, last + 1)]
        return Interval(min(found), max(found))

    @_equation("EQ-OPER-ULAM-004")
    def norms(self, w: Sequence[float]) -> tuple[Interval, Interval]:
        """Return the integral of ``|w|`` and the variation.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        size = _total([abs(v) for v in w]) * self.cell
        return size, _total([abs(x - y) for x, y in zip(w, w[1:], strict=False)])

    @_equation("EQ-OPER-ULAM-004")
    def integral(
        self, w: Sequence[float], weight: Program, left: Interval, right: Interval
    ) -> Interval:
        """Return the integral of a smooth weight times ``w`` between two points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        total, n = Interval(0.0), self.matrix.size
        first = max(math.floor(((left - self.a) / self.cell).lo), 0)
        last = min(math.floor(((right - self.a) / self.cell).hi), n - 1)
        for k in range(first, last + 1):
            low = Interval(self.a) + k * self.cell
            high = Interval(self.a) + (k + 1) * self.cell
            # Parts of the cell outside of the two points are cut off.
            low = _upper(low, left)
            high = -_upper(-high, -right)
            if high.hi <= low.lo:
                continue
            total = total + w[k] * _short_integral(weight, low, high)
        return total

    @_equation("EQ-OPER-ULAM-004")
    def source(
        self, weight: Program, swing: float, height: float, w: Sequence[float]
    ) -> tuple[list[float], tuple[list[float], Interval, Interval]]:
        """Return the means of ``weight * w`` with their errors and the variation.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        means, doubt = [], Interval(0.0)
        for k, value in enumerate(w):
            low = Interval(self.a) + k * self.cell
            part = value * _short_integral(weight, low, low + self.cell) / self.cell
            means.append(part.midpoint)
            doubt = doubt + part.radius * self.cell
        top = max(map(abs, w))
        variation = Interval(swing) * top + Interval(height) * self.norms(w)[1]
        return means, (means, doubt, variation)

    @_equation("EQ-OPER-ULAM-004")
    def leftover(
        self,
        w: Sequence[float],
        source: tuple[Sequence[float], Interval, Interval] | None,
    ) -> tuple[Interval, Interval]:
        """Return bounds of the size and the variation of ``source + L w - w``.

        ``source`` holds the means on the cells with the bound of their errors, and the
        variation of the function itself.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        size, variation = self.norms(w)
        rough = moved_variation(self.system, self.value, w, size, variation)
        fresh = self.matrix.applied(w)
        if source is not None:
            fresh = [x + y for x, y in zip(fresh, source[0], strict=True)]
        gap = _total([abs(x - y) for x, y in zip(fresh, w, strict=True)])
        gap = gap * (1.0 + 4.0 * _UNIT) * self.cell
        crowd = max(map(len, self.matrix.columns)) + 4
        gap = gap + (self.matrix.error + crowd * 4.0 * _UNIT) * size
        spread = rough + variation
        if source is not None:
            gap = gap + source[1]
            rough = rough + source[2]
            spread = spread + source[2]
        # A function and its means on the cells differ by half a cell times its
        # variation.
        return gap + 0.5 * self.cell * rough, spread


@_equation("EQ-OPER-ULAM-004")
def _total(values: Sequence[float]) -> Interval:
    """Return the sum of floats with its rounding error.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    total = math.fsum(values)
    return Interval(math.nextafter(total, -math.inf), math.nextafter(total, math.inf))


@_equation("EQ-OPER-ULAM-004")
def _upper(a: Interval, b: Interval) -> Interval:
    """Return the larger of two numbers, each known up to an interval.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    return Interval(max(a.lo, b.lo), max(a.hi, b.hi))


@_equation("EQ-OPER-ULAM-004")
def _short_integral(program: Program, low: Interval, high: Interval) -> Interval:
    """Return the integral of a function over a short piece.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    middle = 0.5 * (low.midpoint + high.midpoint)
    near = [
        enclose_constant(c)
        for c in univariate_coefficients(
            program, Interval(middle), 1, constant=enclose_constant
        )[0]
    ]
    wide = [
        enclose_constant(c)
        for c in univariate_coefficients(
            program, low.hull(high), 2, constant=enclose_constant
        )[0]
    ]
    near += [Interval(0.0)] * (2 - len(near))
    wide += [Interval(0.0)] * (3 - len(wide))
    p, q = low - middle, high - middle
    total = near[0] * (q - p) + near[1] * (q.square() - p.square()) * 0.5
    return total + wide[2] * (q**3 - p**3) / 3


class Polynomials:
    """Polynomials on the whole interval, for maps whose branches all cover it.

    References:
        [EQ-OPER-ULAM-004], [REF-WORMELL-2019]. No other equation is evaluated.

    """

    @_equation("EQ-OPER-ULAM-004")
    def __init__(self, system: ExpandingMap, degree: int, cells: int = 64) -> None:
        """Form the matrix of the transfer operator for values at Chebyshev points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        self.system, self.degree = system, degree
        self.a, self.b = system.domain
        if (
            Fraction(self.a) + Fraction(self.b) != self.a + self.b
            or Fraction(self.b) - Fraction(self.a) != self.b - self.a
        ):
            raise ValueError("choose a domain whose sum and difference are exact")
        middle, half = 0.5 * (self.a + self.b), 0.5 * (self.b - self.a)
        n = degree + 1
        nodes = [math.cos(math.pi * (k + 0.5) / n) for k in range(n)]
        rows = []
        for z in nodes:
            y = middle + half * z
            row = [0.0] * n
            for branch in system.branches:
                x = _traced(branch, y)
                share = 1.0 / abs(float(branch.slope.evaluate([x])[0]))
                angle = math.acos(min(max((x - middle) / half, -1.0), 1.0))
                row = [v + share * math.cos(k * angle) for k, v in enumerate(row)]
            rows.append(row)
        self.nodes = [middle + half * z for z in nodes]
        self.cosines = [
            [
                (2.0 if k else 1.0) / n * math.cos(math.pi * k * (j + 0.5) / n)
                for j in range(n)
            ]
            for k in range(n)
        ]
        self.rows, self.cells = rows, cells
        self.branches: (
            list[list[tuple[TaylorModel, TaylorModel, TaylorModel]]] | None
        ) = None

    @_equation("EQ-OPER-ULAM-004")
    def fitted(self, values: Sequence[float]) -> list[float]:
        """Return coefficients from values at the points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        return [
            sum(c * v for c, v in zip(row, values, strict=True)) for row in self.cosines
        ]

    @_equation("EQ-OPER-ULAM-004")
    def solved(self, source: Sequence[float] | None) -> list[float]:
        """Return coefficients of ``w = source + L w``, or of the density.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n = self.degree + 1
        w = (
            [1.0 / (self.b - self.a)] + [0.0] * (n - 1)
            if source is None
            else list(source)
        )
        term = w
        for _ in range(400):
            values = [
                sum(c * v for c, v in zip(row, term, strict=True)) for row in self.rows
            ]
            fresh = self.fitted(values)
            change = sum(map(abs, fresh if source else map(float.__sub__, fresh, term)))
            term = fresh
            w = [x + y for x, y in zip(w, term, strict=True)] if source else term
            if change <= 1e-16 * sum(map(abs, w)):
                break
        return w

    @_equation("EQ-OPER-ULAM-004")
    def value(self, w: Sequence[float], x: Interval) -> Interval:
        """Return the values of a function near a point.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        return enclose_constant(ChebyshevSeries(self.a, self.b, w)(x))

    @_equation("EQ-OPER-ULAM-004")
    def norms(self, w: Sequence[float]) -> tuple[Interval, Interval]:
        """Return bounds of the integral of ``|w|`` and of the variation.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        slope, slip = _slope(self.a, self.b, w)
        series = ChebyshevSeries(self.a, self.b, w)
        size = variation = Interval(0.0)
        for _, half, y in self.frames():
            size = size + 2.0 * half * series(y).bound().magnitude
            variation = variation + 2.0 * half * (slope(y).bound().magnitude + slip)
        return size, variation

    @_equation("EQ-OPER-ULAM-004")
    def frames(self) -> list[tuple[float, Interval, TaylorModel]]:
        """Return the center, half of the length and the variable of each cell.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        found = []
        for k in range(self.cells):
            low = self.a + (self.b - self.a) * k / self.cells
            high = self.a + (self.b - self.a) * (k + 1) / self.cells
            y = taylor_model_variables([Interval(low, high)], _LOCAL_ORDER)[0]
            found.append(
                (0.5 * (low + high), Interval(0.5 * (high - low)).inflate(1e-15), y)
            )
        return found

    @_equation("EQ-OPER-ULAM-004")
    def integral(
        self, w: Sequence[float], weight: Program, left: Interval, right: Interval
    ) -> Interval:
        """Return the integral of a smooth weight times ``w`` between two points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        series = ChebyshevSeries(self.a, self.b, w)
        low, high = left.midpoint, right.midpoint
        count = max(1, math.ceil(self.cells * (high - low) / (self.b - self.a)))
        edges = [low + (high - low) * k / count for k in range(count)] + [high]
        total = Interval(0.0)
        # The two ends are known up to an interval; the values there are bounded.
        for end, sign in ((left, -1.0), (right, 1.0)):
            if end.lo < end.hi:
                value = enclose_constant(
                    weight.evaluate([end], constant=enclose_constant)[0]
                )
                total = total + sign * value * series(end) * (end - end.midpoint)
        for start, stop in zip(edges, edges[1:], strict=False):
            total = total + model_integral(
                lambda y: (
                    weight.evaluate([y], constant=enclose_constant)[0] * series(y)
                ),
                start,
                stop,
            )
        return total

    @_equation("EQ-OPER-ULAM-004")
    def source(
        self, weight: Program, swing: float, height: float, w: Sequence[float]
    ) -> tuple[list[float], tuple[Function, Function, float]]:
        """Return ``weight * w`` as coefficients, and as functions with a derivative.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        series = ChebyshevSeries(self.a, self.b, w)
        slope, slip = _slope(self.a, self.b, w)
        bend = weight.jacobian()

        @_equation("EQ-OPER-ULAM-004")
        def value(x: Any) -> Any:
            """Return the product.

            References:
                [EQ-OPER-ULAM-004]. No other equation is evaluated.

            """
            return weight.evaluate([x], constant=enclose_constant)[0] * series(x)

        @_equation("EQ-OPER-ULAM-004")
        def change(x: Any) -> Any:
            """Return its derivative.

            References:
                [EQ-OPER-ULAM-004]. No other equation is evaluated.

            """
            first = bend.evaluate([x], constant=enclose_constant)[0] * series(x)
            return first + weight.evaluate([x], constant=enclose_constant)[0] * slope(x)

        values = [float(weight.evaluate([x])[0]) * float(series(x)) for x in self.nodes]
        return self.fitted(values), (value, change, slip * height)

    @_equation("EQ-OPER-ULAM-004")
    def leftover(
        self, w: Sequence[float], source: tuple[Function, Function, float] | None
    ) -> tuple[Interval, Interval]:
        """Return bounds of the size and the variation of ``source + L w - w``.

        ``source`` holds a function, its derivative and the error of the derivative.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        if self.branches is None:
            self.branches = [
                [_inverse_model(branch, center, y) for branch in self.system.branches]
                for center, _, y in self.frames()
            ]
        series = ChebyshevSeries(self.a, self.b, w)
        slope, slip = _slope(self.a, self.b, w)
        size = variation = Interval(0.0)
        for (_, half, y), inverses in zip(self.frames(), self.branches, strict=True):
            rest, change = -series(y), -slope(y)
            if source is not None:
                rest, change = rest + source[0](y), change + source[1](y)
            for branch, (x, share, bend) in zip(
                self.system.branches, inverses, strict=True
            ):
                height, tilt = series(x), slope(x)
                rest = rest + branch.sign * share * height
                # d/dy of g(x(y))/T'(x(y)) with x' = 1/T'
                change = change + branch.sign * share * share * (
                    tilt - bend * share * height
                )
            size = size + 2.0 * half * rest.bound().magnitude
            loss = slip * (1.0 + len(inverses) / self.system.expansion**2)
            loss += source[2] if source is not None else 0.0
            variation = variation + 2.0 * half * (change.bound().magnitude + loss)
        return size, variation


@_equation("EQ-OPER-ULAM-004")
def _slope(a: float, b: float, w: Sequence[float]) -> tuple[ChebyshevSeries, float]:
    """Return the derivative of a series and a bound of its rounding error.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    n = len(w)
    found = [Interval(0.0)] * (n + 1)
    for k in range(n - 1, 0, -1):
        after = found[k + 1] if k + 1 <= n else Interval(0.0)
        found[k - 1] = after + 2.0 * k * Interval(w[k])
    scale = 2.0 / (Interval(b) - a)
    exact = [found[0] * 0.5 * scale] + [v * scale for v in found[1 : max(n - 1, 1)]]
    middle = [v.midpoint for v in exact]
    slip = sum((v.radius for v in exact), 0.0) * (1.0 + 1e-9)
    return ChebyshevSeries(a, b, middle), slip


@_equation("EQ-OPER-ULAM-004")
def _inverse_model(
    branch: Branch, center: float, y: TaylorModel
) -> tuple[TaylorModel, TaylorModel, TaylorModel]:
    """Return models of ``x(y)``, ``1/T'(x(y))`` and ``T''(x(y))`` on a cell.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    start = _traced(branch, center)
    basis = y.polynomial.basis
    variable = y.polynomial
    x = TruncatedSeries.constant(basis, start)
    for _ in range(5):
        gap = branch.value.evaluate([x])[0] - variable
        x = x - gap / branch.slope.evaluate([x])[0]
    model = TaylorModel(x, Interval(0.0))
    miss = branch.value.evaluate([model], constant=enclose_constant)[0] - y
    # Two points of a branch differ by at most the difference of the values times the
    # stretch; the factor two covers a step across the end of the branch.
    doubt = 2.0 * branch.stretch * Interval(miss.bound().magnitude)
    model = TaylorModel(x, _SIGNED * doubt)
    slope = branch.slope.evaluate([model], constant=enclose_constant)[0]
    bend = branch.bend.evaluate([model], constant=enclose_constant)[0]
    return model, 1.0 / slope, bend


@_equation("EQ-OPER-ULAM-004")
def _traced(branch: Branch, y: float) -> float:
    """Return the point of a branch with a value, in floats.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    low, high = branch.left.midpoint, branch.right.midpoint
    x = 0.5 * (low + high)
    for _ in range(80):
        step = (float(branch.value.evaluate([x])[0]) - y) / float(
            branch.slope.evaluate([x])[0]
        )
        fresh = min(max(x - step, low), high)
        if abs(fresh - x) <= 1e-16 * (high - low):
            break
        x = fresh
    return x
