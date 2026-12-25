"""Polynomials on the parts of an interval, and laws with such densities.

A function of one variable is given by its values at the Gauss points of a few parts of
an interval. On every part it is the polynomial through its values. The square of such a
function has an exact integral from the same points, and so has its distribution
function. The densities of ``uncertis.numerics.tensor.densities`` are made of these
parts.

Main entry points:
    ``PiecewiseGrid``: the parts, the points and the weights.
    ``PiecewiseLaw``: a law whose density is a polynomial on every part.

References:
    [EQ-TEN-PDF-001], [EQ-TEN-PDF-002].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import known_number
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule

__all__ = ["PiecewiseGrid", "PiecewiseLaw"]

Vector = tuple[float, ...]


class LocalRule:
    """The points of one part and what is computed from values there.

    References:
        [EQ-TEN-PDF-001], [EQ-TEN-PDF-002].

    """

    __slots__ = ("expand", "factors", "fine", "nodes", "order", "project", "weights")

    @_equation("EQ-TEN-PDF-001")
    @_equation("EQ-TEN-PDF-002")
    def __init__(self, order: int) -> None:
        """Compute the points on the interval from minus one to one.

        References:
            [EQ-TEN-PDF-001], [EQ-TEN-PDF-002]. A square of polynomials of the degree
            ``order - 1`` is given by ``2 order - 1`` values.

        """
        self.order = order
        self.nodes, self.weights = uniform_gauss_rule(order)
        self.factors = tuple(
            1.0 / math.prod(x - y for j, y in enumerate(self.nodes) if j != i)
            for i, x in enumerate(self.nodes)
        )
        self.fine, shares = uniform_gauss_rule(2 * order - 1)
        self.expand = tuple(self.basis(x) for x in self.fine)
        # Legendre coefficients from the values at the fine points.
        columns = [_legendre(x, 2 * order - 1) for x in self.fine]
        self.project = tuple(
            tuple(
                (2 * n + 1) * w * column[n]
                for column, w in zip(columns, shares, strict=True)
            )
            for n in range(2 * order - 1)
        )

    @_equation("EQ-TEN-PDF-001")
    def basis(self, x: float) -> Vector:
        """Return the values of the Lagrange polynomials.

        References:
            [EQ-TEN-PDF-001]. The barycentric formula.

        """
        parts = []
        for node, factor in zip(self.nodes, self.factors, strict=True):
            if x == node:
                return tuple(float(other == node) for other in self.nodes)
            parts.append(factor / (x - node))
        total = math.fsum(parts)
        return tuple(p / total for p in parts)

    @_equation("EQ-TEN-PDF-002")
    def coefficients(self, values: Sequence[float]) -> list[float]:
        """Return Legendre coefficients from values at the fine points.

        References:
            [EQ-TEN-PDF-002].

        """
        return [
            math.fsum(a * b for a, b in zip(row, values, strict=True))
            for row in self.project
        ]


@lru_cache(maxsize=32)
@_equation("EQ-TEN-PDF-001")
def local_rule(order: int) -> LocalRule:
    """Return the points and matrices for a number of points.

    References:
        [EQ-TEN-PDF-001]. No equation is evaluated.

    """
    return LocalRule(order)


@_equation("EQ-TEN-PDF-002")
def _legendre(x: float, count: int) -> list[float]:
    """Return the first Legendre polynomials.

    References:
        [EQ-TEN-PDF-002]. The recursion with three terms.

    """
    values = [1.0, x]
    for n in range(1, count - 1):
        values.append(((2 * n + 1) * x * values[n] - n * values[n - 1]) / (n + 1))
    return values[:count]


@_equation("EQ-TEN-PDF-002")
def primitive(coefficients: Sequence[float], x: float) -> tuple[float, float]:
    """Return ``(1/2) integral_-1^x f`` and ``f(x)`` from Legendre coefficients.

    References:
        [EQ-TEN-PDF-002]. ``(2 n + 1) integral P_n = P_(n+1) - P_(n-1)``.

    """
    count = len(coefficients)
    values = _legendre(x, count + 1)
    area = 0.5 * coefficients[0] * (x + 1.0)
    for n in range(1, count):
        area += 0.5 * coefficients[n] * (values[n + 1] - values[n - 1]) / (2 * n + 1)
    return area, math.fsum(c * v for c, v in zip(coefficients, values, strict=False))


@_equation("EQ-TEN-PDF-002")
def solve_primitive(coefficients: Sequence[float], target: float) -> float:
    """Return the ``x`` where the integral from minus one reaches ``target``.

    References:
        [EQ-TEN-PDF-002]. Newton steps inside a bracket that shrinks.

    """
    low, high = -1.0, 1.0
    whole = coefficients[0]
    x = min(1.0, max(-1.0, 2.0 * target / whole - 1.0)) if whole > 0.0 else 0.0
    for _ in range(100):
        area, value = primitive(coefficients, x)
        gap = area - target
        if gap > 0.0:
            high = x
        else:
            low = x
        if abs(gap) <= 2.0**-53 * whole:
            return x
        step = 2.0 * gap / value if value > 0.0 else math.inf
        fresh = x - step
        if not low < fresh < high:
            fresh = 0.5 * (low + high)
        if abs(fresh - x) <= 2.0**-51:
            return fresh
        x = fresh
    return x


class PiecewiseGrid:
    """The Gauss points on the parts of an interval.

    Attributes:
        breaks: The ends of the parts in ascending order.
        order: Number of points on every part.
        nodes: All points in ascending order.
        weights: Their weights for the mean value over the interval. They add to one.

    References:
        [EQ-TEN-PDF-001].

    """

    __slots__ = ("breaks", "nodes", "order", "weights")

    @_equation("EQ-TEN-PDF-001")
    def __init__(self, breaks: Sequence[float], order: int) -> None:
        """Place the points.

        Args:
            breaks: At least two increasing numbers.
            order: Number of points on every part, one to 32.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-TEN-PDF-001].

        """
        ends = tuple(float(b) for b in breaks)
        if len(ends) < 2 or not all(map(math.isfinite, ends)):
            raise ValueError("at least two finite breaks are needed")
        if any(b <= a for a, b in zip(ends, ends[1:], strict=False)):
            raise ValueError("the breaks must increase")
        if not 1 <= order <= 32:
            raise ValueError("order must be between 1 and 32")
        rule = local_rule(order)
        whole = ends[-1] - ends[0]
        nodes: list[float] = []
        weights: list[float] = []
        for low, high in zip(ends, ends[1:], strict=False):
            half = 0.5 * (high - low)
            nodes.extend(low + half * (1.0 + x) for x in rule.nodes)
            weights.extend((high - low) / whole * w for w in rule.weights)
        self.breaks, self.order = ends, order
        self.nodes, self.weights = tuple(nodes), tuple(weights)

    @classmethod
    @_equation("EQ-TEN-PDF-001")
    def uniform(cls, low: float, high: float, parts: int, order: int) -> PiecewiseGrid:
        """Return a grid with parts of equal length.

        References:
            [EQ-TEN-PDF-001].

        """
        if parts < 1:
            raise ValueError("parts must be positive")
        step = (high - low) / parts
        return cls([low + i * step for i in range(parts)] + [high], order)

    @property
    @_equation("EQ-TEN-PDF-001")
    def parts(self) -> int:
        """Return the number of parts.

        References:
            [EQ-TEN-PDF-001]. No equation is evaluated.

        """
        return len(self.breaks) - 1

    @_equation("EQ-TEN-PDF-001")
    def place(self, x: float) -> tuple[int, float]:
        """Return the part of a point and its position from minus one to one.

        Raises:
            ValueError: If the point is outside of the interval.

        References:
            [EQ-TEN-PDF-001].

        """
        if not self.breaks[0] <= x <= self.breaks[-1]:
            raise ValueError(f"{x} is outside of the interval")
        e = min(bisect_right(self.breaks, x) - 1, self.parts - 1)
        low, high = self.breaks[e], self.breaks[e + 1]
        return e, min(1.0, max(-1.0, 2.0 * (x - low) / (high - low) - 1.0))

    @_equation("EQ-TEN-PDF-001")
    def point(self, part: int, position: float) -> float:
        """Return the point at a position from minus one to one of a part.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-TEN-PDF-001].

        """
        known_number(position, "position")
        low, high = self.breaks[part], self.breaks[part + 1]
        return min(high, max(low, low + 0.5 * (high - low) * (1.0 + position)))

    @_equation("EQ-TEN-PDF-001")
    def nearest(self, x: float) -> int:
        """Return the number of the grid point that is closest to ``x``.

        References:
            [EQ-TEN-PDF-001]. No equation is evaluated.

        """
        return min(range(len(self.nodes)), key=lambda i: abs(self.nodes[i] - x))


class PiecewiseLaw:
    """A law on an interval whose density is a polynomial on every part.

    It has the methods of a continuous marginal law: density, distribution function,
    quantiles, mean and variance.

    Attributes:
        grid: The parts.

    References:
        [EQ-TEN-PDF-002].

    """

    __slots__ = ("_coefficients", "_ends", "_masses", "grid")

    @_equation("EQ-TEN-PDF-002")
    def __init__(self, grid: PiecewiseGrid, values: Sequence[Sequence[float]]) -> None:
        """Compute the law from values that are proportional to its density.

        Args:
            grid: The parts of the interval.
            values: For every part the values at ``2 order - 1`` Gauss points.

        Raises:
            ValueError: If the shape does not fit or the integral is not positive.

        References:
            [EQ-TEN-PDF-002].

        """
        rule = local_rule(grid.order)
        if len(values) != grid.parts or any(
            len(row) != 2 * grid.order - 1 for row in values
        ):
            raise ValueError("every part needs 2 * order - 1 values")
        whole = grid.breaks[-1] - grid.breaks[0]
        shares = [
            (b - a) / whole for a, b in zip(grid.breaks, grid.breaks[1:], strict=False)
        ]
        rows = [rule.coefficients(row) for row in values]
        masses = [share * row[0] for share, row in zip(shares, rows, strict=True)]
        total = math.fsum(masses)
        if not (total > 0.0 and math.isfinite(total)):
            raise ValueError("the integral of a density must be positive")
        self.grid = grid
        self._coefficients = tuple(tuple(c / total for c in row) for row in rows)
        self._masses = tuple(m / total for m in masses)
        ends, running = [0.0], 0.0
        for mass in self._masses:
            running += mass
            ends.append(running)
        self._ends = tuple(ends)

    @_equation("EQ-TEN-PDF-002")
    def pdf(self, x: float) -> float:
        """Return the density, zero outside of the interval.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-TEN-PDF-002].

        """
        known_number(x, "x")
        ends = self.grid.breaks
        if not ends[0] <= x <= ends[-1]:
            return 0.0
        part, position = self.grid.place(x)
        value = primitive(self._coefficients[part], position)[1]
        return max(0.0, value) / (ends[-1] - ends[0])

    @_equation("EQ-TEN-PDF-002")
    def log_pdf(self, x: float) -> float:
        """Return the logarithm of the density.

        References:
            [EQ-TEN-PDF-002].

        """
        value = self.pdf(x)
        return math.log(value) if value > 0.0 else -math.inf

    @_equation("EQ-TEN-PDF-002")
    def cdf(self, x: float) -> float:
        """Return the probability up to ``x``.

        References:
            [EQ-TEN-PDF-002].

        """
        ends = self.grid.breaks
        if x <= ends[0]:
            return 0.0
        if x >= ends[-1]:
            return 1.0
        part, position = self.grid.place(x)
        area, _ = primitive(self._coefficients[part], position)
        mass = self._coefficients[part][0]
        inside = self._masses[part] * area / mass if mass > 0.0 else 0.0
        return min(1.0, max(0.0, self._ends[part] + inside))

    @_equation("EQ-TEN-PDF-002")
    def quantile(self, probability: float) -> float:
        """Return the point with a given probability up to it.

        Raises:
            ValueError: If the probability is not between zero and one.

        References:
            [EQ-TEN-PDF-002].

        """
        if not 0.0 <= probability <= 1.0:
            raise ValueError("a probability must be between 0 and 1")
        part, position = choose_part(self._masses, probability)
        coefficients = self._coefficients[part]
        x = solve_primitive(coefficients, position * coefficients[0])
        return self.grid.point(part, x)

    @_equation("EQ-TEN-PDF-002")
    def moment(self, power: int, centre: float = 0.0) -> float:
        """Return ``E (X - centre)^power``.

        References:
            [EQ-TEN-PDF-002]. A Gauss rule that is exact for the polynomial.

        """
        if power < 0:
            raise ValueError("power must not be negative")
        return self.expectation(
            lambda x: (x - centre) ** power, self.grid.order + (power + 1) // 2
        )

    @_equation("EQ-TEN-PDF-002")
    def expectation(
        self, function: Callable[[float], float], points: int = 16
    ) -> float:
        """Return the mean value of a function.

        Args:
            function: A function of one variable.
            points: Number of Gauss points on every part.

        References:
            [EQ-TEN-PDF-002]. Exact for polynomials of the degree
            ``2 (points - order) + 1`` on every part.

        """
        nodes, weights = uniform_gauss_rule(points)
        terms = []
        for part, (mass, row) in enumerate(
            zip(self._masses, self._coefficients, strict=True)
        ):
            if row[0] <= 0.0:
                continue
            for node, w in zip(nodes, weights, strict=True):
                value = primitive(row, node)[1]
                x = self.grid.point(part, node)
                terms.append(mass * w * value / row[0] * function(x))
        return math.fsum(terms)

    @property
    @_equation("EQ-TEN-PDF-002")
    def mean(self) -> float:
        """Return the mean value.

        References:
            [EQ-TEN-PDF-002].

        """
        return self.moment(1)

    @property
    @_equation("EQ-TEN-PDF-002")
    def variance(self) -> float:
        """Return the variance.

        References:
            [EQ-TEN-PDF-002]. The moment about the mean.

        """
        return max(0.0, self.moment(2, self.mean))


@_equation("EQ-TEN-PDF-002")
def choose_part(masses: Sequence[float], probability: float) -> tuple[int, float]:
    """Return the part in which a probability falls and the share of its mass.

    References:
        [EQ-TEN-PDF-002]. The masses need not add to one.

    """
    target = probability * math.fsum(masses)
    last = 0
    for part, mass in enumerate(masses):
        if mass <= 0.0:
            continue
        if target <= mass:
            return part, max(0.0, target / mass)
        target -= mass
        last = part
    return last, 1.0
