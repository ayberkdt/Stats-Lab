"""Polynomial differential equations as linear ones, with a bound of the error.

For ``z' = F_0 + F_1 z + F_2 (z x z) + ...`` the products ``z, z x z, z x z x z, ...``
obey a linear equation, but one with infinitely many unknowns. The linearization of
Carleman cuts it after the products of order ``N`` ([EQ-CARL-001]). The error of the cut
is not guessed here. It is at most the error of the same cut for one scalar equation
``r' = mu r + |F_0| + |F_2| r^2 + ...``, where ``mu`` is the logarithmic norm of
``F_1``, and that error is computed from above ([EQ-CARL-002]). Without ``F_0`` and with
squares only it is ``e^(mu t) r q^N/(1 - q)`` with ``q = |F_2| r (e^(mu t) - 1)/mu``:
the cut converges as long as ``q < 1``, and for all times if the squares are weak
against the decay.

A linear equation carries mean values. If the products of the start have known mean
values, those of the state at a later time follow from one product with a matrix, and
the bound stays valid ([EQ-CARL-003]). This gives means and covariances through a
nonlinear equation without samples and without a normal law.

Main entry points:
    ``carleman_system``: the linear system of a polynomial vector field.
    ``CarlemanSystem.solution``: the state at a later time with its bound.
    ``CarlemanSystem.moments``: mean and covariance at a later time with bounds.
    ``CarlemanSystem.horizon``: how long the bound exists.

Assumptions:
    The vector field is a polynomial of the stated degree with constant coefficients.

Common pitfalls:
    - Choose the center at an equilibrium if there is one near the states. A term
      ``F_0`` makes the bound much larger.
    - The number of unknowns is ``C(n + N, N) - 1``.
    - The bound grows with the distance to the center. Outside of its range the call
      refuses, although the cut may still be good.

References:
    [EQ-CARL-001], [EQ-CARL-002], [EQ-CARL-003], [REF-FORETS-POULY-2017],
    [REF-LIU-ETAL-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, known_number
from uncertis.dynamics.operators._columns import image, inner, length
from uncertis.numerics.differential_algebra import (
    TruncatedSeries,
    monomial_basis,
    series_variables,
)
from uncertis.numerics.linalg import (
    CSRMatrix,
    eigen_nonsymmetric,
    lu_solve,
    solve_continuous_lyapunov,
    symmetric_eigen,
)
from uncertis.numerics.spectral import exponential_action

__all__ = ["CarlemanMoments", "CarlemanSolution", "CarlemanSystem", "carleman_system"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Index = tuple[int, ...]

#: Safety factor for the rounding errors of sums of positive numbers.
_SLACK = 1.0 + 1e-10


@dataclass(frozen=True, slots=True)
class CarlemanSolution:
    """The state at a later time from the linear system.

    Attributes:
        state: The approximation.
        error: Bound of its distance to the exact state: the sum of the next two.
        truncation: Bound for the cut after the products of the order.
        exponential: Bound for the solution of the linear system.

    References:
        [EQ-CARL-001], [EQ-CARL-002].

    """

    state: Vector
    error: float
    truncation: float
    exponential: float


@dataclass(frozen=True, slots=True)
class CarlemanMoments:
    """Mean and covariance at a later time from the linear system.

    Attributes:
        mean: The approximation of the mean.
        covariance: The approximation of the covariance.
        mean_error: Bound of the distance to the exact mean.
        covariance_error: Bound of the difference of the covariances in the norm of
            Frobenius.

    References:
        [EQ-CARL-003].

    """

    mean: Vector
    covariance: Matrix
    mean_error: float
    covariance_error: float


@dataclass(frozen=True, slots=True)
class _Frame:
    """The system in coordinates ``x = center + T w``.

    ``terms[i][alpha]`` are the coefficients of component ``i``, ``growth`` bounds the
    logarithmic norm of the linear part and ``sizes[m]`` the norm of the part of degree
    ``m``. ``stretch`` is the norm of ``T``.

    References:
        [EQ-CARL-001]. No other equation is evaluated.

    """

    change: Matrix
    terms: tuple[Mapping[Index, float], ...]
    growth: float
    sizes: Vector
    stretch: float

    @_equation("EQ-CARL-001")
    def inside(self, offset: Sequence[float]) -> Vector:
        """Return ``w`` for a distance from the center.

        References:
            [EQ-CARL-001]. No other equation is evaluated.

        """
        return lu_solve(self.change, tuple(offset))


class CarlemanSystem:
    """The linear system for the products of the states up to an order.

    Args:
        vector_field: ``f(x)``, a polynomial written with operators.
        center: Where the products are formed.
        degree: Degree of the polynomial.
        order: Order ``N`` of the cut.

    Attributes:
        center: The center.
        degree: Degree of the vector field.
        order: Order of the cut.
        unknowns: Number of unknowns of the linear system.

    References:
        [EQ-CARL-001], [REF-LIU-ETAL-2021].

    """

    __slots__ = ("_basis", "_frames", "center", "degree", "order", "unknowns")

    @_equation("EQ-CARL-001")
    def __init__(
        self,
        vector_field: Callable[[Sequence[Any]], Sequence[Any]],
        center: Sequence[float],
        *,
        degree: int,
        order: int,
    ) -> None:
        """Expand the vector field and choose coordinates.

        Raises:
            ValueError: If the vector field is not a polynomial of the degree.

        References:
            [EQ-CARL-001]. No other equation is evaluated.

        """
        self.center = tuple(float(v) for v in center)
        self.degree = integer_at_least(degree, "degree")
        self.order = integer_at_least(order, "order")
        n = len(self.center)
        if n == 0 or not all(map(math.isfinite, self.center)):
            raise ValueError("center must hold finite coordinates")
        self._basis = monomial_basis(n, self.order)
        self.unknowns = self._basis.size - 1
        unit = tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
        first = self._frame(vector_field, unit)
        self._frames = [first]
        slope = [
            [first.terms[i].get(_unit(j, n), 0.0) for j in range(n)] for i in range(n)
        ]
        for change in _coordinates(slope):
            self._frames.append(self._frame(vector_field, change))

    @_equation("EQ-CARL-001")
    def _frame(
        self, vector_field: Callable[[Sequence[Any]], Sequence[Any]], change: Matrix
    ) -> _Frame:
        """Return the vector field in the coordinates of a matrix.

        References:
            [EQ-CARL-001]. No other equation is evaluated.

        """
        n = len(self.center)
        w = series_variables((0.0,) * n, self.degree + 3)
        x = [
            c + sum((t * v for t, v in zip(row, w, strict=True) if t), 0.0 * w[0])
            for c, row in zip(self.center, change, strict=True)
        ]
        found = list(vector_field(x))
        if len(found) != n:
            raise ValueError("the vector field needs one component per state")
        maps: list[dict[Index, float]] = []
        for value in found:
            if isinstance(value, TruncatedSeries):
                maps.append(
                    {tuple(k): float(v) for k, v in value.coefficients().items()}
                )
            else:
                maps.append({(0,) * n: float(value)})
        finite_entries([v for row in maps for v in row.values()], "the vector field")
        largest = max((abs(v) for row in maps for v in row.values()), default=0.0)
        for row in maps:
            if any(
                sum(k) > self.degree and abs(v) > 1e-12 * largest
                for k, v in row.items()
            ):
                raise ValueError(
                    "the vector field is not a polynomial of the stated degree"
                )
        keys = sorted({k for row in maps for k in row if sum(k) <= self.degree})
        terms: list[dict[Index, float]] = [{} for _ in range(n)]
        for key in keys:
            column = lu_solve(change, tuple(row.get(key, 0.0) for row in maps))
            for i, v in enumerate(column):
                if v:
                    terms[i][key] = v
        slope = tuple(
            tuple(terms[i].get(_unit(j, n), 0.0) for j in range(n)) for i in range(n)
        )
        even = tuple(
            tuple(0.5 * (slope[i][j] + slope[j][i]) for j in range(n)) for i in range(n)
        )
        growth = max(symmetric_eigen(even)[0]) + 1e-14 * length(
            [v for r in slope for v in r]
        )
        sizes = [0.0] * (self.degree + 1)
        for m in range(self.degree + 1):
            if m == 1:
                continue
            # In an orthonormal basis of the symmetric products of degree ``m``.
            chosen = [k for k in keys if sum(k) == m]
            rows = [
                [terms[i].get(k, 0.0) / math.sqrt(_multiplicity(k)) for k in chosen]
                for i in range(n)
            ]
            sizes[m] = _norm(rows)
        return _Frame(change, tuple(terms), growth, tuple(sizes), _norm(change))

    @_equation("EQ-CARL-002")
    def horizon(self, initial: Sequence[float], *, limit: float = 1e6) -> float:
        """Return how long the bound for a start exists, in floats; at most ``limit``.

        Args:
            initial: The start.
            limit: Largest time that is tried.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        known_number(limit, "limit")
        if len(initial) != len(self.center):
            raise ValueError("initial needs one value per state")
        finite_entries(initial, "initial")
        offset = [float(v) - c for v, c in zip(initial, self.center, strict=True)]
        best = 0.0
        for frame in self._frames:
            r = length(frame.inside(offset))
            best = max(best, _escape_time(frame, r))
        return min(best, limit)

    @_equation("EQ-CARL-002")
    def _bounds(
        self, radii: Sequence[float], time: float, level: int
    ) -> tuple[_Frame, float, Vector, float]:
        """Return the coordinates with the smallest bound, the radius and the bounds.

        Raises:
            ValueError: If no coordinates give a bound for this time.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        best: tuple[float, _Frame, float, Vector, float] | None = None
        for frame, radius in zip(self._frames, radii, strict=True):
            if not _escape_time(frame, radius) > time:
                continue
            found = _Majorant(frame, self.order).errors(radius, time)
            if found is None:
                continue
            size = frame.stretch**level * found[0][level - 1]
            if best is None or size < best[0]:
                best = size, frame, radius, found[0], found[1]
        if best is None:
            raise ValueError(
                "there is no bound for this start and time: the nonlinear part is too "
                "strong at this distance from the center"
            )
        return best[1:]

    @_equation("EQ-CARL-001")
    def _matrix(self, frame: _Frame, scale: float) -> CSRMatrix:
        """Return the linear system for ``(|a|!/a!)^(1/2) (w/scale)^a``.

        References:
            [EQ-CARL-001]. No other equation is evaluated.

        """
        basis = self._basis
        n = basis.dimension
        constant = frame.sizes[0] > 0.0
        weights = [math.sqrt(_multiplicity(tuple(k))) for k in basis.exponents]
        pointers, places, values = [0], [], []
        for row, alpha in enumerate(basis.exponents):
            entries: dict[int, float] = {}
            for i in range(n):
                if not alpha[i]:
                    continue
                for beta, v in frame.terms[i].items():
                    gamma = tuple(
                        a + b - (k == i)
                        for k, (a, b) in enumerate(zip(alpha, beta, strict=True))
                    )
                    degree = sum(gamma)
                    if degree > self.order:
                        continue
                    column = basis.position(gamma)
                    size = (
                        alpha[i]
                        * v
                        * weights[row]
                        / weights[column]
                        * scale ** (degree - sum(alpha))
                    )
                    entries[column] = entries.get(column, 0.0) + size
            for column in sorted(entries):
                if constant or column:
                    places.append(column)
                    values.append(entries[column])
            pointers.append(len(places))
        size = basis.size
        return CSRMatrix((size, size), tuple(pointers), tuple(places), tuple(values))

    @_equation("EQ-CARL-001")
    @_equation("EQ-CARL-002")
    def solution(
        self, initial: Sequence[float], time: float, *, tolerance: float = 1e-12
    ) -> CarlemanSolution:
        """Return the state at a later time with a bound of its error.

        Args:
            initial: The start.
            time: The time, not negative.
            tolerance: Error of the linear system relative to the size of the start.

        Raises:
            ValueError: If there is no bound for this start and time.

        Equation:
            [EQ-CARL-001], [EQ-CARL-002].

        References:
            [EQ-CARL-001], [EQ-CARL-002]. No other equation is evaluated.

        """
        t = float(time)
        if not 0.0 <= t < math.inf:
            raise ValueError("time must be finite and not negative")
        if len(initial) != len(self.center):
            raise ValueError("initial needs one value per state")
        offset = [float(v) - c for v, c in zip(initial, self.center, strict=True)]
        starts = [frame.inside(offset) for frame in self._frames]
        frame, radius, errors, reach = self._bounds([length(w) for w in starts], t, 1)
        w = starts[self._frames.index(frame)]
        scale = max(radius, reach) or 1.0
        values = []
        for alpha in self._basis.exponents:
            value = math.sqrt(_multiplicity(tuple(alpha)))
            for v, k in zip(w, alpha, strict=True):
                value *= (v / scale) ** k
            values.append(value)
        moved = exponential_action(
            self._matrix(frame, scale), values, t, tolerance=tolerance
        )
        n = len(self.center)
        inside = [
            scale * moved.value[self._basis.position(_unit(i, n))] for i in range(n)
        ]
        state = tuple(
            c + inner(row, inside)
            for c, row in zip(self.center, frame.change, strict=True)
        )
        cut = frame.stretch * errors[0]
        rest = frame.stretch * scale * moved.bound
        return CarlemanSolution(state, cut + rest, cut, rest)

    @_equation("EQ-CARL-003")
    def moments(
        self,
        products: Callable[[Index], float],
        radius: float,
        time: float,
        *,
        tolerance: float = 1e-12,
    ) -> CarlemanMoments:
        """Return mean and covariance at a later time for a random start.

        Args:
            products: Mean value of ``(x - center)^a`` at the start for every tuple of
                exponents ``a`` up to the order, for example ``(2, 1)``.
            radius: No start is farther than this from the center.
            time: The time, not negative.
            tolerance: Error of the linear system.

        Raises:
            ValueError: If the order is below two, or if there is no bound for this
                radius and time.

        Equation:
            [EQ-CARL-003].

        References:
            [EQ-CARL-003]. No other equation is evaluated.

        """
        if self.order < 2:
            raise ValueError("a covariance needs products of order two")
        t, size = float(time), float(radius)
        if not (0.0 <= t < math.inf and 0.0 <= size < math.inf):
            raise ValueError("time and radius must be finite and not negative")
        n, basis = len(self.center), self._basis
        given = [float(products(tuple(alpha))) for alpha in basis.exponents]
        finite_entries(given, "the mean values of the products")
        if abs(given[0] - 1.0) > 1e-12:
            raise ValueError("the mean value of the product of order zero must be one")
        backs = [_inverse(frame.change) for frame in self._frames]
        radii = [size * _norm(back) for back in backs]
        frame, reach0, errors, reach = self._bounds(radii, t, 2)
        back = backs[self._frames.index(frame)]
        scale = max(reach0, reach) or 1.0
        # Products of ``w = T^(-1) (x - center)`` as combinations of the given ones.
        z = series_variables((0.0,) * n, self.order)
        w = [
            sum((b * v for b, v in zip(row, z, strict=True) if b), 0.0 * z[0]) / scale
            for row in back
        ]
        values = []
        for alpha in basis.exponents:
            power: Any = 1.0 + 0.0 * z[0]
            for v, k in zip(w, alpha, strict=True):
                for _ in range(k):
                    power = power * v
            total = math.fsum(
                float(c) * given[basis.position(k)]
                for k, c in power.coefficients().items()
            )
            values.append(math.sqrt(_multiplicity(tuple(alpha))) * total)
        moved = exponential_action(
            self._matrix(frame, scale), values, t, tolerance=tolerance
        )
        mean = [scale * moved.value[basis.position(_unit(i, n))] for i in range(n)]
        second = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                alpha = tuple(
                    a + b for a, b in zip(_unit(i, n), _unit(j, n), strict=True)
                )
                share = scale * scale / math.sqrt(_multiplicity(alpha))
                second[i][j] = (
                    share * moved.value[basis.position(alpha)] - mean[i] * mean[j]
                )
        change = frame.change
        half = [[inner(row, column) for column in second] for row in change]
        covariance = tuple(tuple(inner(a, row) for row in change) for a in half)
        first = errors[0] + scale * moved.bound
        both = errors[1] + scale * scale * moved.bound
        return CarlemanMoments(
            tuple(c + v for c, v in zip(self.center, image(change, mean), strict=True)),
            covariance,
            frame.stretch * first,
            frame.stretch**2 * (both + 2.0 * length(mean) * first + first * first),
        )


@_equation("EQ-CARL-001")
@_source("REF-LIU-ETAL-2021", where=None, relation="background")
def carleman_system(
    vector_field: Callable[[Sequence[Any]], Sequence[Any]],
    center: Sequence[float],
    *,
    degree: int = 2,
    order: int = 4,
) -> CarlemanSystem:
    """Return the linear system for a polynomial differential equation.

    Args:
        vector_field: ``f(x)`` of ``x' = f(x)``, a polynomial written with operators.
        center: The products are formed of the distances to this point; best an
            equilibrium near the states.
        degree: Degree of the polynomial.
        order: Products up to this order are kept.

    Raises:
        ValueError: If the vector field is not a polynomial of the degree.

    Equation:
        [EQ-CARL-001].

    References:
        [EQ-CARL-001], [REF-LIU-ETAL-2021]. No other equation is evaluated.

    """
    return CarlemanSystem(vector_field, center, degree=degree, order=order)


@_equation("EQ-CARL-002")
def _escape_time(frame: _Frame, radius: float) -> float:
    """Return when the scalar equation becomes infinite, in floats.

    References:
        [EQ-CARL-002]. No other equation is evaluated.

    """

    @_equation("EQ-CARL-002")
    def rate(r: float) -> float:
        """Return the right side of the scalar equation.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        return frame.growth * r + math.fsum(
            s * r**m for m, s in enumerate(frame.sizes) if m != 1
        )

    if not any(frame.sizes[2:]):
        return math.inf
    r = radius
    if rate(r) <= 0.0:
        return math.inf
    # The right side is convex: a zero beyond the start stops the growth.
    low, high = r, max(2.0 * r, 1.0)
    while rate(high) < rate(0.5 * (low + high)) and high < 1e300:
        high *= 2.0
    for _ in range(200):
        first, second = low + 0.382 * (high - low), low + 0.618 * (high - low)
        if rate(first) < rate(second):
            high = second
        else:
            low = first
    if rate(0.5 * (low + high)) <= 0.0:
        return math.inf
    start = r if r > 0.0 else 1e-12
    count, total = 2000, 0.0
    for k in range(count):
        s = (k + 0.5) / count
        total += start / (s * s * rate(start / s)) / count
    return total


@_equation("EQ-CARL-001")
def _inverse(matrix: Matrix) -> Matrix:
    """Return the inverse of a small matrix.

    References:
        [EQ-CARL-001]. No other equation is evaluated.

    """
    n = len(matrix)
    columns = [
        lu_solve(matrix, tuple(float(i == j) for i in range(n))) for j in range(n)
    ]
    return tuple(tuple(c[i] for c in columns) for i in range(n))


@_equation("EQ-CARL-001")
def _unit(j: int, n: int) -> Index:
    """Return the exponents of one variable.

    References:
        [EQ-CARL-001]. No other equation is evaluated.

    """
    return tuple(int(i == j) for i in range(n))


@_equation("EQ-CARL-001")
def _multiplicity(alpha: Index) -> float:
    """Return the number of products that give the same monomial.

    References:
        [EQ-CARL-001]. No other equation is evaluated.

    """
    return math.factorial(sum(alpha)) / math.prod(map(math.factorial, alpha))


@_equation("EQ-CARL-002")
def _norm(rows: Sequence[Sequence[float]]) -> float:
    """Return an upper bound of the largest stretch of a small matrix.

    References:
        [EQ-CARL-002]. No other equation is evaluated.

    """
    if not rows or not rows[0]:
        return 0.0
    gram = tuple(tuple(inner(a, b) for b in rows) for a in rows)
    top = max(max(symmetric_eigen(gram)[0]), 0.0)
    return math.sqrt(top + 1e-15 * sum(gram[i][i] for i in range(len(rows)))) * _SLACK


@_equation("EQ-CARL-002")
def _coordinates(slope: Sequence[Sequence[float]]) -> list[Matrix]:
    """Return coordinates in which every direction may decay under the linear part.

    References:
        [EQ-CARL-002]. No other equation is evaluated.

    """
    n = len(slope)
    found: list[Matrix] = []
    if n == 1:
        return found
    try:
        values, vectors = eigen_nonsymmetric(slope)
    except (ValueError, ArithmeticError):
        return found
    columns: list[list[float]] = []
    for value, v in zip(values, vectors, strict=True):
        if value.imag > 0.0:
            columns += [[c.real for c in v], [c.imag for c in v]]
        elif value.imag == 0.0:
            columns.append([c.real for c in v])
    if len(columns) == n:
        found.append(tuple(tuple(c[i] for c in columns) for i in range(n)))
    if max(v.real for v in values) < 0.0:
        unit = [[float(i == j) for j in range(n)] for i in range(n)]
        turned = [list(row) for row in zip(*slope, strict=True)]
        try:
            form = solve_continuous_lyapunov(turned, unit)
            numbers, axes = symmetric_eigen(
                tuple(tuple(float(v) for v in r) for r in form)
            )
        except (ValueError, ArithmeticError):
            numbers = (0.0,)
        if min(numbers) > 0.0:
            found.append(
                tuple(
                    tuple(axes[i][k] / math.sqrt(numbers[k]) for k in range(n))
                    for i in range(n)
                )
            )
    good = []
    for change in found:
        size = _norm(change)
        scaled = tuple(tuple(v / size for v in row) for row in change)
        try:
            back = [
                lu_solve(scaled, tuple(float(i == j) for i in range(n)))
                for j in range(n)
            ]
        except (ValueError, ArithmeticError):
            continue
        if _norm(back) < 1e4:
            good.append(scaled)
    return good


class _Majorant:
    """The scalar equation ``r' = mu r + |F_0| + |F_2| r^2 + ...`` and its cut.

    References:
        [EQ-CARL-002], [REF-FORETS-POULY-2017]. No other equation is evaluated.

    """

    @_equation("EQ-CARL-002")
    def __init__(self, frame: _Frame, order: int) -> None:
        """Store the numbers and the matrix of the errors.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        self.growth, self.sizes, self.order = frame.growth, frame.sizes, order
        n = order
        rows = [[0.0] * (2 * n) for _ in range(2 * n)]
        for j in range(1, n + 1):
            rows[j - 1][j - 1] = j * self.growth
            rows[j - 1][n + j - 1] = 1.0
            for m, size in enumerate(self.sizes):
                k = j + m - 1
                if m != 1 and 1 <= k <= n:
                    rows[j - 1][k - 1] += j * size
        self.rows = rows
        self.steps: dict[float, list[list[float]]] = {}

    @_equation("EQ-CARL-002")
    def slope(self, r: float) -> float:
        """Return the part of the right side without the linear term.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        return math.fsum(size * r**m for m, size in enumerate(self.sizes) if m != 1)

    @_equation("EQ-CARL-002")
    def propagator(self, h: float) -> list[list[float]]:
        """Return ``exp(h A)`` and its integral as one matrix, from above.

        All terms of the series are positive after a shift of the diagonal.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        if h not in self.steps:
            size = len(self.rows)
            shift = max(0.0, -min(self.rows[i][i] for i in range(size)))
            step = [
                [h * (v + (shift if i == j else 0.0)) for j, v in enumerate(row)]
                for i, row in enumerate(self.rows)
            ]
            total = [[float(i == j) for j in range(size)] for i in range(size)]
            term = total
            columns = [list(c) for c in zip(*step, strict=True)]
            for k in range(1, 60):
                term = [[inner(row, c) / k for c in columns] for row in term]
                total = [
                    [a + b for a, b in zip(p, q, strict=True)]
                    for p, q in zip(total, term, strict=True)
                ]
                if max(map(max, term)) < 1e-18:
                    break
            factor = math.exp(-shift * h) * _SLACK
            self.steps[h] = [[v * factor for v in row] for row in total]
        return self.steps[h]

    @_equation("EQ-CARL-002")
    def errors(self, radius: float, time: float) -> tuple[Vector, float] | None:
        """Return bounds of the errors of all products and of the state, or nothing.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        n, r, t = self.order, radius, 0.0
        found = [0.0] * n
        h = time
        # Far beyond its start the scalar solution is about to become infinite.
        limit = 1e6 * (radius + self.sizes[0] * time)
        while t < time:
            rate = n * abs(self.growth) + n * self.slope(max(r, 1e-300)) / max(
                r, 1e-300
            )
            while h * rate > 0.05 and h > time * 2.0**-24:
                h *= 0.5
            h = min(h, time - t)
            top = r
            gain = math.exp(self.growth * h)
            share = math.expm1(self.growth * h) / self.growth if self.growth else h
            for _ in range(100):
                fresh = (gain * r + self.slope(top) * share) * _SLACK
                if fresh <= top or not top <= limit:
                    break
                top = max(r, fresh) * (1.0 + 1e-9)
            else:
                top = math.inf
            if not top <= limit:
                if h <= time * 2.0**-24:
                    return None
                h *= 0.5
                continue
            source = [
                sum(
                    j * size * top ** (j + m - 1)
                    for m, size in enumerate(self.sizes)
                    if m != 1 and j + m - 1 > n
                )
                for j in range(1, n + 1)
            ]
            matrix = self.propagator(h)
            found = [inner(matrix[j], [*found, *source]) for j in range(n)]
            r = min(fresh, top)
            t += h
            if t + 1e-12 * time >= time:
                break
            if h * rate < 0.02:
                h *= 2.0
        found[0] = min(found[0], self.closed_form(radius, time))
        return tuple(v * _SLACK for v in found), r

    @_equation("EQ-CARL-002")
    def closed_form(self, radius: float, time: float) -> float:
        """Return the bound for squares only, or infinity.

        References:
            [EQ-CARL-002]. No other equation is evaluated.

        """
        if self.sizes[0] or any(self.sizes[3:]) or len(self.sizes) < 3:
            return math.inf
        mu = self.growth
        share = math.expm1(mu * time) / mu if mu else time
        q = self.sizes[2] * radius * share
        if q >= 1.0:
            return math.inf
        return math.exp(mu * time) * radius * q**self.order / (1.0 - q) * _SLACK
