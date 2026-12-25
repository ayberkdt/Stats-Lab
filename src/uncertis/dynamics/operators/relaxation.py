"""The slowest rate of a diffusion on a line, proved from both sides.

A diffusion ``dX = b(X) dt + (2 D(X))^(1/2) dW`` with a stationary law ``pi`` forgets
where it started: ``|law of X_t - pi| <= exp(-lambda t) |law of X_0 - pi|`` in
``L^2(1/pi)``, with the smallest positive rate ``lambda`` of the generator. Simulations
and grids estimate this rate. Here it is enclosed, with all rounding errors:

- from below by an increasing function ``f``: ``lambda >= inf f' D pi / Q``, where ``Q``
  is an integral of ``f pi`` ([EQ-OPER-GAP-001]);
- from above by the energy and the variance of the same function
  ([EQ-OPER-GAP-002]).

A numerical solution of the equation for the slowest function gives ``f``. Whether it is
a good solution does not matter for the proof: only the two inequalities are checked,
with Taylor models on every cell and with intervals outside. No difference of large
numbers appears, so rates that are exponentially small, as for the switching between two
wells, are enclosed with nearly the same relative width as others.

Main entry points:
    ``relaxation_rate``: proved bounds for one diffusion.
    ``RelaxationRate``: the bounds and the times that follow from them.

Assumptions:
    ``b`` and ``D > 0`` are smooth and written with operators and
    :class:`~uncertis.numerics.admath`. The process does not reach an open end in finite
    time.

Common pitfalls:
    - The interval has to contain nearly all of the stationary law. A short one gives
      valid but wide bounds, or an error if the ends cannot be proved.
    - ``D`` is half of the square of the noise coefficient.
    - The rate belongs to densities. A particle that starts far outside first has to
      come back.

References:
    [EQ-OPER-GAP-001], [EQ-OPER-GAP-002], [REF-CHEN-WANG-1997], [REF-CHEN-2001],
    [REF-BAKRY-EMERY-1985].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from typing import Any, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.differential_algebra import TruncatedSeries, monomial_basis
from uncertis.numerics.verified import Interval, TaylorModel
from uncertis.numerics.verified.interval import enclose_constant

__all__ = ["RelaxationRate", "relaxation_rate"]

Function = Callable[[Any], Any]
End = Literal["open", "reflecting"]
State = tuple[float, float, float]

_ORDER = 24
_INF = math.inf


@dataclass(frozen=True, slots=True)
class RelaxationRate:
    """Proved bounds of the slowest rate towards the stationary law.

    Attributes:
        lower: No deviation from the stationary law decays with a smaller rate.
        upper: Some deviation decays with a rate that is not larger.
        bottleneck: The point that takes the most time to pass.
        cells: Number of cells of the proof.

    References:
        [EQ-OPER-GAP-001], [EQ-OPER-GAP-002].

    """

    lower: float
    upper: float
    bottleneck: float
    cells: int

    @_equation("EQ-OPER-GAP-001")
    def time_to(self, share: float) -> tuple[float, float]:
        """Return bounds of the time in which the slowest deviation falls to a share.

        Raises:
            ValueError: If the share is not between zero and one.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        if not 0.0 < share < 1.0:
            raise ValueError("share must be between zero and one")
        needed = -math.log(share)
        return needed / self.upper, needed / self.lower


@_equation("EQ-OPER-GAP-001")
@_equation("EQ-OPER-GAP-002")
@_source("REF-CHEN-WANG-1997", where=None, relation="background")
@_source("REF-CHEN-2001", where=None, relation="background")
def relaxation_rate(
    drift: Function,
    diffusivity: Function | float,
    interval: tuple[float, float],
    *,
    ends: tuple[End, End] = ("open", "open"),
    support: tuple[float, float] = (-_INF, _INF),
) -> RelaxationRate:
    """Return proved bounds of the slowest rate of ``dX = b dt + (2 D)^(1/2) dW``.

    Args:
        drift: ``b(x)``.
        diffusivity: ``D(x) > 0``, half of the square of the noise coefficient.
        interval: Two points with nearly all of the stationary law between them. For a
            reflecting end this is the end itself.
        ends: ``"open"`` if the process can go beyond the point, ``"reflecting"`` if
            not.
        support: Where the process lives beyond open ends; infinite by default. ``D``
            may be zero at a finite end that the process does not reach.

    Raises:
        ArithmeticError: If the bounds cannot be proved in double precision.
        ValueError: If the interval is empty, an argument is out of range, or the drift
            outside of the interval does not drive the process back fast enough.

    Equation:
        [EQ-OPER-GAP-001], [EQ-OPER-GAP-002].

    References:
        [EQ-OPER-GAP-001], [EQ-OPER-GAP-002], [REF-CHEN-WANG-1997], [REF-CHEN-2001]. No
        other equation is evaluated.

    """
    a, b = float(interval[0]), float(interval[1])
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise ValueError("interval needs two finite points in ascending order")
    if not (support[0] <= a and b <= support[1]):
        raise ValueError("the interval must lie in the support")
    if any(end not in ("open", "reflecting") for end in ends):
        raise ValueError("ends must be 'open' or 'reflecting'")
    problem = _Diffusion(
        _program(drift, "drift"),
        _program(diffusivity, "diffusivity"),
        (a, b),
        (float(support[0]), float(support[1])),
        ends,
    )
    best = problem.best_rate()
    loss = 1e-10
    while loss < 0.2:
        rate = best * (1.0 - loss)
        found = problem.proof(rate)
        if found is not None and found[0] > 0.0:
            lower, pieces = found
            upper = _energy_quotient(pieces)
            bottleneck = problem.edges[problem.pivot]
            return RelaxationRate(lower, upper, bottleneck, len(pieces))
        loss *= 10.0
    raise ArithmeticError("the rate could not be proved in double precision")


@_equation("EQ-OPER-GAP-001")
def _program(function: Function | float, name: str) -> Program:
    """Record a function of one variable.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    if callable(function):
        given = function
        return trace_program(lambda x: (given(x[0]),), 1)
    value = float(function)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return trace_program(lambda x: (value + 0.0 * x[0],), 1)


@_equation("EQ-OPER-GAP-001")
def _series(program: Program, x: float) -> list[float]:
    """Return Taylor coefficients as floats.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    found = [float(v) for v in univariate_coefficients(program, x, _ORDER)[0]]
    return found + [0.0] * (_ORDER + 1 - len(found))


@_equation("EQ-OPER-GAP-001")
def _enclosed(program: Program, x: Interval, order: int) -> list[Interval]:
    """Return Taylor coefficients that hold for all points of an interval.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    found = univariate_coefficients(program, x, order, constant=enclose_constant)[0]
    row = [enclose_constant(v) for v in found]
    return row + [Interval(0.0)] * (order + 1 - len(row))


@_equation("EQ-OPER-GAP-001")
def _value(coefficients: Sequence[float], step: float) -> float:
    """Return the value of a polynomial.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    total = 0.0
    for c in reversed(coefficients):
        total = total * step + c
    return total


@_equation("EQ-OPER-GAP-001")
def _ratio(top: Sequence[float], bottom: Sequence[float]) -> list[float]:
    """Return the series of a quotient.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    found: list[float] = []
    for k, c in enumerate(top):
        found.append((c - sum(map(mul, bottom[k:0:-1], found))) / bottom[0])
    return found


@_equation("EQ-OPER-GAP-001")
def _polynomial(coefficients: Sequence[float]) -> TaylorModel:
    """Return a polynomial in the scaled variable as a Taylor model without a rest.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    terms: dict[Sequence[int], float | Fraction] = {
        (k,): c for k, c in enumerate(coefficients)
    }
    basis = monomial_basis(1, len(coefficients) - 1)
    return TaylorModel(TruncatedSeries(basis, terms), Interval(0.0))


@_equation("EQ-OPER-GAP-001")
def _model(coefficients: Sequence[Interval]) -> TaylorModel:
    """Return a polynomial with interval coefficients as a Taylor model.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    middle = [c.midpoint for c in coefficients]
    rest = Interval(0.0)
    for c, m in zip(coefficients, middle, strict=True):
        rest = rest + Interval(-1.0, 1.0) * (c - m).magnitude
    return TaylorModel(_polynomial(middle).polynomial, rest)


@_equation("EQ-OPER-GAP-001")
def _local(program: Program, center: float, half: float) -> TaylorModel | Interval:
    """Return a model of a function on a cell, or its value if it is constant.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    near = _enclosed(program, Interval(center), _ORDER)
    cell = Interval(center) + Interval(-1.0, 1.0) * half
    wide = _enclosed(program, cell, _ORDER)
    if all(c.lo == c.hi == 0.0 for c in wide[1:]):
        return near[0]
    # The coefficient of the highest order is taken on the whole cell.
    power, row = Interval(1.0), []
    for c in [*near[:_ORDER], wide[_ORDER]]:
        row.append(c * power)
        power = power * half
    return _model(row)


@_equation("EQ-OPER-GAP-001")
def _exponential(x: Any) -> Any:
    """Return the exponential of an interval or a model.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    return admath.exp(x)


@_equation("EQ-OPER-GAP-001")
def _dense(model: TaylorModel) -> list[float]:
    """Return all coefficients of a model of one variable.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    return [float(c) for c in model.polynomial.dense_coefficients()]


@_equation("EQ-OPER-GAP-001")
def _primitive(model: TaylorModel, half: float) -> TaylorModel:
    """Return the integral of a model over ``x`` from the center of the cell.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """
    row = [Interval(c) * half / (k + 1) for k, c in enumerate(_dense(model))]
    # The last term is above the order; it is bounded.
    rest = (model.remainder + row.pop() / half) * Interval(-1.0, 1.0) * half
    found = _model([Interval(0.0), *row])
    return TaylorModel(found.polynomial, found.remainder + rest)


@dataclass(slots=True)
class _Cell:
    """One piece of the solution ``g``: a polynomial in ``(x - center)/half``.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """

    left: float
    right: float
    center: float
    half: float
    slope: list[float]
    level: float


@dataclass(slots=True)
class _Piece:
    """Models on one cell: ``D pi = factor * flow``, ``pi = factor * density``.

    ``f' = size * u``, and ``raised`` is the integral of ``u`` from the center.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """

    cell: _Cell
    flow: TaylorModel
    density: TaylorModel
    u: TaylorModel
    raised: TaylorModel
    ends: tuple[Interval, Interval]
    factor: Interval
    size: Interval


class _Diffusion:
    """The numerical solution for one diffusion and the lower bound.

    References:
        [EQ-OPER-GAP-001]. No other equation is evaluated.

    """

    @_equation("EQ-OPER-GAP-001")
    def __init__(
        self,
        drift: Program,
        spread: Program,
        interval: tuple[float, float],
        support: tuple[float, float],
        kinds: tuple[str, str],
    ) -> None:
        """Store the coefficients and choose steps for them.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        self.drift, self.spread = drift, spread
        self.a, self.b = interval
        self.support, self.kinds = support, kinds
        self.expansions: dict[float, tuple[list[float], list[float]]] = {}
        self.free: dict[int, float] = {}
        self.edges = self._mesh()
        self.pivot, self.scale = self._bottleneck()

    @_equation("EQ-OPER-GAP-001")
    def coefficients(self, x: float) -> tuple[list[float], list[float]]:
        """Return the series of ``b`` and ``D`` at a point.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        found = self.expansions.get(x)
        if found is None:
            found = _series(self.drift, x), _series(self.spread, x)
            self.expansions[x] = found
        return found

    @_equation("EQ-OPER-GAP-001")
    def _mesh(self) -> list[float]:
        """Return edges between which the solutions are given by their series.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        edges, x, width = [self.a], self.a, self.b - self.a
        while x < self.b:
            b, d = self.coefficients(x)
            if not d[0] > 0.0:
                raise ValueError("the diffusivity must be positive on the interval")
            speed = abs(b[0]) / d[0] + math.sqrt(abs(b[1]) / d[0]) + abs(d[1]) / d[0]
            step = min(0.05 * width, 1.0 / speed if speed else width)
            for row in (b, d):
                top = max(abs(row[0]), d[0])
                for k in range(5, _ORDER + 1):
                    if row[k]:
                        step = min(step, 0.5 * (top / abs(row[k])) ** (1.0 / k))
            if step < 1e-9 * width:
                raise ValueError("the coefficients change too fast for the interval")
            x = self.b if x + 1.01 * step >= self.b else x + step
            edges.append(x)
        return edges

    @_equation("EQ-OPER-GAP-001")
    def _bottleneck(self) -> tuple[int, float]:
        """Return the edge that is hardest to pass, between the largest masses.

        The second value is an estimate of the rate from the same numbers.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        level = [0.0]
        for x, y in zip(self.edges, self.edges[1:], strict=False):
            total = 0.0
            for node, weight in (
                (0.1127016653792583, 5.0),
                (0.5, 8.0),
                (0.8872983346207417, 5.0),
            ):
                b, d = self.coefficients(x + node * (y - x))
                total += weight / 18.0 * b[0] / d[0]
            level.append(level[-1] + total * (y - x))
        top = max(level)
        mass = [
            math.exp(v - top) / self.coefficients(x)[1][0]
            for v, x in zip(level, self.edges, strict=True)
        ]
        left = [0.0]
        for k in range(1, len(mass)):
            width = self.edges[k] - self.edges[k - 1]
            left.append(left[-1] + 0.5 * (mass[k] + mass[k - 1]) * width)

        @_equation("EQ-OPER-GAP-001")
        def resistance(k: int) -> float:
            """Return the logarithm of the masses over the flux density at an edge.

            References:
                [EQ-OPER-GAP-001]. No other equation is evaluated.

            """
            return math.log(left[k] * (left[-1] - left[k]) or 1e-300) - level[k]

        best = max(range(1, len(mass) - 1), key=resistance)
        share = left[best] * (left[-1] - left[best]) or 1e-300
        return best, left[-1] * math.exp(level[best] - top) / share

    @_equation("EQ-OPER-GAP-001")
    def expanded(
        self, x: float, state: State, rate: float
    ) -> tuple[list[float], list[float]]:
        """Return the series of ``g`` and ``l``: ``D g' + b g = l``, ``l' = -rate g``.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        b, d = self.coefficients(x)
        gs, ls = [state[0]], [state[1]]
        back = b[::-1]
        for k in range(_ORDER):
            total = ls[k] - sum(map(mul, back[_ORDER - k :], gs))
            for j in range(1, k + 1):
                if d[j]:
                    total -= d[j] * (k + 1 - j) * gs[k + 1 - j]
            gs.append(total / (d[0] * (k + 1)))
            ls.append(-rate * gs[k] / (k + 1))
        return gs, ls

    @_equation("EQ-OPER-GAP-001")
    def moved(self, x: float, y: float, state: State, rate: float) -> State:
        """Return the solution at another point; its size goes into the third entry.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        gs, ls = self.expanded(x, state, rate)
        g, flux = _value(gs, y - x), _value(ls, y - x)
        size = abs(g) + abs(flux)
        return g / size, flux / size, state[2] + math.log(size)

    @_equation("EQ-OPER-GAP-001")
    @_source("REF-BAKRY-EMERY-1985", where=None, relation="background")
    def tail(self, side: int, h: float) -> float:
        """Return a lower bound of the rate outside of the interval for ``g' = h g``.

        References:
            [EQ-OPER-GAP-001], [REF-BAKRY-EMERY-1985]. No other equation is evaluated.

        """
        start, limit = (
            (self.a, self.support[0]) if side == 0 else (self.b, self.support[1])
        )
        sign = -1.0 if side == 0 else 1.0
        waiting: list[tuple[float, float]] = []
        span, x = 0.25 * (self.b - self.a), start
        while math.isinf(limit) and len(waiting) < 12:
            waiting.append((x, x + sign * span))
            x += sign * span
            span *= 2.0
        waiting.append((x, limit))
        lowest, budget = _INF, 400
        while waiting:
            p, q = waiting.pop()
            if p == q:
                continue
            low = self._constant_rate(Interval(min(p, q), max(p, q)), h)
            budget -= 1
            if math.isfinite(q) and budget > 0:
                goal = self._constant_rate(Interval(p), h)
                if low < goal - 0.05 * abs(goal) - 1e-9:
                    middle = 0.5 * (p + q)
                    waiting += [(p, middle), (middle, q)]
                    continue
            lowest = min(lowest, low)
        return lowest

    @_equation("EQ-OPER-GAP-001")
    def _constant_rate(self, cell: Interval, h: float) -> float:
        """Return a lower bound of ``-b' - (b + D') h - D h^2`` on a cell.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        try:
            b = _enclosed(self.drift, cell, 1)
            total = -b[1]
            if h:
                d = _enclosed(self.spread, cell, 1)
                total = total - (b[0] + d[1]) * h - d[0] * h * h
        except (ArithmeticError, ValueError):
            return -_INF
        return -_INF if math.isnan(total.lo) else total.lo

    @_equation("EQ-OPER-GAP-001")
    def end_value(self, side: int, rate: float) -> float | None:
        """Return a constant ``h`` that proves a rate outside, or nothing.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        if side not in self.free:
            self.free[side] = self.tail(side, 0.0)
        if self.free[side] >= rate:
            return 0.0
        b, d = self.coefficients(self.a if side == 0 else self.b)
        half = -0.5 * (b[0] + d[1]) / d[0]
        root = half * half - (b[1] + rate) / d[0]
        if root <= 0.0:
            return None
        near = half - math.copysign(math.sqrt(root), half)
        for share in (1e-13, 1e-9, 1e-6, 1e-3, 0.03, 0.2, 0.5, 1.0):
            h = near + share * (half - near)
            if self.tail(side, h) >= rate:
                return h
        return None

    @_equation("EQ-OPER-GAP-001")
    def start(self, side: int, rate: float) -> State | None:
        """Return ``g`` and ``l`` at one end of the interval.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        b, d = self.coefficients(self.a if side == 0 else self.b)
        if self.kinds[side] == "reflecting":
            h: float | None = (1.0 if side == 0 else -1.0) * 1e10 / (self.b - self.a)
        else:
            h = self.end_value(side, rate)
        if h is None:
            return None
        flux = d[0] * h + b[0]
        size = 1.0 + abs(flux)
        return 1.0 / size, flux / size, 0.0

    @_equation("EQ-OPER-GAP-001")
    def balance(self, rate: float) -> float:
        """Return ``l/g`` from the left minus ``l/g`` from the right at the bottleneck.

        It is negative if the rate is too large for a proof.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        values = []
        for side in (0, 1):
            state = self.start(side, rate)
            if state is None:
                return -1.0
            path = (
                self.edges[: self.pivot + 1]
                if side == 0
                else self.edges[self.pivot :][::-1]
            )
            for x, y in zip(path, path[1:], strict=False):
                state = self.moved(x, y, state, rate)
                if state[0] <= 0.0:
                    return -1.0
            values.append(state[1] / state[0])
        return values[0] - values[1]

    @_equation("EQ-OPER-GAP-001")
    def best_rate(self) -> float:
        """Return the largest rate with a balance that is not negative, in floats.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        for side, kind in enumerate(self.kinds):
            if kind == "open" and self.end_value(side, 1e-12 * self.scale) is None:
                raise ValueError(
                    "the drift outside of the interval does not drive the process back "
                    "everywhere; try a wider interval"
                )
        low, high = 0.5 * self.scale, 0.5 * self.scale
        for _ in range(200):
            if self.balance(low) >= 0.0:
                break
            high, low = low, 0.5 * low
        else:
            raise ValueError(
                "no positive rate was found: the drift outside of the interval has to "
                "drive the process back; try a wider interval"
            )
        for _ in range(200):
            if high > low:
                break
            high = 2.0 * low
            if self.balance(high) >= 0.0:
                low = high
        for _ in range(80):
            middle = math.sqrt(low * high)
            if not low < middle < high:
                break
            if self.balance(middle) >= 0.0:
                low = middle
            else:
                high = middle
        return low

    @_equation("EQ-OPER-GAP-001")
    def cells(self, side: int, rate: float) -> list[_Cell]:
        """Return the pieces from one end to the bottleneck, from left to right.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        state = self.start(side, rate)
        assert state is not None
        x, stop = (self.a if side == 0 else self.b), self.edges[self.pivot]
        sign = 1.0 if side == 0 else -1.0
        half = 0.25 * (self.edges[1] - self.edges[0])
        found = []
        while x != stop:
            half = min(half, 0.5 * abs(stop - x))
            center = x + sign * half
            middle = self.moved(x, center, state, rate)
            gs = self.expanded(center, middle, rate)[0]
            tilt = _ratio([(k + 1) * c for k, c in enumerate(gs[1:])], gs)
            top = max(abs(tilt[0]), 1.0 / (self.b - self.a))
            last = max(abs(c) * half**k for k, c in list(enumerate(tilt))[-3:])
            b, d = self.coefficients(center)
            change = half * (abs(tilt[0]) + abs(b[0]) / d[0])
            if (last > 1e-16 * top or change > 2.0) and half > 1e-13 * abs(x):
                half *= 0.7
                continue
            end = center + sign * half
            if abs(stop - end) <= 1e-12 * (self.b - self.a):
                end = stop
            state = self.moved(center, end, middle, rate)
            # A little more than half of the cell, so that both ends are inside.
            wide = max(abs(x - center), abs(end - center)) * (1.0 + 2.0**-50)
            slope = [c / gs[0] * wide**k for k, c in enumerate(gs)]
            level = middle[2] + math.log(middle[0])
            found.append(_Cell(min(x, end), max(x, end), center, wide, slope, level))
            x = end
            half *= 1.3
        # The solution is one at the bottleneck.
        for cell in found:
            cell.level -= state[2] + math.log(state[0])
        return found if side == 0 else found[::-1]

    @_equation("EQ-OPER-GAP-001")
    def pieces(self, cells: Sequence[_Cell]) -> list[_Piece]:
        """Return the models of all functions of the proof on the cells.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        found: list[_Piece] = []
        potential = origin = Interval(0.0)
        for cell in cells:
            if cell.left == self.edges[self.pivot]:
                origin = potential
            b = _local(self.drift, cell.center, cell.half)
            d = _local(self.spread, cell.center, cell.half)
            quotient = _polynomial([0.0] * (_ORDER + 1)) + b / d
            level = _primitive(quotient, cell.half)
            flow: TaylorModel = _exponential(level)
            density: TaylorModel = flow * (1.0 / d)
            u = _polynomial(cell.slope)
            ends = (
                (Interval(cell.left) - cell.center) / cell.half,
                (Interval(cell.right) - cell.center) / cell.half,
            )
            before = level.evaluate([ends[0]])
            found.append(
                _Piece(
                    cell,
                    flow,
                    density,
                    u,
                    _primitive(u, cell.half),
                    ends,
                    potential - before,
                    _exponential(Interval(cell.level)),
                )
            )
            potential = potential - before + level.evaluate([ends[1]])
        # The flux density ``D pi`` is one at the bottleneck.
        for piece in found:
            piece.factor = _exponential(piece.factor - origin)
            if not 0.0 < piece.factor.lo <= piece.factor.hi < 1e300:
                raise ArithmeticError("the stationary law has too large a range")
        return found

    @_equation("EQ-OPER-GAP-001")
    def proof(self, rate: float) -> tuple[float, list[_Piece]] | None:
        """Return a proved lower bound near a rate, or nothing if it fails.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        if self.start(0, rate) is None or self.start(1, rate) is None:
            return None
        pieces = self.pieces([*self.cells(0, rate), *self.cells(1, rate)])
        split = next(
            k for k, p in enumerate(pieces) if p.cell.left == self.edges[self.pivot]
        )
        left = self._followed(0, pieces[:split], rate)
        right = self._followed(1, pieces[split:][::-1], rate)
        # ``-f/Q`` may only jump down.
        if (
            not left[0] > 0.0 < right[0]
            or not (left[1] * right[2]).hi <= (right[1] * left[2]).lo
        ):
            return None
        return min(left[0], right[0]), pieces

    @_equation("EQ-OPER-GAP-001")
    def _followed(
        self, side: int, pieces: Sequence[_Piece], rate: float
    ) -> tuple[float, Interval, Interval]:
        """Return the bound on one side, and ``f`` and ``Q`` at the bottleneck.

        ``Q`` grows from the end by the integral of ``|f| pi``.

        References:
            [EQ-OPER-GAP-001]. No other equation is evaluated.

        """
        sign = -1.0 if side == 0 else 1.0
        first = pieces[0]
        near, far = (0, 1) if side == 0 else (1, 0)
        state = self.start(side, rate)
        assert state is not None
        g = first.size * first.u.evaluate([first.ends[near]])
        flux = first.factor * first.flow.evaluate([first.ends[near]])
        f = Interval((-g * (state[1] / state[0])).midpoint)
        lowest = _INF
        if self.kinds[side] == "open":
            h = self.end_value(side, rate)
            assert h is not None
            lowest = self.tail(side, h)
            x = Interval(self.a if side == 0 else self.b)
            outside = (
                _enclosed(self.spread, x, 0)[0] * h + _enclosed(self.drift, x, 0)[0]
            )
            total = Interval((-f * flux / outside).hi)
            if not total.lo > 0.0 or not (sign * outside).hi < 0.0:
                return -1.0, f, total
        else:
            total = Interval((g * flux).midpoint)
        for piece in pieces:
            amount = piece.size * rate
            rise = piece.raised * amount
            value = rise + (f - rise.evaluate([piece.ends[near]]))
            filled = _primitive(
                value * piece.density * piece.factor * sign, piece.cell.half
            )
            start = filled.evaluate([piece.ends[near]])
            inside = (filled - start) * (-sign) + total
            size = inside.tight_bound()
            if not (size.lo > 0.0 and piece.u.tight_bound().lo > 0.0):
                return -1.0, f, total
            # ``f' D pi/rate - Q`` is nearly zero; divided by ``Q`` it is the relative
            # change of the rate. The numbers are brought to the size of one first.
            unit = 1.0 / size.hi
            excess = (
                piece.u * piece.flow * (piece.factor * piece.size * unit)
                - inside * unit
            )
            change = excess.bound() / (size * unit)
            lowest = min(lowest, (rate * (1.0 + change)).lo)
            f = value.evaluate([piece.ends[far]])
            total = inside.evaluate([piece.ends[far]])
        return lowest, f, total


@_equation("EQ-OPER-GAP-002")
def _energy_quotient(pieces: Sequence[_Piece]) -> float:
    """Return an upper bound of the rate from the energy and the variance of ``f``.

    References:
        [EQ-OPER-GAP-002]. No other equation is evaluated.

    """
    energy = mass = first = second = value = Interval(0.0)
    parts = []
    for p in pieces:
        energy = energy + _between(p.u * p.u * p.flow, p) * p.factor * p.size.square()
        f = p.raised * p.size
        moments = [
            _between(m, p) * p.factor
            for m in (p.density, f * p.density, f * f * p.density)
        ]
        start, stop = (f.evaluate([s]) for s in p.ends)
        parts.append((value - start, moments))
        value = value - start + stop
        mass = mass + moments[0]
    mean = (sum((v * m[0] + m[1] for v, m in parts), Interval(0.0)) / mass).midpoint
    for v, m in parts:
        v = v - mean
        first = first + v * m[0] + m[1]
        second = second + v.square() * m[0] + 2.0 * v * m[1] + m[2]
    return (energy / (second - first.square() / mass)).hi


@_equation("EQ-OPER-GAP-002")
def _between(model: TaylorModel, piece: _Piece) -> Interval:
    """Return the integral of a model over a cell.

    References:
        [EQ-OPER-GAP-002]. No other equation is evaluated.

    """
    whole = _primitive(model, piece.cell.half)
    return whole.evaluate([piece.ends[1]]) - whole.evaluate([piece.ends[0]])
