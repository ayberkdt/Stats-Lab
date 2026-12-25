"""Differential equations with memory: derivatives of any order up to one.

References:
    [EQ-FRAC-IVP-001], [EQ-FRAC-IVP-002], [REF-DIETHELM-2010], [REF-BRUNNER-2004].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_real,
    integer_at_least,
    largest_error,
    positive_real,
)
from uncertis.numerics.fractional.mittag_leffler import reciprocal_gamma
from uncertis.numerics.linalg import Vector, lu_solve
from uncertis.numerics.quadrature.gauss import power_gauss_rule

__all__ = ["FractionalSolution", "solve_fractional"]

RightHandSide = Callable[[float, Vector], Sequence[float]]
Rows = list[list[float]]


@dataclass(frozen=True)
class FractionalSolution:
    """The solution of an equation with memory, as a function of the time.

    Attributes:
        duration: The end of the time.
        error: The largest difference from the solution with half as many pieces. It
            estimates the error of that coarser solution, so it is usually far above
            the error of this one. It is not a bound.
        pieces: Number of polynomials that were joined between two switches.

    References:
        [EQ-FRAC-IVP-002]. No other equation is evaluated.

    """

    duration: float
    error: float
    pieces: int
    _marks: tuple[float, ...] = field(repr=False)
    _grid: _Grid = field(repr=False, compare=False)
    _values: tuple[tuple[Rows, ...], ...] = field(repr=False, compare=False)

    @_equation("EQ-FRAC-IVP-002")
    def __call__(self, time: float) -> Vector:
        """Return all components at a time.

        Raises:
            ValueError: If the time lies outside of the solution.

        References:
            [EQ-FRAC-IVP-002]. The polynomial of the piece.

        """
        t = finite_real(time, "time")
        if not 0.0 <= t <= self.duration:
            raise ValueError("time must lie between zero and the duration")
        part = min(bisect_right(self._marks, t), len(self._values)) - 1
        low, high = self._marks[part], self._marks[part + 1]
        place = (t - low) / (high - low) * self.pieces
        piece = min(int(place), self.pieces - 1)
        shares = self._grid.shares(piece, place - piece)
        return tuple(
            math.fsum(map(mul, shares, column))
            for column in zip(*self._values[part][piece], strict=True)
        )


@_equation("EQ-FRAC-IVP-001")
@_equation("EQ-FRAC-IVP-002")
@_source("REF-DIETHELM-2010", where=None, relation="background")
@_source("REF-BRUNNER-2004", where=None, relation="background")
def solve_fractional(
    right: RightHandSide,
    orders: float | Sequence[float],
    start: Sequence[float],
    duration: float,
    *,
    switches: Sequence[float] = (),
    tolerance: float = 1e-9,
    nodes: int = 12,
    largest: int = 256,
) -> FractionalSolution:
    """Solve ``D^a x = f(t, x)`` with the derivatives of Caputo and ``x(0)`` given.

    Every component can have its own order. For an order between one and two take the
    ordinary derivative as another component: ``D^1.4 x = f`` is ``x' = v`` together
    with ``D^0.4 v = f``. A spring with memory, ``m x'' + c D^a x + k x = u``, needs a
    third component ``w = D^a x``, which obeys ``D^(1 - a) w = v`` with ``w(0) = 0``.

    The solution has no Taylor series at the start; it contains powers such as ``t^a``.
    In the first piece it is therefore a polynomial in a root of the time. In the other
    pieces, all of the same length, it is a polynomial in the time.

    Args:
        right: The function ``f``. It is called at places that need not follow each
            other in time.
        orders: The order of each component, above zero and at most one. A single
            number holds for all.
        start: The values at time zero.
        duration: The end of the time.
        switches: Times at which the function ``f`` or its slope jumps, in ascending
            order, for example when a load is applied. Each of them starts a new first
            piece. A jump that is not named here is usually refused.
        tolerance: Wanted error, relative to the largest value if that is above one. The
            number of pieces is doubled until two solutions agree.
        nodes: Number of nodes in every piece after the first one.
        largest: Largest number of pieces between two switches. The time grows with its
            square.

    Raises:
        ValueError: If an argument is out of range.
        ArithmeticError: If the solutions do not agree with ``largest`` pieces. The
            solution may grow without limit within the duration.

    References:
        [EQ-FRAC-IVP-001], [EQ-FRAC-IVP-002], [REF-DIETHELM-2010], [REF-BRUNNER-2004].
        Collocation for the integral equation.

    """
    x0 = tuple(finite_real(v, "start") for v in start)
    given = [orders] * len(x0) if isinstance(orders, int | float) else [*orders]
    powers = tuple(finite_real(a, "orders") for a in given)
    if not x0 or len(powers) != len(x0) or not all(0.0 < a <= 1.0 for a in powers):
        raise ValueError(
            "every component needs a start and an order above zero and at most one"
        )
    end, goal = (
        positive_real(duration, "duration"),
        positive_real(tolerance, "tolerance"),
    )
    marks = (0.0, *(finite_real(v, "switches") for v in switches), end)
    if any(b <= a for a, b in pairwise(marks)):
        raise ValueError("switches must ascend and lie within the duration")
    count = integer_at_least(nodes, "nodes", minimum=3)
    limit = integer_at_least(largest, "largest", minimum=2)
    _check_count(right, end, x0)
    root = _root(powers)
    coarse: FractionalSolution | None = None
    pieces, extra, reason = 1, 8, ""
    while pieces <= limit:
        grid = _Grid(count, min(count + extra, 80), root, sorted(set(powers)))
        try:
            values = _collocated(right, powers, x0, marks, pieces, grid)
        except (ArithmeticError, ValueError) as problem:
            values, coarse, reason = None, None, str(problem)
        if values is not None:
            fine = FractionalSolution(end, math.inf, pieces, marks, grid, values)
            if coarse is not None:
                error, size = _difference(fine, coarse)
                if error <= goal * max(1.0, size) and math.isfinite(error):
                    return replace(fine, error=error)
                reason = f"the last two solutions differ by {error:.1e}"
            coarse = fine
        pieces, extra = 2 * pieces, extra + 6
    raise ArithmeticError(f"{limit} pieces are not enough; {reason}")


@_equation("EQ-FRAC-IVP-001")
def _check_count(right: RightHandSide, end: float, start: Vector) -> None:
    """Refuse a right-hand side with another number of entries than the start.

    Raises:
        ValueError: If the numbers differ.

    References:
        [EQ-FRAC-IVP-001]. No equation is evaluated.

    """
    try:
        count = len(right(0.5 * end, start))
    except (ArithmeticError, ValueError):
        return  # the start need not be a possible state at another time
    if count != len(start):
        raise ValueError(f"the right-hand side must have {len(start)} entries")


@_equation("EQ-FRAC-IVP-002")
def _root(powers: Sequence[float]) -> int:
    """Return ``q`` for which all powers ``t^a`` are smooth in ``t^(1/q)``.

    References:
        [EQ-FRAC-IVP-002]. The exponents ``q a`` are at least three and nearly whole.

    """
    if min(powers) == 1.0:
        return 1
    first = math.ceil(3.0 / min(powers))
    return min(
        range(first, first + 11),
        key=lambda q: (round(max(abs(q * a - round(q * a)) for a in powers), 9), q),
    )


@_equation("EQ-FRAC-IVP-002")
def _difference(
    fine: FractionalSolution, coarse: FractionalSolution
) -> tuple[float, float]:
    """Return the largest difference of two solutions and the largest value.

    References:
        [EQ-FRAC-IVP-002]. At places between the nodes, also close to the start.

    """
    errors, sizes = [], []
    near = [2.0 ** (-3 * k) for k in range(1, 9)]
    for low, high in pairwise(fine._marks):
        for piece in range(fine.pieces):
            shares = (*near, 0.3, 0.6, 1.0) if piece == 0 else (0.03, 0.37, 0.71, 1.0)
            for share in shares:
                t = low + (high - low) * min((piece + share) / fine.pieces, 1.0)
                for a, b in zip(fine(t), coarse(t), strict=True):
                    errors.append(a - b)
                    sizes.append(a)
    return largest_error(errors), largest_error(sizes)


class _Grid:
    """Nodes on the pieces and the integrals of their polynomials.

    References:
        [EQ-FRAC-IVP-002].

    """

    @_equation("EQ-FRAC-IVP-002")
    def __init__(
        self, count: int, first: int, root: int, powers: Sequence[float]
    ) -> None:
        """Prepare the nodes and the integrals up to a node of the same piece.

        References:
            [EQ-FRAC-IVP-002]. Gauss rules with the weight ``(1 - r)^(a - 1)``.

        """
        self.root = root
        self.inner: _Nodes = _Nodes(first)
        self.outer: _Nodes = _Nodes(count)
        self._far: dict[tuple[float, int, bool], Rows] = {}
        self.own: dict[float, tuple[Rows, Rows]] = {}
        for a in powers:
            pair = []
            for nodes, q in ((self.inner, root), (self.outer, 1)):
                places, weights = power_gauss_rule(len(nodes.places) + q + 12, a - 1.0)
                loads = [
                    w
                    / a
                    * q
                    * r ** (q - 1)
                    * math.fsum(r**k for k in range(q)) ** (a - 1)
                    for r, w in zip(places, weights, strict=True)
                ]
                pair.append(
                    [
                        nodes.combined(
                            [
                                (z * r, z ** (q * a) * v)
                                for r, v in zip(places, loads, strict=True)
                            ]
                        )
                        for z in nodes.places
                    ]
                )
            self.own[a] = (pair[0], pair[1])

    @_equation("EQ-FRAC-IVP-002")
    def shares(self, piece: int, place: float) -> list[float]:
        """Return the values of the polynomials at a place of a piece.

        References:
            [EQ-FRAC-IVP-002]. No other equation is evaluated.

        """
        if piece:
            return self.outer.values(place)
        return self.inner.values(place ** (1.0 / self.root))

    @_equation("EQ-FRAC-IVP-002")
    def reach(self, power: float, gap: float, first: bool) -> list[float]:
        """Return the integrals over an earlier piece for a node after its end.

        The kernel is nearly infinite if the node is close to the earlier piece. The
        rule is then refined towards its end.

        Args:
            power: The order ``a``.
            gap: The distance of the node from the end, in lengths of the piece.
            first: Whether the polynomials of the piece are those in a root of the time.

        References:
            [EQ-FRAC-IVP-002]. Gauss rules on parts that are not longer than 1.5 times
            their distance from the node.

        """
        nodes, q = (self.inner, self.root) if first else (self.outer, 1)
        rule = []
        for u, w in _refined(gap / q):
            # The distance from the end of the piece keeps its digits if it is small.
            away = -math.expm1(q * math.log1p(-u)) if q > 1 else u
            share = w * (gap + away) ** (power - 1.0) * q * (1.0 - u) ** (q - 1)
            rule.append((1.0 - u, share))
        return nodes.combined(rule)

    @_equation("EQ-FRAC-IVP-002")
    def far(self, power: float, distance: int, first: bool) -> Rows:
        """Return the integrals over an earlier piece, for all nodes of a later one.

        References:
            [EQ-FRAC-IVP-002]. They depend only on the distance of the pieces.

        """
        key = (power, distance, first)
        if key not in self._far:
            self._far[key] = [
                self.reach(power, distance - 1 + x, first) for x in self.outer.places
            ]
        return self._far[key]


class _Nodes:
    """Zeros of a Chebyshev polynomial between zero and one.

    References:
        [EQ-FRAC-IVP-002].

    """

    @_equation("EQ-FRAC-IVP-002")
    def __init__(self, count: int) -> None:
        """Prepare the places and the weights of the interpolation.

        References:
            [EQ-FRAC-IVP-002]. The barycentric formula.

        """
        angles = [math.pi * (k + 0.5) / count for k in range(count)]
        self.places = [math.sin(0.5 * v) ** 2 for v in angles]
        self._weights = [(-1.0) ** k * math.sin(v) for k, v in enumerate(angles)]

    @_equation("EQ-FRAC-IVP-002")
    def values(self, place: float) -> list[float]:
        """Return the values of all polynomials that are one at a node, zero elsewhere.

        References:
            [EQ-FRAC-IVP-002]. The barycentric formula.

        """
        if place in self.places:
            return [float(p == place) for p in self.places]
        parts = [
            w / (place - p) for w, p in zip(self._weights, self.places, strict=True)
        ]
        total = math.fsum(parts)
        return [v / total for v in parts]

    @_equation("EQ-FRAC-IVP-002")
    def combined(self, rule: Sequence[tuple[float, float]]) -> list[float]:
        """Return the integrals of all polynomials for a rule of places and weights.

        References:
            [EQ-FRAC-IVP-002]. No other equation is evaluated.

        """
        rows = [[w * v for v in self.values(r)] for r, w in rule]
        return [math.fsum(column) for column in zip(*rows, strict=True)]


@_equation("EQ-FRAC-IVP-002")
def _refined(gap: float) -> list[tuple[float, float]]:
    """Return a rule between zero and one, refined towards zero.

    References:
        [EQ-FRAC-IVP-002]. No part is longer than 1.5 times its distance from ``-gap``.

    """
    places, weights = power_gauss_rule(12)
    rule, low = [], 0.0
    while low < 1.0:
        high = min(1.0, low + min(1.5 * (low + gap), 0.5))
        rule += [
            (low + (high - low) * r, (high - low) * w)
            for r, w in zip(places, weights, strict=True)
        ]
        low = high
    return rule


@_equation("EQ-FRAC-IVP-001")
@_equation("EQ-FRAC-IVP-002")
def _collocated(
    right: RightHandSide,
    powers: Vector,
    start: Vector,
    marks: Vector,
    pieces: int,
    grid: _Grid,
) -> tuple[tuple[Rows, ...], ...]:
    """Return the values at the nodes of all pieces, one piece after the other.

    References:
        [EQ-FRAC-IVP-001], [EQ-FRAC-IVP-002]. The integral equation at every node.

    """
    factors = [reciprocal_gamma(a) for a in powers]
    # For every part between two switches the rates at the nodes of its pieces.
    past: list[list[list[tuple[float, ...]]]] = []
    found: list[tuple[Rows, ...]] = []
    guess: Sequence[float] = start
    for low, high in pairwise(marks):
        length = (high - low) / pieces
        scales = [length**a * c for a, c in zip(powers, factors, strict=True)]
        rates: list[list[tuple[float, ...]]] = []
        solved: list[Rows] = []
        for piece in range(pieces):
            nodes = grid.outer if piece else grid.inner
            # Times since the last switch; close to it they are tiny.
            since = [
                length * (piece + z if piece else z**grid.root) for z in nodes.places
            ]
            times = [low + v for v in since]
            known = [[*start] for _ in times]
            for k, (a, c) in enumerate(zip(powers, scales, strict=True)):
                for i, v in enumerate(since):
                    known[i][k] += factors[k] * _remembered(
                        a, k, v, marks, past, pieces, grid
                    )
                for j, earlier in enumerate(rates):
                    for i, row in enumerate(grid.far(a, piece - j, j == 0)):
                        known[i][k] += c * sum(map(mul, row, earlier[k]))
            weights = [
                [[c * v for v in row] for row in grid.own[a][1 if piece else 0]]
                for a, c in zip(powers, scales, strict=True)
            ]
            values = _piece(right, times, known, weights, guess)
            guess = values[-1]
            solved.append(values)
            rows = [right(t, tuple(x)) for t, x in zip(times, values, strict=True)]
            rates.append([*zip(*rows, strict=True)])
        past.append(rates)
        found.append(tuple(solved))
    return tuple(found)


@_equation("EQ-FRAC-IVP-001")
def _remembered(
    power: float,
    component: int,
    since: float,
    marks: Vector,
    past: Sequence[Sequence[Sequence[tuple[float, ...]]]],
    pieces: int,
    grid: _Grid,
) -> float:
    """Return the integral over all parts before the last switch.

    References:
        [EQ-FRAC-IVP-001]. The integral of ``(t - s)^(a - 1) f(s)`` over earlier parts.

    """
    total = 0.0
    for part, rates in enumerate(past):
        length = (marks[part + 1] - marks[part]) / pieces
        between = marks[len(past)] - marks[part + 1]
        for piece, rate in enumerate(rates):
            gap = (since + between) / length + (pieces - 1 - piece)
            row = grid.reach(power, gap, piece == 0)
            total += length**power * sum(map(mul, row, rate[component]))
    return total


@_equation("EQ-FRAC-IVP-002")
def _piece(
    right: RightHandSide,
    times: Sequence[float],
    known: Rows,
    weights: Sequence[Rows],
    guess: Sequence[float],
) -> Rows:
    """Return the values at the nodes of one piece, by the method of Newton.

    References:
        [EQ-FRAC-IVP-002]. The slopes of the right-hand side are difference quotients;
        they decide the number of steps, not the result.

    """
    n, d = len(times), len(guess)
    x = [[*guess] for _ in times]
    last = math.inf
    for _ in range(40):
        rows: list[list[float]] = [[] for _ in range(n * d)]
        rates = []
        slopes = []
        for t, state in zip(times, x, strict=True):
            here = [float(v) for v in right(t, tuple(state))]
            if len(here) != d or not all(map(math.isfinite, here)):
                raise ArithmeticError("the right-hand side is not finite")
            rates.append(here)
            columns = []
            for m in range(d):
                step = 1e-7 * (1.0 + abs(state[m]))
                moved = [v + step * (k == m) for k, v in enumerate(state)]
                columns.append(
                    [
                        (p - q) / step
                        for p, q in zip(right(t, tuple(moved)), here, strict=True)
                    ]
                )
            slopes.append(columns)
        rest = []
        for i in range(n):
            for k in range(d):
                row = weights[k][i]
                total = math.fsum(w * rates[j][k] for j, w in enumerate(row))
                rest.append(known[i][k] + total - x[i][k])
                rows[i * d + k] = [
                    float(i == j and k == m) - w * slopes[j][m][k]
                    for j, w in enumerate(row)
                    for m in range(d)
                ]
        change = lu_solve(tuple(map(tuple, rows)), tuple(rest))
        for i in range(n):
            x[i] = [v + change[i * d + k] for k, v in enumerate(x[i])]
        size = largest_error(change)
        scale = 1.0 + max(abs(v) for state in x for v in state)
        if not math.isfinite(size):
            break
        if size <= 1e-14 * scale or (size <= 1e-11 * scale and size >= 0.5 * last):
            return x
        last = size
    raise ArithmeticError("the equations of a piece were not solved")
