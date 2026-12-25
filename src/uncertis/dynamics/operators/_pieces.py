"""Polynomials on pieces whose ends follow the jumps of an invariant density.

If a branch of a map does not cover the interval, the density jumps at the end of its
image, and also at all later images of this point, each time by a smaller step. Equal
cells smear every one of these jumps. Here the pieces end at the computed images, so
what is left over of ``L g - g`` is small in the mean. It still has narrow spikes,
because the computed points are not the exact ones; their variation is of order one, but
it is forgotten after some steps, see
:class:`~uncertis.dynamics.operators._transfer.Memory`.

References:
    [EQ-OPER-ULAM-004], [REF-LASOTA-YORKE-1973], [REF-WORMELL-2019].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from functools import partial
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.dynamics.operators._transfer import (
    _LOCAL_ORDER,
    _inverse_model,
    _traced,
    _upper,
    model_integral,
    moved_variation,
)
from uncertis.dynamics.operators.expanding import ExpandingMap, value_on
from uncertis.numerics.autodiff.graph import Program
from uncertis.numerics.verified import Interval, TaylorModel, taylor_model_variables
from uncertis.numerics.verified.interval import enclose_constant

_LIMIT = 300


class Pieces:
    """Polynomials on pieces between the images of the ends of the branches.

    A function is one list with the Chebyshev coefficients of all pieces in turn.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """

    @_equation("EQ-OPER-ULAM-004")
    def __init__(self, system: ExpandingMap, degree: int = 10, grid: int = 12) -> None:
        """Choose the pieces and form the transfer operator for values at points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        self.system, self.width = system, degree + 1
        self.a, self.b = system.domain
        self.edges = self._edges(grid)
        n = self.width
        nodes = [math.cos(math.pi * (k + 0.5) / n) for k in range(n)]
        self.cosines = [
            [
                (2.0 if k else 1.0) / n * math.cos(math.pi * k * (j + 0.5) / n)
                for j in range(n)
            ]
            for k in range(n)
        ]
        self.points: list[float] = []
        self.rows: list[list[tuple[int, list[float]]]] = []
        for low, high in zip(self.edges, self.edges[1:], strict=False):
            for z in nodes:
                y = 0.5 * (low + high) + 0.5 * (high - low) * z
                row = []
                for branch in system.branches:
                    if branch.low.midpoint < y < branch.high.midpoint:
                        x = _traced(branch, y)
                        share = 1.0 / abs(float(branch.slope.evaluate([x])[0]))
                        k, s = self._place(x)
                        angle = math.acos(min(max(s, -1.0), 1.0))
                        row.append(
                            (k * n, [share * math.cos(j * angle) for j in range(n)])
                        )
                self.points.append(y)
                self.rows.append(row)

    @_equation("EQ-OPER-ULAM-004")
    def _edges(self, grid: int) -> list[float]:
        """Return the images of the ends of the branches, and a few other points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        width = self.b - self.a
        cuts = [b.left.midpoint for b in self.system.branches[1:]]
        found: list[float] = []

        @_equation("EQ-OPER-ULAM-004")
        def add(x: float) -> bool:
            """Add a point if it is new.

            References:
                [EQ-OPER-ULAM-004]. No other equation is evaluated.

            """
            if (
                min(abs(x - p) for p in (self.a, self.b, *found, self.a))
                < 1e-10 * width
            ):
                return False
            found.append(x)
            return True

        starts = []
        for branch in self.system.branches:
            for end in (branch.low, branch.high):
                if not (end.lo == end.hi and end.lo in self.system.domain):
                    starts.append(end.midpoint)
        for x in starts:
            size = 1.0
            while size > 1e-17 and len(found) < _LIMIT:
                # A point that is known already has known images.
                if (
                    not add(x)
                    or min((abs(x - c) for c in cuts), default=1.0) < 1e-10 * width
                ):
                    break
                for branch in self.system.branches:
                    if x < branch.right.midpoint:
                        break
                size /= abs(float(branch.slope.evaluate([x])[0]))
                x = min(max(float(branch.value.evaluate([x])[0]), self.a), self.b)
        for k in range(1, grid):
            add(self.a + width * k / grid)
        return [self.a, *sorted(found), self.b]

    @_equation("EQ-OPER-ULAM-004")
    def _place(self, x: float) -> tuple[int, float]:
        """Return the piece of a point and its position there between -1 and 1.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        k = min(max(bisect_right(self.edges, x) - 1, 0), len(self.edges) - 2)
        low, high = self.edges[k], self.edges[k + 1]
        return k, (2.0 * x - low - high) / (high - low)

    @_equation("EQ-OPER-ULAM-004")
    def _height(self, w: Sequence[float], k: int, x: Any) -> Any:
        """Return the polynomial of a piece at a number, interval or model.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        low, high = Interval(self.edges[k]), Interval(self.edges[k + 1])
        s = (x - (low + high) * 0.5) * (2.0 / (high - low))
        after = before = 0.0 * s
        for c in reversed(w[k * self.width + 1 : (k + 1) * self.width]):
            after, before = 2.0 * s * after - before + c, after
        return s * after - before + w[k * self.width]

    @_equation("EQ-OPER-ULAM-004")
    def fitted(self, values: Sequence[float]) -> list[float]:
        """Return coefficients from values at the points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n, found = self.width, []
        for k in range(0, len(values), n):
            part = values[k : k + n]
            found += [sum(map(mul, row, part)) for row in self.cosines]
        return found

    @_equation("EQ-OPER-ULAM-004")
    def solved(self, source: Sequence[float] | None) -> list[float]:
        """Return coefficients of ``w = source + L w``, or of the density.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n = self.width
        if source is None:
            w = ([1.0 / (self.b - self.a)] + [0.0] * (n - 1)) * (len(self.edges) - 1)
        else:
            w = list(source)
        term = w
        for _ in range(600):
            values = [
                sum([sum(map(mul, row, term[at : at + n])) for at, row in parts])
                for parts in self.rows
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
        """Return the values of a function near a point, from both sides of an edge.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        first, last = self._place(x.lo)[0], self._place(x.hi)[0]
        first -= x.lo <= self.edges[first] and first > 0
        found: Interval | None = None
        for k in range(first, last + 1):
            value = enclose_constant(self._height(w, k, x))
            found = value if found is None else found.hull(value)
        assert found is not None
        return found

    @_equation("EQ-OPER-ULAM-004")
    def norms(self, w: Sequence[float]) -> tuple[Interval, Interval]:
        """Return bounds of the integral of ``|w|`` and of the variation.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        n = self.width
        size = variation = Interval(0.0)
        last: Interval | None = None
        for k, (low, high) in enumerate(zip(self.edges, self.edges[1:], strict=False)):
            part = [Interval(abs(c)) for c in w[k * n : (k + 1) * n]]
            size = size + sum(part, Interval(0.0)) * (Interval(high) - low)
            # The polynomial of degree j runs j times between -1 and 1.
            variation = variation + sum(
                (2.0 * j * c for j, c in enumerate(part)), Interval(0.0)
            )
            left = enclose_constant(self._height(w, k, Interval(low)))
            if last is not None:
                variation = variation + (left - last).magnitude
            last = enclose_constant(self._height(w, k, Interval(high)))
        return size, variation

    @_equation("EQ-OPER-ULAM-004")
    def integral(
        self, w: Sequence[float], weight: Program, left: Interval, right: Interval
    ) -> Interval:
        """Return the integral of a smooth weight times ``w`` between two points.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        total = Interval(0.0)
        for k, (start, stop) in enumerate(
            zip(self.edges, self.edges[1:], strict=False)
        ):
            low = _upper(Interval(start), left)
            high = -_upper(Interval(-stop), -right)
            if high.hi <= low.lo:
                continue
            for end, sign in ((low, -1.0), (high, 1.0)):
                if end.lo < end.hi:
                    value = value_on(weight, end) * enclose_constant(
                        self._height(w, k, end)
                    )
                    total = total + sign * value * (end - end.midpoint)
            if low.midpoint < high.midpoint:
                inside = partial(self._weighted, w, weight, k)
                total = total + model_integral(inside, low.midpoint, high.midpoint)
        return total

    @_equation("EQ-OPER-ULAM-004")
    def _weighted(self, w: Sequence[float], weight: Program, k: int, y: Any) -> Any:
        """Return a weight times the polynomial of a piece.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        return _on_model(weight, y) * self._height(w, k, y)

    @_equation("EQ-OPER-ULAM-004")
    def source(
        self, weight: Program, swing: float, height: float, w: Sequence[float]
    ) -> tuple[list[float], tuple[Program, list[float], Interval]]:
        """Return ``weight * w`` as coefficients, as factors, and its variation.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        values = []
        for place, x in enumerate(self.points):
            k = place // self.width
            values.append(float(weight.evaluate([x])[0]) * self._float(w, k, x))
        top = max(
            sum(map(abs, w[k : k + self.width])) for k in range(0, len(w), self.width)
        )
        variation = Interval(swing) * top + Interval(height) * self.norms(w)[1]
        return self.fitted(values), (weight, list(w), variation)

    @_equation("EQ-OPER-ULAM-004")
    def _float(self, w: Sequence[float], k: int, x: float) -> float:
        """Return the polynomial of a piece in floats.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        low, high = self.edges[k], self.edges[k + 1]
        angle = math.acos(min(max((2.0 * x - low - high) / (high - low), -1.0), 1.0))
        part = w[k * self.width : (k + 1) * self.width]
        return sum(c * math.cos(j * angle) for j, c in enumerate(part))

    @_equation("EQ-OPER-ULAM-004")
    def _breaks(self) -> list[Interval]:
        """Return enclosures of all points where ``L g - g`` may jump, in order.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        found = [Interval(x) for x in self.edges]
        for branch in self.system.branches:
            for end, image in (
                (branch.left, branch.image(0)),
                (branch.right, branch.image(1)),
            ):
                found.append(branch.at(end).hull(image))
            for x in self.edges:
                if branch.left.hi < x < branch.right.lo:
                    found.append(branch.at(Interval(x)))
        found.sort(key=lambda p: p.lo)
        merged = [found[0]]
        for point in found[1:]:
            if point.lo <= merged[-1].hi:
                merged[-1] = merged[-1].hull(point)
            else:
                merged.append(point)
        return merged

    @_equation("EQ-OPER-ULAM-004")
    def leftover(
        self, w: Sequence[float], source: tuple[Program, list[float], Interval] | None
    ) -> tuple[Interval, Interval]:
        """Return bounds of the size and the variation of ``source + L w - w``.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        mass, wobble = self.norms(w)
        rough = moved_variation(self.system, self.value, w, mass, wobble)
        # Nothing is larger than its mean and its variation together.
        width = Interval(self.b) - self.a
        top = mass / width + wobble + mass / width + rough
        if source is not None:
            rough = rough + source[2]
            swell = value_on(source[0], Interval(self.a, self.b)).magnitude
            top = top + swell * max(
                sum(map(abs, source[1][k : k + self.width]))
                for k in range(0, len(w), self.width)
            )
        size = Interval(0.0)
        breaks = self._breaks()
        for point in breaks:
            size = size + top * Interval(point.width)
        for before, after in zip(breaks, breaks[1:], strict=False):
            low, high = before.hi, after.lo
            size = size + self._rest(w, source, low, high) * (Interval(high) - low)
        return size, rough + wobble

    @_equation("EQ-OPER-ULAM-004")
    def _rest(
        self,
        w: Sequence[float],
        source: tuple[Program, list[float], Interval] | None,
        low: float,
        high: float,
    ) -> Interval:
        """Return a bound of ``|source + L w - w|`` where nothing jumps.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        y = taylor_model_variables([Interval(low, high)], _LOCAL_ORDER)[0]
        middle = 0.5 * (low + high)
        here = self._place(middle)[0]
        rest: Any = -self._height(w, here, y)
        if source is not None:
            rest = rest + _on_model(source[0], y) * self._height(source[1], here, y)
        for branch in self.system.branches:
            if branch.low.midpoint < middle < branch.high.midpoint:
                x, share, _ = _inverse_model(branch, middle, y)
                there = self._place(_traced(branch, middle))[0]
                rest = rest + branch.sign * share * self._height(w, there, x)
        return Interval(rest.bound().magnitude)


@_equation("EQ-OPER-ULAM-004")
def _on_model(program: Program, y: TaylorModel) -> Any:
    """Return the values of a program on a model.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    return program.evaluate([y], constant=enclose_constant)[0]
