"""Expanding maps of an interval and proved bounds of their slopes.

A map whose slopes are larger than one in absolute value pulls neighbours apart at every
step. How it does so is summed up in two numbers: a lower bound of ``|T'|`` and an upper
bound of ``|T''|/T'^2``. They bound the variation of densities along the orbit,
``Var(L^k f) <= kappa Var(f) + B |f|_1`` ([EQ-OPER-ULAM-001]), and this inequality
carries all proofs of :mod:`uncertis.dynamics.operators.invariant`.

Main entry points:
    ``ExpandingMap``: the map from its branches, or folded from one increasing function.
    ``ExpandingMap.variation_constants``: ``kappa`` and ``B`` for some steps.

Assumptions:
    Finitely many branches, each with a continuous second derivative and slopes larger
    than one in absolute value. The value of a branch at one of its ends counts as an
    end of the interval if its enclosure, narrower than ``1e-9`` of the interval,
    contains it.

Common pitfalls:
    - A cut at an irrational number has to be given as an interval that contains it; the
      double next to it belongs to another map. :meth:`ExpandingMap.folded` finds the
      cuts.
    - A map with a slope of one at a point, as for intermittency, is refused.

References:
    [EQ-OPER-ULAM-001], [REF-LASOTA-YORKE-1973], [REF-LI-1976].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified import Interval
from uncertis.numerics.verified.interval import enclose_constant

__all__ = ["ExpandingMap"]

Function = Callable[[Any], Any]
Number = float | int | Fraction | Interval

_UNIT = 2.0**-53


@_equation("EQ-OPER-ULAM-001")
def value_on(program: Program, x: Interval) -> Interval:
    """Return the values of a program on an interval.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """
    return enclose_constant(program.evaluate([x], constant=enclose_constant)[0])


class Branch:
    """One branch of a map with the bounds of its derivatives.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """

    __slots__ = (
        "bend",
        "distortion",
        "high",
        "interior",
        "left",
        "low",
        "right",
        "sign",
        "slope",
        "stretch",
        "value",
    )

    @_equation("EQ-OPER-ULAM-001")
    def __init__(
        self,
        left: Interval,
        right: Interval,
        function: Function,
        domain: tuple[float, float] | None,
    ) -> None:
        """Record the function and bound its slopes.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        self.left, self.right = left, right
        self.value = trace_program(lambda x: (function(x[0]),), 1)
        self.slope = self.value.jacobian()
        self.bend = self.slope.jacobian()
        self.stretch, self.distortion, self.sign = self._slopes()
        ends = [value_on(self.value, p) for p in (left, right)]
        self.interior = 0
        if domain is None:
            domain, width = (ends[0].midpoint, ends[1].midpoint), math.inf
        else:
            width = domain[1] - domain[0]
        for k, end in enumerate(ends):
            if end.lo < domain[0] - 1e-9 * width or end.hi > domain[1] + 1e-9 * width:
                raise ValueError("a branch leaves the interval")
            for border in domain:
                if end.width <= 1e-9 * width and end.contains(border):
                    ends[k] = Interval(border)
                    break
            else:
                self.interior += 1
        self.low, self.high = ends if self.sign > 0.0 else (ends[1], ends[0])

    @_equation("EQ-OPER-ULAM-001")
    def at(self, x: Interval) -> Interval:
        """Return the values of the branch on an interval.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        return value_on(self.value, x)

    @_equation("EQ-OPER-ULAM-001")
    def _slopes(self) -> tuple[float, float, float]:
        """Return bounds of ``1/|T'|`` and ``|T''|/T'^2`` and the sign of ``T'``.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        a, b, pieces = self.left.lo, self.right.hi, 64
        stretch = distortion = 0.0
        signs = set()
        for k in range(pieces):
            cell = Interval(a + (b - a) * k / pieces, a + (b - a) * (k + 1) / pieces)
            if k == 0:
                cell = cell.hull(Interval(a))
            if k == pieces - 1:
                cell = cell.hull(Interval(b))
            middle = Interval(cell.midpoint)
            bend = value_on(self.bend, cell)
            slope = value_on(self.slope, middle) + bend * (cell - middle)
            if slope.contains(0.0) or not math.isfinite(slope.magnitude):
                raise ValueError("a branch must be monotone with bounded derivatives")
            signs.add(math.copysign(1.0, slope.midpoint))
            stretch = max(stretch, (1.0 / slope).magnitude)
            distortion = max(distortion, (bend / slope.square()).magnitude)
        if len(signs) != 1:
            raise ValueError("a branch must be monotone")
        return stretch, distortion, signs.pop()

    @_equation("EQ-OPER-ULAM-001")
    def image(self, end: int) -> Interval:
        """Return the value at the left or the right end.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        return self.low if (self.sign > 0.0) == (end == 0) else self.high

    @_equation("EQ-OPER-ULAM-001")
    def preimage(self, y: Interval, guess: float) -> Interval:
        """Return an enclosure of the point of the branch with the value ``y``.

        Raises:
            ArithmeticError: If no enclosure is found.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        target, x = y.midpoint, guess
        low, high = self.left.lo, self.right.hi
        step = high - low
        for _ in range(100):
            value = float(self.value.evaluate([x])[0]) - target
            fresh = x - value / float(self.slope.evaluate([x])[0])
            fresh = min(max(fresh, low), high)
            done = abs(fresh - x) >= abs(step) and abs(step) < 1e-12 * (high - low)
            step, x = fresh - x, fresh
            if step == 0.0 or done:
                break
        point = Interval(x)
        gap = value_on(self.value, point) - y
        radius = (
            4.0 * _UNIT * max(abs(x), abs(low), abs(high))
            + 2.0 * self.stretch * gap.magnitude
        )
        for _ in range(20):
            cell = Interval(x - radius, x + radius)
            image = point - gap / value_on(self.slope, cell)
            if cell.contains(image):
                return image
            radius *= 4.0
        raise ArithmeticError("a point could not be traced back through a branch")


class ExpandingMap:
    """A map of an interval from its branches, with proved bounds of its slopes.

    Args:
        branches: ``(left, right, function)`` for each branch from left to right. The
            ends may be numbers, fractions or intervals that contain them; the right end
            of one branch is the left end of the next. Each function maps its piece into
            the interval, is monotone there and is written with operators and
            :class:`~uncertis.numerics.admath`.
        domain: The interval.

    Attributes:
        domain: The interval.
        expansion: Proved lower bound of ``|T'|``.
        distortion: Proved upper bound of ``|T''|/T'^2``.
        covering: Whether every branch covers the whole interval.

    References:
        [EQ-OPER-ULAM-001], [REF-LASOTA-YORKE-1973].

    """

    __slots__ = ("branches", "covering", "distortion", "domain", "expansion")

    @_equation("EQ-OPER-ULAM-001")
    def __init__(
        self,
        branches: Sequence[tuple[Number, Number, Function]],
        *,
        domain: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Check the branches and bound their slopes.

        Raises:
            ValueError: If the branches do not fit together, leave the interval, are not
                monotone or do not expand.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        a, b = float(domain[0]), float(domain[1])
        if not (math.isfinite(a) and math.isfinite(b) and a < b):
            raise ValueError("domain needs two finite ends in ascending order")
        ends = [(interval_of(left), interval_of(right)) for left, right, _ in branches]
        if not ends or not (ends[0][0].contains(a) and ends[-1][1].contains(b)):
            raise ValueError("the branches must cover the domain")
        for (left, right), after in zip(
            ends, [*ends[1:], (Interval(b), Interval(b))], strict=True
        ):
            if (
                not left.hi < right.lo
                or right.lo > after[0].hi
                or right.hi < after[0].lo
            ):
                raise ValueError(
                    "the branches must follow each other from left to right"
                )
        self.domain = (a, b)
        self.branches = tuple(
            Branch(left, right, function, self.domain)
            for (left, right), (_, _, function) in zip(ends, branches, strict=True)
        )
        stretch = max(branch.stretch for branch in self.branches)
        if not stretch < 1.0:
            raise ValueError("the slopes must be larger than one in absolute value")
        self.expansion = (1.0 / Interval(stretch)).lo
        self.distortion = max(branch.distortion for branch in self.branches)
        self.covering = all(branch.interior == 0 for branch in self.branches)

    @classmethod
    @_equation("EQ-OPER-ULAM-001")
    def folded(cls, lift: Function) -> ExpandingMap:
        """Return ``x -> lift(x) mod 1`` on ``[0, 1]`` for an increasing function.

        The interval is cut where the function passes a whole number. If the function is
        a whole number at zero and at one, every branch covers the interval.

        Args:
            lift: The function, written with operators and
                :class:`~uncertis.numerics.admath`.

        Raises:
            ValueError: If the function does not increase.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        whole = Branch(Interval(0.0), Interval(1.0), lift, None)
        if whole.sign < 0.0:
            raise ValueError("the function must increase")
        low, high = (whole.at(Interval(v)) for v in (0.0, 1.0))
        first, last = (whole_number(v) for v in (low, high))
        cuts, guess = [Interval(0.0)], 0.0
        start = math.floor(low.midpoint) if first is None else first
        for level in range(
            start + 1, math.ceil(high.midpoint) if last is None else last
        ):
            cuts.append(whole.preimage(Interval(float(level)), guess))
            guess = cuts[-1].midpoint
        cuts.append(Interval(1.0))
        return cls(
            [
                (left, right, lambda x, k=start + k: lift(x) - k)
                for k, (left, right) in enumerate(zip(cuts, cuts[1:], strict=False))
            ]
        )

    @_equation("EQ-OPER-ULAM-001")
    def __call__(self, x: float) -> float:
        """Return the image of a point.

        Raises:
            ValueError: If the point is outside of the domain.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        if not self.domain[0] <= x <= self.domain[1]:
            raise ValueError("the point is outside of the domain")
        for branch in self.branches:
            if x < branch.right.midpoint:
                break
        return min(
            max(float(branch.value.evaluate([x])[0]), self.domain[0]), self.domain[1]
        )

    @_equation("EQ-OPER-ULAM-001")
    @_source("REF-LASOTA-YORKE-1973", where=None, relation="background")
    def variation_constants(self, steps: int = 1) -> tuple[Interval, Interval]:
        """Return ``kappa`` and ``B`` with ``Var(L^k f) <= kappa Var(f) + B |f|_1``.

        Args:
            steps: The number of steps ``k``.

        Raises:
            ValueError: If the iterated map has too many pieces.

        References:
            [EQ-OPER-ULAM-001], [REF-LASOTA-YORKE-1973]. No other equation is evaluated.

        """
        width = Interval(self.domain[1]) - self.domain[0]
        kappa = rest = thin = Interval(0.0)
        for piece in self._iterated(integer_at_least(steps, "steps")):
            open_ends = sum(piece.open)
            if piece.thin:
                # It may not exist and has no length; its values at the ends are at most
                # sup |f|, which is at most Var(f) + |f|_1/width.
                kappa = larger(kappa, Interval(piece.stretch))
                rest = larger(rest, Interval(piece.distortion))
                thin = thin + 2.0 * Interval(piece.stretch)
                continue
            factor = 2.0 if open_ends else 1.0
            kappa = larger(kappa, factor * Interval(piece.stretch))
            loss = factor * Interval(piece.distortion)
            if open_ends:
                loss = loss + open_ends * Interval(piece.stretch) / (
                    piece.right - piece.left
                )
            rest = larger(rest, loss)
        return kappa + thin, rest + thin / width

    @_equation("EQ-OPER-ULAM-001")
    def _iterated(self, steps: int) -> list[Part]:
        """Return the monotone pieces of the iterated map.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        a, b = self.domain
        parts = [Part(Interval(a), Interval(b), 1.0, 0.0, (False, False), False)]
        for _ in range(steps):
            fresh = []
            for branch in self.branches:
                for part in parts:
                    found = self._pulled_back(branch, part)
                    if found is not None:
                        fresh.append(found)
            if len(fresh) > 20_000:
                raise ValueError("the iterated map has too many pieces")
            parts = fresh
        return parts

    @_equation("EQ-OPER-ULAM-001")
    def _pulled_back(self, branch: Branch, part: Part) -> Part | None:
        """Return the points of a branch whose image lies in a piece.

        References:
            [EQ-OPER-ULAM-001]. No other equation is evaluated.

        """
        low, high = part.left, part.right
        open_low, open_high = part.open
        if not branch.low.hi <= low.lo:
            open_low = open_low or not (
                branch.low.lo == branch.low.hi == low.lo == low.hi
            )
            low = branch.low if branch.low.lo > low.hi else low.hull(branch.low)
        if not branch.high.lo >= high.hi:
            open_high = open_high or not (
                branch.high.lo == branch.high.hi == high.lo == high.hi
            )
            high = branch.high if branch.high.hi < high.lo else high.hull(branch.high)
        if low.lo >= high.hi:
            return None
        thin = part.thin or not low.hi < high.lo
        ends = []
        for y in (low, high):
            if branch.low.lo <= y.lo and y.hi <= branch.low.hi:
                ends.append(branch.left if branch.sign > 0.0 else branch.right)
            elif branch.high.lo <= y.lo and y.hi <= branch.high.hi:
                ends.append(branch.right if branch.sign > 0.0 else branch.left)
            else:
                share = (y.midpoint - branch.low.midpoint) / (
                    branch.high - branch.low
                ).midpoint
                share = share if branch.sign > 0.0 else 1.0 - share
                guess = (
                    branch.left.midpoint + share * (branch.right - branch.left).midpoint
                )
                ends.append(branch.preimage(y, guess))
        flags = (open_low, open_high)
        if branch.sign < 0.0:
            ends.reverse()
            flags = (open_high, open_low)
        stretch = (Interval(part.stretch) * branch.stretch).hi
        distortion = (Interval(branch.distortion) * part.stretch + part.distortion).hi
        return Part(ends[0], ends[1], stretch, distortion, flags, thin)


@dataclass(frozen=True, slots=True)
class Part:
    """A monotone piece of an iterated map.

    ``open`` tells for each end whether its image is inside of the interval, ``thin``
    whether the piece may be empty.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """

    left: Interval
    right: Interval
    stretch: float
    distortion: float
    open: tuple[bool, bool]
    thin: bool


@_equation("EQ-OPER-ULAM-001")
def whole_number(value: Interval) -> int | None:
    """Return the whole number in a narrow interval, or nothing.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """
    near = round(value.midpoint)
    return near if value.contains(float(near)) and value.width < 1e-9 else None


@_equation("EQ-OPER-ULAM-001")
def larger(a: Interval, b: Interval) -> Interval:
    """Return an upper bound of two numbers as an interval.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """
    return Interval(max(a.hi, b.hi))


@_equation("EQ-OPER-ULAM-001")
def interval_of(value: Number) -> Interval:
    """Return a number as an interval that contains it.

    References:
        [EQ-OPER-ULAM-001]. No other equation is evaluated.

    """
    return value if isinstance(value, Interval) else Interval(value)
