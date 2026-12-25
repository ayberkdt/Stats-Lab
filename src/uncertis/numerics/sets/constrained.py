"""Zonotopes with linear conditions: every bounded polyhedron, with cheap operations.

References:
    [REF-SCOTT-ETAL-2016], [REF-GIRARD-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.sets._program import box_program
from uncertis.numerics.sets.convex import ConvexSet, checked
from uncertis.numerics.sets.relations import Relation
from uncertis.numerics.verified import (
    Interval,
    VerificationError,
    Zonotope,
    verified_solve,
)

Vector = tuple[float, ...]
Columns = tuple[Vector, ...]

_UNIT = 2.0**-53 * (1.0 + 1e-9)


@dataclass(frozen=True)
class ConstrainedZonotope(ConvexSet):
    """The set ``c + G e + p`` for ``|e_j| <= 1`` with ``|A e - b| <= s``.

    Without conditions this is a zonotope. With them it can be any bounded polyhedron,
    and linear images, sums and intersections are still made by copying columns. ``p``
    is a box and ``s`` a tolerance of the conditions; both hold rounding errors and what
    a reduction leaves out.

    Args:
        center: The point ``c``.
        generators: The columns of ``G``.
        conditions: The columns of ``A``, one per generator; empty for a zonotope.
        levels: The numbers ``b``.
        padding: The half widths of the box ``p``; zero if they are left out.
        slack: The numbers ``s``; zero if they are left out.
        relation: How the set relates to the result that was asked for.

    Raises:
        ValueError: If the shapes do not fit or a number is out of range.

    References:
        [EQ-SETS-CZ-001], [REF-SCOTT-ETAL-2016]. No other equation is evaluated.

    """

    center: Vector
    generators: Columns = ()
    conditions: Columns = ()
    levels: Vector = ()
    padding: Vector = ()
    slack: Vector = ()
    relation: Relation = Relation.EXACT

    @_equation("EQ-SETS-CZ-001")
    def __post_init__(self) -> None:
        """Check the shapes and fill in zeros.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        n, m, k = len(self.center), len(self.levels), len(self.generators)
        put = object.__setattr__
        put(self, "center", tuple(map(float, self.center)))
        put(self, "generators", tuple(tuple(map(float, g)) for g in self.generators))
        given = self.conditions or ((),) * k if not m else self.conditions
        put(self, "conditions", tuple(tuple(map(float, a)) for a in given))
        put(self, "levels", tuple(map(float, self.levels)))
        put(self, "padding", tuple(map(float, self.padding or (0.0,) * n)))
        put(self, "slack", tuple(map(float, self.slack or (0.0,) * m)))
        if (
            not n
            or any(len(g) != n for g in self.generators)
            or len(self.conditions) != k
            or any(len(a) != m for a in self.conditions)
            or len(self.padding) != n
            or len(self.slack) != m
        ):
            raise ValueError(
                "the shapes of center, generators and conditions do not fit"
            )
        numbers = (
            self.center,
            self.levels,
            self.padding,
            self.slack,
            *self.generators,
            *self.conditions,
        )
        if not all(math.isfinite(v) for row in numbers for v in row):
            raise ValueError("a set needs finite numbers")
        if min((*self.padding, *self.slack), default=0.0) < 0.0:
            raise ValueError("padding and slack must not be negative")

    @classmethod
    @_equation("EQ-SETS-CZ-001")
    def from_box(
        cls, box: Sequence[tuple[float, float] | Interval]
    ) -> ConstrainedZonotope:
        """Return a box, given by pairs of numbers or intervals.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        sides = [s if isinstance(s, Interval) else Interval(*s) for s in box]
        n = len(sides)
        return cls(
            tuple(s.midpoint for s in sides),
            tuple(
                tuple(s.radius if i == j else 0.0 for j in range(n))
                for i, s in enumerate(sides)
                if s.radius > 0.0
            ),
        )

    @classmethod
    @_equation("EQ-SETS-CZ-001")
    def from_zonotope(cls, zonotope: Zonotope) -> ConstrainedZonotope:
        """Return a zonotope of :mod:`uncertis.numerics.verified`.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        return cls(zonotope.centre, zonotope.generators)

    @classmethod
    @_equation("EQ-SETS-CZ-001")
    def from_halfspaces(
        cls,
        normals: Sequence[Sequence[float]],
        levels: Sequence[float],
        box: Sequence[tuple[float, float] | Interval],
    ) -> ConstrainedZonotope:
        """Return the points of a box with ``h_i'x <= k_i``.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        found = cls.from_box(box)
        for normal, level in zip(normals, levels, strict=True):
            found = found.cut(normal, level)
        return found

    @property
    @_equation("EQ-SETS-CZ-001")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        return len(self.center)

    # -- Operations ---------------------------------------------------------------

    @_equation("EQ-SETS-CZ-001")
    def linear_map(
        self, matrix: Sequence[Sequence[float]], shift: Sequence[float] | None = None
    ) -> ConstrainedZonotope:
        """Return the set of ``M x + v`` (exact).

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        size = max(
            math.fsum(abs(g[i]) for g in self.generators) + p
            for i, p in enumerate(self.padding)
        )
        if max(self.padding) > 1e-10 * size:
            # The image of a box is not a box. A box around it, again and again, would
            # grow without limit under turns, so a box of any size becomes generators.
            return self._spelled_out().linear_map(matrix, shift)
        rows = [checked(row, self.dimension) for row in matrix]
        offset = [0.0] * len(rows) if shift is None else checked(shift, len(rows))
        center, error = [], []
        for row, v in zip(rows, offset, strict=True):
            value, miss = _product((*self.center, v), (*row, 1.0))
            center.append(value)
            wide = zip(row, self.padding, strict=True)
            error.append([miss, *(abs(a) * p for a, p in wide)])
        columns = []
        for g in self.generators:
            column = []
            for row, rest in zip(rows, error, strict=True):
                value, miss = _product(g, row)
                column.append(value)
                rest.append(miss)
            columns.append(tuple(column))
        return replace(
            self,
            center=tuple(center),
            generators=tuple(columns),
            padding=tuple(map(_total, error)),
        )

    @_equation("EQ-SETS-CZ-001")
    def plus(self, other: ConstrainedZonotope) -> ConstrainedZonotope:
        """Return the set of ``x + y`` for ``x`` and ``y`` in two sets (exact).

        This is the sum of Minkowski.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        if other.dimension != self.dimension:
            raise ValueError("the sets have different dimensions")
        center, padding = [], []
        for a, b, p, q in zip(
            self.center, other.center, self.padding, other.padding, strict=True
        ):
            center.append(a + b)
            padding.append(_total((p, q, _UNIT * abs(a + b))))
        return ConstrainedZonotope(
            tuple(center),
            self.generators + other.generators,
            _side_by_side(self, other),
            self.levels + other.levels,
            tuple(padding),
            self.slack + other.slack,
            self.relation & other.relation,
        )

    @_equation("EQ-SETS-CZ-001")
    def times(self, other: ConstrainedZonotope) -> ConstrainedZonotope:
        """Return all pairs ``(x, y)`` of points of two sets (exact).

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        first = (0.0,) * other.dimension
        second = (0.0,) * self.dimension
        return ConstrainedZonotope(
            self.center + other.center,
            (
                *((*g, *first) for g in self.generators),
                *((*second, *g) for g in other.generators),
            ),
            _side_by_side(self, other),
            self.levels + other.levels,
            self.padding + other.padding,
            self.slack + other.slack,
            self.relation & other.relation,
        )

    @_equation("EQ-SETS-CZ-001")
    def meet(
        self,
        other: ConstrainedZonotope,
        matrix: Sequence[Sequence[float]] | None = None,
    ) -> ConstrainedZonotope:
        """Return the points ``x`` of this set with ``M x`` in another one (exact).

        Args:
            other: The other set.
            matrix: The matrix ``M``; without it both sets are intersected.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        n = self.dimension
        if matrix is None:
            matrix = [[float(i == j) for j in range(n)] for i in range(n)]
        image = self.linear_map(matrix)
        if image.dimension != other.dimension:
            raise ValueError("the matrix does not lead into the space of the other set")
        # ``image - other = 0``: one condition per dimension of the other set.
        levels, slack = [], []
        for a, b, p, q in zip(
            image.center, other.center, image.padding, other.padding, strict=True
        ):
            levels.append(b - a)
            slack.append(_total((p, q, _UNIT * abs(b - a))))
        zero = (0.0,) * n
        first = [
            (*a, *(0.0,) * len(other.levels), *g)
            for a, g in zip(self.conditions, image.generators, strict=True)
        ]
        second = [
            (*(0.0,) * len(self.levels), *a, *(-v for v in g))
            for a, g in zip(other.conditions, other.generators, strict=True)
        ]
        return ConstrainedZonotope(
            self.center,
            self.generators + (zero,) * len(other.generators),
            (*first, *second),
            (*self.levels, *other.levels, *levels),
            self.padding,
            (*self.slack, *other.slack, *slack),
            self.relation & other.relation,
        )

    @_equation("EQ-SETS-CZ-001")
    def cut(self, normal: Sequence[float], level: float) -> ConstrainedZonotope:
        """Return the points with ``h'x <= k`` (exact).

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        h = checked(normal, self.dimension)
        low, high = -self.support([-v for v in h]), self.support(h)
        if level >= high:
            return self
        middle = 0.5 * (low + level) if level > low else level
        start, miss = _product(self.center, h)
        width = [max(0.5 * (level - low), 0.0), miss, _UNIT * 4.0 * abs(level)]
        width += [_UNIT * 4.0 * abs(low), _UNIT * 4.0 * abs(start)]
        width += [abs(a) * p for a, p in zip(h, self.padding, strict=True)]
        row = []
        for g in self.generators:
            value, error = _product(g, h)
            row.append(value)
            width.append(error)
        return replace(
            self,
            conditions=tuple(
                (*a, v) for a, v in zip(self.conditions, row, strict=True)
            ),
            levels=(*self.levels, middle - start),
            slack=(*self.slack, _total(width)),
        )

    @_equation("EQ-SETS-CZ-002")
    @_source("REF-SCOTT-ETAL-2016", where=None, relation="background")
    @_source("REF-GIRARD-2005", where=None, relation="background")
    def reduced(
        self, generators: int, conditions: int | None = None
    ) -> ConstrainedZonotope:
        """Return a set around this one with fewer columns (outer).

        Args:
            generators: Largest number of generators.
            conditions: Largest number of conditions; none are removed without it.

        References:
            [EQ-SETS-CZ-002], [REF-SCOTT-ETAL-2016], [REF-GIRARD-2005]. No other
            equation is evaluated.

        """
        integer_at_least(generators, "generators", minimum=0)
        found = self
        if conditions is not None:
            integer_at_least(conditions, "conditions", minimum=0)
            while len(found.levels) > conditions:
                found = found._tightened()._without_condition()
        extra = len(found.generators) - generators
        if extra > 0:
            found = found._boxed(extra)
        if found is self:
            return self
        return replace(found, relation=self.relation & Relation.OUTER)

    # -- Questions ----------------------------------------------------------------

    @_equation("EQ-SETS-LP-001")
    def support(self, direction: Sequence[float]) -> float:
        """Return a proved upper bound of ``max d'x``.

        Any multipliers of the conditions give a bound. A linear program finds good
        ones, so the bound is close to the maximum. For an empty set the result is
        ``-inf``, or a number if emptiness is not proved.

        References:
            [EQ-SETS-LP-001]. No other equation is evaluated.

        """
        d = checked(direction, self.dimension)
        gain, always = [], []
        for g in self.generators:
            value, miss = _product(g, d)
            gain.append(value)
            always.append(miss)
        always += _product(self.center, d)
        always += [
            abs(v) * p * (1.0 + 4.0 * _UNIT)
            for v, p in zip(d, self.padding, strict=True)
        ]
        plain = _above([*always, *map(abs, gain)])
        if not self.levels:
            return plain
        columns, widths = self._columns()
        _, y = box_program(
            columns, self.levels, [*gain, *(0.0,) * len(self.slack)], widths
        )
        if _refuted(columns, self.levels, widths, y):
            return -math.inf
        terms = [*always, *_product(self.levels, y)]
        back = [*(-v for v in y), 1.0]
        for a, r in zip(self.conditions, gain, strict=True):
            value, miss = _product((*a, r), back)
            terms += [abs(value), miss]
        terms += [
            s * abs(v) * (1.0 + 4.0 * _UNIT) for s, v in zip(self.slack, y, strict=True)
        ]
        found = _above(terms)
        return min(plain, found) if math.isfinite(found) else plain

    @_equation("EQ-SETS-CZ-001")
    def some_point(self) -> tuple[float, ...] | None:
        """Return a point near the middle of the set, or ``None`` for an empty set.

        The point is computed without a proof; ``contains`` decides whether it is
        inside.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        if not self.levels:
            return self.center
        if self.is_empty():
            return None
        columns, widths = self._columns()
        z, _ = box_program(columns, self.levels, None, widths)
        return tuple(
            c + math.fsum(g[i] * v for g, v in zip(self.generators, z, strict=False))
            for i, c in enumerate(self.center)
        )

    @_equation("EQ-SETS-LP-001")
    @_equation("EQ-SETS-LP-002")
    def is_empty(self) -> bool | None:
        """Return whether the set is empty, or ``None`` if neither can be proved.

        References:
            [EQ-SETS-LP-001], [EQ-SETS-LP-002]. No other equation is evaluated.

        """
        if not self.levels:
            return False
        exists = _solvable(self.conditions, self.levels, self.slack)
        return None if exists is None else not exists

    @_equation("EQ-SETS-LP-002")
    def contains(self, point: Sequence[float]) -> bool | None:
        """Return whether a point lies in the set, or ``None`` if neither can be proved.

        References:
            [EQ-SETS-LP-002]. No other equation is evaluated.

        """
        x = checked(point, self.dimension)
        columns = [
            (*a, *g) for a, g in zip(self.conditions, self.generators, strict=True)
        ]
        levels, slack = list(self.levels), list(self.slack)
        for v, c, p in zip(x, self.center, self.padding, strict=True):
            levels.append(v - c)
            slack.append(_total((p, _UNIT * abs(v - c))))
        return _solvable(columns, levels, slack)

    # -- Parts of a reduction -----------------------------------------------------

    @_equation("EQ-SETS-CZ-001")
    def _spelled_out(self) -> ConstrainedZonotope:
        """Return the same set with generators in place of the padding.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        n = self.dimension
        extra = tuple(
            tuple(p if i == j else 0.0 for j in range(n))
            for i, p in enumerate(self.padding)
            if p > 0.0
        )
        return replace(
            self,
            generators=self.generators + extra,
            conditions=self.conditions + ((0.0,) * len(self.levels),) * len(extra),
            padding=(0.0,) * n,
        )

    @_equation("EQ-SETS-CZ-001")
    def _columns(self) -> tuple[list[Vector], list[float]]:
        """Return the columns of the conditions with those of the slack, and widths.

        References:
            [EQ-SETS-CZ-001]. No other equation is evaluated.

        """
        m = len(self.levels)
        units = [tuple(-float(i == j) for j in range(m)) for i in range(m)]
        return [*self.conditions, *units], [1.0] * len(self.generators) + list(
            self.slack
        )

    @_equation("EQ-SETS-CZ-002")
    def _boxed(self, count: int) -> ConstrainedZonotope:
        """Replace the least important columns by boxes in ``p`` and ``s``.

        A column that is nearly parallel to an axis, or short, costs little.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """
        sizes = [
            max((abs(a[i]) for a in self.conditions), default=0.0) or 1.0
            for i in range(len(self.levels))
        ]
        reach = max((abs(v) for g in self.generators for v in g), default=0.0) or 1.0

        @_equation("EQ-SETS-CZ-002")
        def cost(k: int) -> float:
            """Return the sum of all entries but the largest one, each in its unit.

            References:
                [EQ-SETS-CZ-002]. No other equation is evaluated.

            """
            entries = [abs(v) / reach for v in self.generators[k]]
            entries += [
                abs(v) / s for v, s in zip(self.conditions[k], sizes, strict=True)
            ]
            return math.fsum(entries) - max(entries)

        order = sorted(range(len(self.generators)), key=cost)
        gone, kept = order[:count], sorted(order[count:])
        return replace(
            self,
            generators=tuple(self.generators[k] for k in kept),
            conditions=tuple(self.conditions[k] for k in kept),
            padding=tuple(
                _total((p, *(abs(self.generators[k][i]) for k in gone)))
                for i, p in enumerate(self.padding)
            ),
            slack=tuple(
                _total((s, *(abs(self.conditions[k][i]) for k in gone)))
                for i, s in enumerate(self.slack)
            ),
        )

    @_equation("EQ-SETS-CZ-002")
    def _implied(self, i: int, j: int) -> tuple[float, float]:
        """Return the range of ``e_j`` that condition ``i`` leaves for all other values.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """
        a = self.conditions[j][i]
        rest = (
            math.fsum(abs(c[i]) for k, c in enumerate(self.conditions) if k != j)
            + self.slack[i]
        )
        ends = sorted(((self.levels[i] - rest) / a, (self.levels[i] + rest) / a))
        room = 1e-12 * (abs(ends[0]) + abs(ends[1])) + 1e-15
        return ends[0] - room, ends[1] + room

    @_equation("EQ-SETS-CZ-002")
    def _tightened(self) -> ConstrainedZonotope:
        """Return the same set with ranges of the variables that the conditions imply.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """
        found = self
        for j in range(len(self.generators)):
            low, high = -1.0, 1.0
            for i in range(len(self.levels)):
                if abs(found.conditions[j][i]) > 1e-9 * _largest(found.conditions, i):
                    a, b = found._implied(i, j)
                    low, high = max(low, a), min(high, b)
            if high - low < 1.9 and low <= high:
                found = found._recentred(j, 0.5 * (low + high), 0.5 * (high - low))
        return found

    @_equation("EQ-SETS-CZ-002")
    def _recentred(self, j: int, middle: float, half: float) -> ConstrainedZonotope:
        """Substitute ``e_j = middle + half e``.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """
        g, a = self.generators[j], self.conditions[j]
        half *= 1.0 + 1e-15
        rounding = 8.0 * _UNIT

        @_equation("EQ-SETS-CZ-001")
        def put(columns: Columns, column: Vector) -> Columns:
            """Return the columns with a new one at the place ``j``.

            References:
                [EQ-SETS-CZ-001]. No other equation is evaluated.

            """
            return (*columns[:j], column, *columns[j + 1 :])

        return replace(
            self,
            center=tuple(c + v * middle for c, v in zip(self.center, g, strict=True)),
            generators=put(self.generators, tuple(v * half for v in g)),
            conditions=put(self.conditions, tuple(v * half for v in a)),
            levels=tuple(b - v * middle for b, v in zip(self.levels, a, strict=True)),
            padding=tuple(
                _total((p, rounding * abs(c), rounding * abs(v)))
                for p, c, v in zip(self.padding, self.center, g, strict=True)
            ),
            slack=tuple(
                _total((s, rounding * abs(b), rounding * abs(v)))
                for s, b, v in zip(self.slack, self.levels, a, strict=True)
            ),
        )

    @_equation("EQ-SETS-CZ-002")
    def _without_condition(self) -> ConstrainedZonotope:
        """Solve one condition for one variable and forget the bound of the variable.

        The variable is the one whose bound matters least: its values that the condition
        allows leave the interval from -1 to 1 the least, compared with its column.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """
        best: tuple[float, int, int] | None = None
        for i in range(len(self.levels)):
            size = _largest(self.conditions, i)
            if size == 0.0:
                # A condition without variables says nothing about the points.
                return self._dropped(i)
            for j, a in enumerate(self.conditions):
                if abs(a[i]) < 1e-3 * size:
                    continue
                low, high = self._implied(i, j)
                excess = max(high - 1.0, -1.0 - low, 0.0)
                cost = excess * math.hypot(*self.generators[j], *(1e-6 * v for v in a))
                if best is None or cost < best[0]:
                    best = cost, i, j
        assert best is not None
        _, i, j = best
        pivot = self.conditions[j][i]
        lifted = [
            (*u, *v) for u, v in zip(self.generators, self.conditions, strict=True)
        ]
        head = lifted[j]
        start = (*self.center, *self.levels)
        # ``e_j = (b_i + s_i t - sum_l a_il e_l)/a_ij`` with ``|t| <= 1``.
        signs = [1.0] * self.dimension + [-1.0] * len(self.levels)
        ratio = [v / pivot for v in head]
        center = [
            c + s * r * self.levels[i]
            for c, s, r in zip(start, signs, ratio, strict=True)
        ]
        spread = [
            [8.0 * _UNIT * (abs(c) + abs(r * self.levels[i]))]
            for c, r in zip(start, ratio, strict=True)
        ]
        columns = []
        for k, column in enumerate(lifted):
            if k == j:
                fresh = [r * self.slack[i] for r in ratio]
            else:
                share = column[self.dimension + i]
                fresh = [v - r * share for v, r in zip(column, ratio, strict=True)]
                for rest, v, r in zip(spread, column, ratio, strict=True):
                    rest.append(8.0 * _UNIT * (abs(v) + abs(r * share)))
            columns.append(fresh)
        for rest, v in zip(spread, columns[j], strict=True):
            rest.append(8.0 * _UNIT * abs(v))
        n, place = self.dimension, self.dimension + i
        keep = [q for q in range(n, len(start)) if q != place]
        wide = [*self.padding, *self.slack]
        return ConstrainedZonotope(
            tuple(center[:n]),
            tuple(tuple(c[:n]) for c in columns),
            tuple(tuple(c[q] for q in keep) for c in columns),
            tuple(center[q] for q in keep),
            tuple(_total((wide[q], *spread[q])) for q in range(n)),
            tuple(_total((wide[q], *spread[q])) for q in keep),
            self.relation,
        )

    @_equation("EQ-SETS-CZ-002")
    def _dropped(self, i: int) -> ConstrainedZonotope:
        """Return the set without a condition.

        References:
            [EQ-SETS-CZ-002]. No other equation is evaluated.

        """

        @_equation("EQ-SETS-CZ-001")
        def without(row: Vector) -> Vector:
            """Return a row without the entry ``i``.

            References:
                [EQ-SETS-CZ-001]. No other equation is evaluated.

            """
            return (*row[:i], *row[i + 1 :])

        return replace(
            self,
            conditions=tuple(map(without, self.conditions)),
            levels=without(self.levels),
            slack=without(self.slack) or (),
        )


@_equation("EQ-SETS-CZ-001")
def _side_by_side(first: ConstrainedZonotope, second: ConstrainedZonotope) -> Columns:
    """Return the columns of the conditions of two sets with separate variables.

    References:
        [EQ-SETS-CZ-001]. No other equation is evaluated.

    """
    m, k = len(first.levels), len(second.levels)
    return (
        *((*a, *(0.0,) * k) for a in first.conditions),
        *((*(0.0,) * m, *a) for a in second.conditions),
    )


@_equation("EQ-SETS-CZ-001")
def _largest(columns: Columns, i: int) -> float:
    """Return the largest entry of a row.

    References:
        [EQ-SETS-CZ-001]. No other equation is evaluated.

    """
    return max((abs(c[i]) for c in columns), default=0.0)


@_equation("EQ-SETS-CZ-001")
def _product(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    """Return a scalar product and a bound of its rounding error.

    References:
        [EQ-SETS-CZ-001]. No other equation is evaluated.

    """
    terms = [a * b for a, b in zip(first, second, strict=True)]
    value = math.fsum(terms)
    size = math.fsum(map(abs, terms))
    return value, 2.0 * _UNIT * size + 1e-320 * len(terms)


@_equation("EQ-SETS-CZ-001")
def _above(terms: Sequence[float]) -> float:
    """Return an upper bound of a sum.

    References:
        [EQ-SETS-CZ-001]. No other equation is evaluated.

    """
    total = math.fsum(terms)
    return math.nextafter(total, math.inf) if math.isfinite(total) else total


@_equation("EQ-SETS-CZ-001")
def _total(terms: Sequence[float]) -> float:
    """Return an upper bound of a sum of numbers that are not negative.

    Each term may itself be a product that was rounded once or twice.

    References:
        [EQ-SETS-CZ-001]. No other equation is evaluated.

    """
    total = math.fsum(terms)
    return total * (1.0 + 8.0 * _UNIT) + 1e-320 if total else 0.0


@_equation("EQ-SETS-LP-001")
def _refuted(
    columns: Sequence[Vector],
    levels: Sequence[float],
    widths: Sequence[float],
    y: Sequence[float],
) -> bool:
    """Return whether multipliers prove that ``A z = b`` has no solution in the box.

    ``b'y`` would have to be ``sum_j z_j (A'y)_j``, which is at most
    ``sum_j w_j |(A'y)_j|``.

    References:
        [EQ-SETS-LP-001]. No other equation is evaluated.

    """
    size = max(map(abs, y), default=0.0)
    if size == 0.0 or not math.isfinite(size):
        return False
    far = [-v / size for v in y]
    value, miss = _product(levels, far)
    terms = [-value, miss]
    for a, w in zip(columns, widths, strict=True):
        part, error = _product(a, far)
        terms.append(w * (abs(part) + error) * (1.0 + 4.0 * _UNIT))
    return _above(terms) < 0.0


@_equation("EQ-SETS-LP-001")
@_equation("EQ-SETS-LP-002")
def _solvable(
    conditions: Sequence[Vector], levels: Sequence[float], slack: Sequence[float]
) -> bool | None:
    """Return whether ``|A e - b| <= s`` has a solution with ``|e_j| <= 1``.

    A solution is proved by changing a few variables of an approximate one, so that the
    equations hold exactly. That there is none is proved by multipliers.

    References:
        [EQ-SETS-LP-001], [EQ-SETS-LP-002]. No other equation is evaluated.

    """
    m, k = len(levels), len(conditions)
    units = [tuple(-float(i == j) for j in range(m)) for i in range(m)]
    columns = [*conditions, *units]
    widths = [1.0] * k + list(slack)
    z, y = box_program(columns, levels, None, widths)
    if _refuted(columns, levels, widths, y):
        return False
    if _repaired(conditions, levels, slack, [min(max(v, -1.0), 1.0) for v in z[:k]]):
        return True
    # The method for a point in the middle is slow if there is hardly one.
    _, y = box_program(columns, levels, [0.0] * len(columns), widths)
    return False if _refuted(columns, levels, widths, y) else None


@_equation("EQ-SETS-LP-002")
def _repaired(
    conditions: Sequence[Vector],
    levels: Sequence[float],
    slack: Sequence[float],
    e: Sequence[float],
) -> bool:
    """Return whether an exact solution near an approximate one is proved.

    References:
        [EQ-SETS-LP-002]. No other equation is evaluated.

    """
    m = len(levels)
    left = []
    for i in range(m):
        value, miss = _product((*(a[i] for a in conditions), levels[i]), (*e, -1.0))
        left.append(Interval(value) + Interval(-miss, miss))
    open_rows: list[int] = []
    moved = left
    while True:
        # A change that repairs some rows can break others; these are repaired as well.
        broken = [
            i
            for i, v in enumerate(moved)
            if i not in open_rows and not v.magnitude <= slack[i]
        ]
        if not broken:
            return True
        open_rows = sorted(open_rows + broken)
        chosen = _basis(conditions, open_rows, [1.0 - abs(v) for v in e])
        if chosen is None:
            return False
        try:
            change = verified_solve(
                [[conditions[j][i] for j in chosen] for i in open_rows],
                [-left[i] for i in open_rows],
            )
        except (VerificationError, ValueError):
            return False
        pairs = list(zip(chosen, change, strict=True))
        if any(not (Interval(e[j]) + d).magnitude <= 1.0 for j, d in pairs):
            return False
        moved = [
            sum((conditions[j][i] * d for j, d in pairs), v) for i, v in enumerate(left)
        ]


@_equation("EQ-SETS-LP-002")
def _basis(
    columns: Sequence[Vector], rows: Sequence[int], room: Sequence[float]
) -> list[int] | None:
    """Return columns that are independent in the given rows and have room to move.

    References:
        [EQ-SETS-LP-002]. No other equation is evaluated.

    """
    work = {
        j: [a[i] * r for i in rows]
        for j, (a, r) in enumerate(zip(columns, room, strict=True))
        if r > 1e-9
    }
    chosen: list[int] = []
    first = max((math.hypot(*v) for v in work.values()), default=0.0)
    for _ in rows:
        if not work:
            return None
        j = max(work, key=lambda key: math.hypot(*work[key]))
        head = work.pop(j)
        size = math.hypot(*head)
        if size <= 1e-11 * first:
            return None
        head = [v / size for v in head]
        chosen.append(j)
        for v in work.values():
            share = math.fsum(p * q for p, q in zip(v, head, strict=True))
            for i, q in enumerate(head):
                v[i] -= share * q
    return chosen
