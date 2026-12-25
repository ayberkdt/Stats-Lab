"""Ellipsoids, also flat ones, and what sums and intersections of them fit into.

References:
    [REF-KURZHANSKIY-VARAIYA-2007].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.sets.convex import ConvexSet, checked
from uncertis.numerics.sets.relations import Relation
from uncertis.numerics.verified import Interval, VerificationError, verified_inverse

Matrix = tuple[tuple[float, ...], ...]

_UNIT = 2.0**-53 * (1.0 + 1e-9)


@dataclass(frozen=True)
class Ellipsoid(ConvexSet):
    """The set ``c + Q^(1/2) z`` for ``|z| <= 1``.

    Args:
        center: The point ``c``.
        shape: The symmetric matrix ``Q``. Its eigenvalues must not be negative; if some
            are zero, the set is flat.
        relation: How the set relates to the result that was asked for.

    Raises:
        ValueError: If the matrix is not symmetric or has a negative eigenvalue.

    References:
        [EQ-SETS-ELL-001], [REF-KURZHANSKIY-VARAIYA-2007]. No other equation is
        evaluated.

    """

    center: tuple[float, ...]
    shape: Matrix
    relation: Relation = Relation.EXACT

    @_equation("EQ-SETS-ELL-001")
    def __post_init__(self) -> None:
        """Check the matrix.

        References:
            [EQ-SETS-ELL-001]. No other equation is evaluated.

        """
        n = len(self.center)
        q = tuple(tuple(map(float, row)) for row in self.shape)
        if not n or len(q) != n or any(len(row) != n for row in q):
            raise ValueError("the matrix must fit the center")
        numbers = [*map(float, self.center), *(v for row in q for v in row)]
        if not all(map(math.isfinite, numbers)):
            raise ValueError("an ellipsoid needs finite numbers")
        size = max(abs(v) for row in q for v in row)
        if any(
            abs(q[i][j] - q[j][i]) > 1e-12 * size for i in range(n) for j in range(i)
        ):
            raise ValueError("the matrix must be symmetric")
        even = tuple(
            tuple(0.5 * (q[i][j] + q[j][i]) for j in range(n)) for i in range(n)
        )
        if min(symmetric_eigen(even)[0]) < -1e-12 * size * n:
            raise ValueError("the matrix must not have negative eigenvalues")
        object.__setattr__(self, "center", tuple(map(float, self.center)))
        object.__setattr__(self, "shape", even)

    @property
    @_equation("EQ-SETS-ELL-001")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-SETS-ELL-001]. No other equation is evaluated.

        """
        return len(self.center)

    @_equation("EQ-SETS-ELL-001")
    def support(self, direction: Sequence[float]) -> float:
        """Return a proved upper bound of ``max d'x = d'c + (d'Q d)^(1/2)``.

        References:
            [EQ-SETS-ELL-001]. No other equation is evaluated.

        """
        d = checked(direction, self.dimension)
        terms = [
            v * q * w
            for v, row in zip(d, self.shape, strict=True)
            for q, w in zip(row, d, strict=True)
        ]
        square = max(math.fsum(terms), 0.0)
        square += 4.0 * _UNIT * math.fsum(map(abs, terms))
        parts = [v * c for v, c in zip(d, self.center, strict=True)]
        size = math.fsum(map(abs, parts)) + math.sqrt(square)
        return math.fsum((*parts, math.sqrt(square), 8.0 * _UNIT * size, 1e-320))

    @_equation("EQ-SETS-ELL-001")
    def linear_map(
        self, matrix: Sequence[Sequence[float]], shift: Sequence[float] | None = None
    ) -> Ellipsoid:
        """Return the set of ``M x + v`` (exact).

        References:
            [EQ-SETS-ELL-001]. No other equation is evaluated.

        """
        rows = [[Interval(v) for v in checked(row, self.dimension)] for row in matrix]
        offset = [0.0] * len(rows) if shift is None else checked(shift, len(rows))
        half = [
            [_dot(row, [q[k] for q in self.shape]) for k in range(self.dimension)]
            for row in rows
        ]
        q = [[_dot_intervals(a, b) for b in rows] for a in half]
        c = [_dot(row, self.center) + v for row, v in zip(rows, offset, strict=True)]
        return _padded(c, q, self.relation)

    @_equation("EQ-SETS-ELL-002")
    @_source("REF-KURZHANSKIY-VARAIYA-2007", where=None, relation="background")
    def plus(
        self, *others: Ellipsoid, direction: Sequence[float] | None = None
    ) -> Ellipsoid:
        """Return an ellipsoid around the sum of Minkowski (outer).

        Args:
            others: The other sets.
            direction: A direction in which the result touches the sum. Without it the
                sum of the squares of the axes is as small as possible.

        References:
            [EQ-SETS-ELL-002], [REF-KURZHANSKIY-VARAIYA-2007]. No other equation is
            evaluated.

        """
        sets = (self, *others)
        n = self.dimension
        if any(e.dimension != n for e in sets):
            raise ValueError("the sets have different dimensions")
        if direction is None:
            weights = [
                math.sqrt(math.fsum(e.shape[i][i] for i in range(n))) for e in sets
            ]
        else:
            d = checked(direction, n)
            weights = [
                math.sqrt(
                    max(
                        math.fsum(
                            d[i] * e.shape[i][j] * d[j]
                            for i in range(n)
                            for j in range(n)
                        ),
                        0.0,
                    )
                )
                for e in sets
            ]
        # A set without extent in the direction needs a small weight, not none.
        floor = 1e-8 * max(weights)
        weights = [
            max(w, floor) if any(map(any, e.shape)) else 0.0
            for w, e in zip(weights, sets, strict=True)
        ]
        used = [(Interval(w), e) for w, e in zip(weights, sets, strict=True) if w > 0.0]
        total = Interval(0.0)
        for w, _ in used:
            total = total + w
        q = [
            [_sum(total / w * e.shape[i][j] for w, e in used) for j in range(n)]
            for i in range(n)
        ]
        c = [_sum(Interval(e.center[i]) for e in sets) for i in range(n)]
        relation = Relation.OUTER if len(used) > 1 else Relation.EXACT
        for e in sets:
            relation = relation & e.relation
        return _padded(c, q, relation)

    @_equation("EQ-SETS-ELL-003")
    @_source("REF-KURZHANSKIY-VARAIYA-2007", where=None, relation="background")
    def meet(self, other: Ellipsoid, share: float = 0.5) -> Ellipsoid | None:
        """Return an ellipsoid around the points that lie in both sets (outer).

        It holds all points with ``s q_1(x) + (1 - s) q_2(x) <= 1`` for the quadratic
        forms of both sets. Any share ``s`` between zero and one is right; the result is
        smaller for a good one.

        Returns:
            The ellipsoid, or ``None`` if the sets have no common point.

        Raises:
            ValueError: If a set is flat or the share is out of range.

        References:
            [EQ-SETS-ELL-003], [REF-KURZHANSKIY-VARAIYA-2007]. No other equation is
            evaluated.

        """
        s = finite_real(share, "share")
        if not 0.0 < s < 1.0 or other.dimension != self.dimension:
            raise ValueError(
                "share must be between zero and one, with equal dimensions"
            )
        n = self.dimension
        try:
            first = verified_inverse(self.shape)
            second = verified_inverse(other.shape)
            joined = [
                [s * a + (1.0 - s) * b for a, b in zip(p, q, strict=True)]
                for p, q in zip(first, second, strict=True)
            ]
            shape = verified_inverse(joined)
        except VerificationError:
            raise ValueError("the sets must not be flat") from None
        head = [
            _sum(
                s * first[i][j] * self.center[j]
                + (1.0 - s) * second[i][j] * other.center[j]
                for j in range(n)
            )
            for i in range(n)
        ]
        center = [_dot_intervals(row, head) for row in shape]
        # ``1 - s q_1(m) - (1 - s) q_2(m)`` for the new center scales the new matrix.
        gap = [Interval(a) - b for a, b in zip(self.center, other.center, strict=True)]
        inner = _dot_intervals(
            [_dot_intervals(row, gap) for row in second],
            [
                _dot_intervals(row, [_dot_intervals(r, gap) for r in first])
                for row in shape
            ],
        )
        rest = 1.0 - s * (1.0 - s) * inner
        if rest.hi < 0.0:
            return None
        scale = max(rest.hi, 0.0)
        return _padded(
            center,
            [[scale * v for v in row] for row in shape],
            Relation.OUTER & self.relation & other.relation,
        )


@_equation("EQ-SETS-ELL-001")
def _dot(row: Sequence[Interval], values: Sequence[float]) -> Interval:
    """Return a scalar product as an interval.

    References:
        [EQ-SETS-ELL-001]. No other equation is evaluated.

    """
    return _sum(a * b for a, b in zip(row, values, strict=True))


@_equation("EQ-SETS-ELL-001")
def _dot_intervals(first: Sequence[Interval], second: Sequence[Interval]) -> Interval:
    """Return a scalar product of intervals.

    References:
        [EQ-SETS-ELL-001]. No other equation is evaluated.

    """
    return _sum(a * b for a, b in zip(first, second, strict=True))


@_equation("EQ-SETS-ELL-001")
def _sum(terms: Iterable[Interval]) -> Interval:
    """Return the sum of intervals.

    References:
        [EQ-SETS-ELL-001]. No other equation is evaluated.

    """
    total = Interval(0.0)
    for v in terms:
        total = total + v
    return total


@_equation("EQ-SETS-ELL-002")
def _padded(
    center: Sequence[Interval], shape: Sequence[Sequence[Interval]], relation: Relation
) -> Ellipsoid:
    """Return an ellipsoid around all that intervals for center and matrix allow.

    ``Q + e 1`` is larger than every matrix that differs from ``Q`` by less than ``e``
    in the norm. A shift of the center by at most ``r`` fits into an ellipsoid with the
    matrix ``(1 + t) Q + (1 + 1/t) r^2 1`` for any ``t > 0``.

    References:
        [EQ-SETS-ELL-002]. No other equation is evaluated.

    """
    n = len(center)
    middle = [
        [0.5 * (shape[i][j].midpoint + shape[j][i].midpoint) for j in range(n)]
        for i in range(n)
    ]
    slack = math.fsum(
        max(
            (shape[i][j] - middle[i][j]).magnitude,
            (shape[j][i] - middle[i][j]).magnitude,
        )
        for i in range(n)
        for j in range(n)
    )
    points = tuple(c.midpoint for c in center)
    move = math.fsum((c - p).magnitude for c, p in zip(center, points, strict=True))
    if slack == 0.0 == move:
        return Ellipsoid(points, tuple(map(tuple, middle)), relation)
    share = 0.0
    if move > 0.0:
        size = math.sqrt(max(middle[i][i] for i in range(n)))
        share = min(1.0, move / size) if size > 0.0 else 1.0
        slack += (1.0 + 1.0 / share) * move * move
    grow = 1.0 + share
    top = max(abs(v) for row in middle for v in row)
    slack = (slack * grow + 8.0 * n * _UNIT * grow * top) * (1.0 + 1e-9)
    return Ellipsoid(
        points,
        tuple(
            tuple(grow * v + (slack if i == j else 0.0) for j, v in enumerate(row))
            for i, row in enumerate(middle)
        ),
        relation,
    )
