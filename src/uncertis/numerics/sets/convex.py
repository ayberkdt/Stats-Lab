"""What all convex sets of this package can do.

References:
    [REF-LE-GUERNIC-GIRARD-2010], [REF-KURZHANSKIY-VARAIYA-2007].

"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis.numerics.sets.relations import Relation
from uncertis.numerics.verified import Interval

Vector = Sequence[float]


class ConvexSet(ABC):
    """A bounded convex set, known through its support function.

    ``h(d) = max d'x`` over the set tells how far the set reaches in a direction. Two
    sets are nested exactly if their support functions are.

    References:
        [EQ-SETS-SUPPORT-001], [REF-LE-GUERNIC-GIRARD-2010]. No other equation is
        evaluated.

    """

    relation: Relation

    @property
    @abstractmethod
    @_equation("EQ-SETS-SUPPORT-001")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """

    @abstractmethod
    @_equation("EQ-SETS-SUPPORT-001")
    def support(self, direction: Vector) -> float:
        """Return a proved upper bound of ``max d'x`` over the set.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """

    @_equation("EQ-SETS-SUPPORT-001")
    def reach(self, direction: Vector) -> Interval:
        """Return an enclosure of all values of ``d'x`` over the set.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return Interval(-self.support([-v for v in direction]), self.support(direction))

    @_equation("EQ-SETS-SUPPORT-001")
    def interval_hull(self) -> tuple[Interval, ...]:
        """Return a box around the set.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        n = self.dimension
        return tuple(
            self.reach([1.0 if i == j else 0.0 for j in range(n)]) for i in range(n)
        )

    @_equation("EQ-SETS-SUPPORT-001")
    def outline(
        self, count: int = 64, *, axes: tuple[int, int] = (0, 1)
    ) -> tuple[tuple[float, float], ...]:
        """Return the corners of a polygon around the shadow of the set on two axes.

        The polygon has edges in ``count`` directions. It contains the shadow, up to the
        rounding of its corners, and touches it at every edge.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        if count < 3:
            raise ValueError("count must be at least three")
        first, second = axes
        lines = []
        for k in range(count):
            angle = 2.0 * math.pi * k / count
            c, s = math.cos(angle), math.sin(angle)
            d = [0.0] * self.dimension
            d[first], d[second] = c, s
            lines.append((c, s, self.support(d)))
        turn = math.sin(2.0 * math.pi / count)
        corners = []
        for (a, b, h), (c, d_, g) in zip(lines, lines[1:] + lines[:1], strict=True):
            corners.append(((h * d_ - g * b) / turn, (a * g - c * h) / turn))
        return tuple(corners)


@_equation("EQ-SETS-SUPPORT-001")
def checked(direction: Vector, dimension: int) -> list[float]:
    """Return a direction as a list of finite numbers.

    Raises:
        ValueError: If the length does not fit or a number is not finite.

    References:
        [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

    """
    found = [float(v) for v in direction]
    if len(found) != dimension or not all(map(math.isfinite, found)):
        raise ValueError("a direction needs one finite number per dimension")
    return found
