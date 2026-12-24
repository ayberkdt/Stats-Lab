"""Regions that are given by linear inequalities, such as limits of a system.

References:
    [REF-BLANCHINI-1999].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis.numerics.sets.constrained import ConstrainedZonotope
from uncertis.numerics.sets.convex import ConvexSet
from uncertis.numerics.verified import Interval


@dataclass(frozen=True)
class HalfSpaces:
    """The points with ``h_i'x <= k_i`` for all ``i``; the region may be unbounded.

    Args:
        normals: The rows ``h_i``.
        levels: The numbers ``k_i``.

    References:
        [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

    """

    normals: tuple[tuple[float, ...], ...]
    levels: tuple[float, ...]

    @_equation("EQ-SETS-SUPPORT-001")
    def __post_init__(self) -> None:
        """Check the shapes.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        rows = tuple(tuple(map(float, row)) for row in self.normals)
        levels = tuple(map(float, self.levels))
        if not rows or len(rows) != len(levels) or len({len(r) for r in rows}) != 1:
            raise ValueError("every row needs one level and all rows the same length")
        if not all(math.isfinite(v) for v in (*levels, *(v for r in rows for v in r))):
            raise ValueError("the inequalities need finite numbers")
        object.__setattr__(self, "normals", rows)
        object.__setattr__(self, "levels", levels)

    @classmethod
    @_equation("EQ-SETS-SUPPORT-001")
    def from_box(cls, box: Sequence[tuple[float, float]]) -> HalfSpaces:
        """Return the inequalities of a box.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        n = len(box)
        rows = []
        for sign in (1.0, -1.0):
            rows += [tuple(sign * (i == j) for j in range(n)) for i in range(n)]
        return cls(tuple(rows), (*(b for _, b in box), *(-a for a, _ in box)))

    @property
    @_equation("EQ-SETS-SUPPORT-001")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return len(self.normals[0])

    @_equation("EQ-SETS-SUPPORT-001")
    def margins(self, inside: ConvexSet) -> tuple[float, ...]:
        """Return ``k_i - max h_i'x`` over a set, each at least this large.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return tuple(
            math.nextafter(k - inside.support(h), -math.inf)
            for h, k in zip(self.normals, self.levels, strict=True)
        )

    @_equation("EQ-SETS-SUPPORT-001")
    def encloses(self, inside: ConvexSet) -> bool:
        """Return whether it is proved that a set lies in the region.

        ``False`` means that there is no proof. For an outer set this can be the fault
        of the approximation.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return min(self.margins(inside)) >= 0.0

    @_equation("EQ-SETS-SUPPORT-001")
    def within(
        self, box: Sequence[tuple[float, float] | Interval]
    ) -> ConstrainedZonotope:
        """Return the part of the region in a box as a set for computations.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return ConstrainedZonotope.from_halfspaces(self.normals, self.levels, box)
