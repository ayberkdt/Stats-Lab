"""Sums and images of sets that are only evaluated in the directions of interest.

References:
    [REF-LE-GUERNIC-GIRARD-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

from uncertis._scimeta import equation as _equation
from uncertis.numerics.sets.constrained import ConstrainedZonotope
from uncertis.numerics.sets.convex import ConvexSet, checked
from uncertis.numerics.sets.relations import Relation

Matrix = tuple[tuple[float, ...], ...]

_UNIT = 2.0**-53 * (1.0 + 1e-9)


@dataclass(frozen=True)
class SumOfImages(ConvexSet):
    """The set of ``v + sum_i M_i x_i`` with every ``x_i`` in a set of its own.

    The support function of the sum is ``d'v + sum_i h_i(M_i'd)``, so sets of different
    kinds can be added without an approximation: a box of disturbances, an ellipsoid of
    a normal law, a polyhedron of allowed states. No point or corner is ever computed.

    Args:
        parts: Pairs of a matrix and a set. ``None`` stands for the unit matrix.
        shift: The vector ``v``; zero if it is left out.

    Raises:
        ValueError: If the shapes do not fit.

    References:
        [EQ-SETS-SUPPORT-001], [REF-LE-GUERNIC-GIRARD-2010]. No other equation is
        evaluated.

    """

    parts: tuple[tuple[Matrix | None, ConvexSet], ...]
    shift: tuple[float, ...] = ()
    relation: Relation = field(init=False, default=Relation.EXACT)

    @_equation("EQ-SETS-SUPPORT-001")
    def __post_init__(self) -> None:
        """Check the shapes.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        if not self.parts:
            raise ValueError("a sum needs at least one part")
        sizes = {s.dimension if m is None else len(m) for m, s in self.parts}
        fits = all(
            m is None or all(len(row) == s.dimension for row in m)
            for m, s in self.parts
        )
        if len(sizes) != 1 or not fits:
            raise ValueError("the matrices do not fit the sets")
        n = sizes.pop()
        shift = tuple(map(float, self.shift or (0.0,) * n))
        if len(shift) != n:
            raise ValueError("the shift does not fit the sets")
        relation = Relation.EXACT
        for _, s in self.parts:
            relation = relation & s.relation
        object.__setattr__(self, "shift", shift)
        object.__setattr__(self, "relation", relation)

    @property
    @_equation("EQ-SETS-SUPPORT-001")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return len(self.shift)

    @cached_property
    @_equation("EQ-SETS-SUPPORT-001")
    def _sizes(self) -> tuple[tuple[float, ...], ...]:
        """Return the largest absolute coordinates of every part.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        return tuple(
            tuple(v.magnitude for v in s.interval_hull()) for _, s in self.parts
        )

    @_equation("EQ-SETS-SUPPORT-001")
    def support(self, direction: Sequence[float]) -> float:
        """Return a proved upper bound of ``max d'x``.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        d = checked(direction, self.dimension)
        terms = [a * b for a, b in zip(d, self.shift, strict=True)]
        total = [*terms, 4.0 * _UNIT * math.fsum(map(abs, terms))]
        for (matrix, part), sizes in zip(self.parts, self._sizes, strict=True):
            if matrix is None:
                total.append(part.support(d))
                continue
            turned = []
            for j, size in enumerate(sizes):
                products = [v * row[j] for v, row in zip(d, matrix, strict=True)]
                turned.append(math.fsum(products))
                # The direction is known up to rounding, which moves the bound a little.
                miss = 4.0 * _UNIT * math.fsum(map(abs, products))
                total.append(miss * size * (1.0 + 4.0 * _UNIT) + 1e-300)
            total.append(part.support(turned))
        found = math.fsum(total)
        return found + 4.0 * _UNIT * math.fsum(map(abs, total))

    @_equation("EQ-SETS-SUPPORT-001")
    def enclosed_by(self, normals: Sequence[Sequence[float]]) -> ConstrainedZonotope:
        """Return a polyhedron around the sum with faces in given directions (outer).

        Args:
            normals: Directions; those along the axes are always used too.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        found = ConstrainedZonotope.from_halfspaces(
            normals, [self.support(d) for d in normals], self.interval_hull()
        )
        return ConstrainedZonotope(
            found.center,
            found.generators,
            found.conditions,
            found.levels,
            found.padding,
            found.slack,
            self.relation & Relation.OUTER,
        )
