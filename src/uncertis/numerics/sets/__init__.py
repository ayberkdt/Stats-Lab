"""Convex sets whose operations say what they prove.

Guide: docs/foundations/safe-sets.md. The decisions are recorded in ADR-0656.

Main entry points:
    ``ConstrainedZonotope``: any bounded polyhedron; linear images, sums and
    intersections
        are exact and cheap, and a reduction makes a simpler set around it.
    ``Ellipsoid``: sets from quadratic forms, with ellipsoids around sums and
        intersections.
    ``SumOfImages``: sums of images of different sets, evaluated only in the directions
    of
        interest.
    ``HalfSpaces``: limits of a system; ``encloses`` proves that a set keeps them.
    ``Relation``: whether a set is exact, outer, inner or heuristic.

Assumptions:
    All sets are bounded, except ``HalfSpaces``. Rounding errors only make an exact or
    outer set larger.

Common pitfalls:
    - An outer set can prove that something is not reached. It cannot prove that
      something is reached.
    - A set that touches a limit is not proved to keep it, because of rounding.
    - Sets with interactions of higher order are Taylor models in
      :mod:`uncertis.numerics.verified`.

References:
    [EQ-SETS-SUPPORT-001], [EQ-SETS-CZ-001], [EQ-SETS-ELL-001], [REF-SCOTT-ETAL-2016],
    [REF-KURZHANSKIY-VARAIYA-2007].

"""

from uncertis.numerics.sets.combination import SumOfImages
from uncertis.numerics.sets.constrained import ConstrainedZonotope
from uncertis.numerics.sets.convex import ConvexSet
from uncertis.numerics.sets.ellipsoid import Ellipsoid
from uncertis.numerics.sets.halfspaces import HalfSpaces
from uncertis.numerics.sets.relations import Relation

__all__ = [
    "ConstrainedZonotope",
    "ConvexSet",
    "Ellipsoid",
    "HalfSpaces",
    "Relation",
    "SumOfImages",
]
