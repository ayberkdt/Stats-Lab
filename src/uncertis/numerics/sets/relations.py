"""How a computed set relates to the set that was asked for.

References:
    [REF-KURZHANSKIY-VARAIYA-2007].

"""

from __future__ import annotations

from enum import Enum

from uncertis._scimeta import equation as _equation


class Relation(Enum):
    """The relation of a set to the exact result of the operations that made it.

    ``EXACT``: the set is the result; rounding errors only make it larger.
    ``OUTER``: the set contains the result.
    ``INNER``: the set lies inside of the result.
    ``HEURISTIC``: nothing is proved.

    References:
        [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

    """

    EXACT = "exact"
    OUTER = "outer"
    INNER = "inner"
    HEURISTIC = "heuristic"

    @_equation("EQ-SETS-SUPPORT-001")
    def __and__(self, other: Relation) -> Relation:
        """Return the relation after two operations that keep inclusions.

        Sums, linear images, intersections and hulls of larger sets are larger. So an
        outer set stays outer, and an outer and an inner step together prove nothing.

        References:
            [EQ-SETS-SUPPORT-001]. No other equation is evaluated.

        """
        if self is other or other is Relation.EXACT:
            return self
        return other if self is Relation.EXACT else Relation.HEURISTIC
