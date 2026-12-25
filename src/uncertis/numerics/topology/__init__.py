"""Shape of sets: how many parts, loops and cavities, and how sure that is.

Main entry points:
    ``set_parts``: the number of connected parts of ``{f <= 0}`` in a box, proved, with
        bounds of their sizes.
    ``set_shape``: the numbers of parts, tunnels and cavities, proved.
    ``function_persistence``, ``grid_persistence``: features of all level sets of a
        function or of values on a grid.
    ``point_persistence``: parts, loops and cavities of a set of points.
    ``bottleneck_distance``: the distance of two diagrams.

Assumptions:
    Each module states its own.

Common pitfalls:
    - A picture on a grid proves nothing about the set between the points. ``set_parts``
      does.
    - Count long features only. Twice the error is the limit.

Guide: docs/foundations/shape-of-sets.md

References:
    [EQ-TOP-CELL-002], [EQ-TOP-PERS-001], [EQ-TOP-PERS-002],
    [REF-COHEN-STEINER-ETAL-2007].

"""

from uncertis.numerics.topology.parts import (
    SetPart,
    SetParts,
    SetShape,
    set_parts,
    set_shape,
)
from uncertis.numerics.topology.persistence import (
    PersistenceDiagram,
    TopologicalFeature,
    bottleneck_distance,
    function_persistence,
    grid_persistence,
    point_persistence,
)

__all__ = [
    "PersistenceDiagram",
    "SetPart",
    "SetParts",
    "SetShape",
    "TopologicalFeature",
    "bottleneck_distance",
    "function_persistence",
    "grid_persistence",
    "point_persistence",
    "set_parts",
    "set_shape",
]
