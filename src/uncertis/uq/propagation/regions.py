"""How many separate regions of the inputs lead to an event, and how probable each is.

A search for a design point, a linearization or a sample around one point sees one
region. If a second one exists, for example a second resonance or the other end of a
tolerance, its probability is missing and nothing says so. Here the space of the inputs
is divided until the number of regions is proved
(:mod:`uncertis.numerics.topology`), and the probability of each lies between two proved
bounds ([EQ-CERT-REGION-001]).

Main entry points:
    ``certify_regions``: the regions with ``g(X) <= t`` and their probabilities.
    ``EventRegions``, ``EventRegion``: the result.

Assumptions:
    Independent inputs with one of the laws normal, lognormal, uniform and exponential.
    Other laws and dependence are written as functions of these. A model of operators
    and :class:`~uncertis.numerics.admath` with continuous first derivatives.

Common pitfalls:
    - Two regions that are separate in the examined box may meet outside of it. The
      probability of the outside is part of the result.
    - A region with a small probability is still found. Decide with the bounds whether
      it matters.
    - The work grows quickly with the number of inputs that matter; about five are
      practical.

References:
    [EQ-CERT-REGION-001], [EQ-TOP-CELL-002], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least, positive_real
from uncertis.numerics.topology import SetPart, set_parts
from uncertis.numerics.verified import Interval
from uncertis.uq.propagation.certified import (
    Model,
    Pair,
    _as_input,
    _Base,
    _StandardExponential,
    _StandardNormal,
)

__all__ = ["EventRegion", "EventRegions", "certify_regions"]


@dataclass(frozen=True)
class EventRegion:
    """One connected region of the inputs that leads to the event.

    Attributes:
        point: Values of the inputs in the region, rounded: the point with the largest
            density in the cells that lie inside. A good start for a search of the
            design point.
        box: The smallest box of cells that contains the region.
        lower: Proved lower bound of its probability.
        upper: Proved upper bound of its probability.
        at_border: Whether the region reaches the border of the examined box, where its
            probability is cut off; ``None`` if this was not decided.
        cells: The cells that meet the region, and whether each lies inside of it.

    References:
        [EQ-CERT-REGION-001].

    """

    point: tuple[float, ...]
    box: tuple[Pair, ...]
    lower: float
    upper: float
    at_border: bool | None
    cells: tuple[tuple[tuple[Pair, ...], bool], ...] = field(repr=False)


@dataclass(frozen=True)
class EventRegions:
    """All regions of the inputs that lead to the event.

    Attributes:
        regions: The regions, the most probable one first.
        complete: Whether their number is proved. Otherwise it is a proved lower bound,
            and regions that may be connected are listed as one.
        outside: Upper bound of the probability of the inputs that were not examined.
        undecided: Upper bound of the probability of cells that could not be assigned.
        cells: Number of cells that were examined.

    References:
        [EQ-CERT-REGION-001].

    """

    regions: tuple[EventRegion, ...]
    complete: bool
    outside: float
    undecided: float
    cells: int

    @_equation("EQ-CERT-REGION-001")
    def __len__(self) -> int:
        """Return the number of regions.

        References:
            [EQ-CERT-REGION-001]. No equation is evaluated.

        """
        return len(self.regions)

    @property
    @_equation("EQ-CERT-REGION-001")
    def probability(self) -> Pair:
        """Return proved bounds of the probability of the event.

        References:
            [EQ-CERT-REGION-001]. Sums over the regions, with everything that was not
            examined in the upper one.

        """
        low = math.fsum(r.lower for r in self.regions)
        high = math.fsum(
            [*(r.upper for r in self.regions), self.outside, self.undecided]
        )
        return (
            max(math.nextafter(low, -math.inf), 0.0),
            min(math.nextafter(high, math.inf), 1.0),
        )


@_equation("EQ-CERT-REGION-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def certify_regions(
    model: Model,
    inputs: Sequence[object],
    threshold: float = 0.0,
    *,
    outside: float = 1e-9,
    gap: float = 0.1,
    max_cells: int = 20_000,
) -> EventRegions:
    """Return the separate regions of the inputs with ``g(x) <= t``.

    Args:
        model: ``g(x)`` for the list ``x`` of all inputs.
        inputs: A law for every input. The laws are independent.
        threshold: ``t``.
        outside: Largest probability of the inputs that are left out.
        gap: Cells at the edge of the regions are divided until their probability is at
            most this part of the probability of the event.
        max_cells: Largest number of cells.

    Returns:
        The regions. Bounds are valid also when ``complete`` is false.

    Raises:
        TypeError: If an input is not one of the supported laws.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CERT-REGION-001].

    References:
        [EQ-CERT-REGION-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    level = positive_real(outside, "outside") / max(len(inputs), 1)
    laws = [_as_input(v, k, min(level, 0.5)) for k, v in enumerate(inputs)]
    bases = [v.base for v in laws]
    limit = finite_real(threshold, "threshold")

    @_equation("EQ-CERT-REGION-001")
    def excess(z: Sequence[Any]) -> Any:
        """Return the distance to the threshold for standard variables.

        References:
            [EQ-CERT-REGION-001]. The model and a difference.

        """
        return model([v.physical(c) for v, c in zip(laws, z, strict=True)]) - limit

    @_equation("EQ-CERT-REGION-001")
    def seen(box: Sequence[Pair]) -> tuple[Pair, ...]:
        """Return a box of standard variables in the units of the inputs.

        References:
            [EQ-CERT-REGION-001]. The maps of the laws, with intervals.

        """
        found = []
        for v, (a, b) in zip(laws, box, strict=True):
            x = Interval(0.0) + v.physical(Interval(a, b))
            found.append((x.lo, x.hi))
        return tuple(found)

    masses = [base.mass for base in bases if base is not None]
    if len(masses) != len(laws) or not laws:
        raise TypeError("every input needs a law; intervals have no probability")
    parts = set_parts(
        excess,
        [v.box for v in laws],
        weights=masses,
        gap=positive_real(gap, "gap"),
        max_cells=integer_at_least(max_cells, "max_cells"),
    )
    left = math.fsum(v.base.outside(*v.box) for v in laws if v.base is not None)
    return EventRegions(
        tuple(
            EventRegion(
                tuple(0.5 * (a + b) for a, b in seen(_densest(part, bases))),
                seen(part.hull),
                part.least,
                min(part.most, 1.0),
                part.at_border,
                tuple((seen(box), inside) for box, inside in part.cells),
            )
            for part in parts.parts
        ),
        parts.complete,
        math.nextafter(left, math.inf) if left else 0.0,
        parts.unassigned,
        parts.evaluated,
    )


@_equation("EQ-CERT-REGION-001")
def _densest(part: SetPart, bases: Sequence[_Base | None]) -> list[Pair]:
    """Return the point with the largest density in the cells inside a part.

    References:
        [EQ-CERT-REGION-001]. In standard variables it is the point nearest to zero.

    """
    best = [(c, c) for c in part.point]
    least = math.inf
    for box, inside in part.cells:
        if not inside:
            continue
        point = [min(max(0.0, a), b) for a, b in box]
        distance = 0.0
        for z, base in zip(point, bases, strict=True):
            if isinstance(base, _StandardNormal):
                distance += 0.5 * z * z
            elif isinstance(base, _StandardExponential):
                distance += z
        if distance < least:
            least, best = distance, [(c, c) for c in point]
    return best
