"""How many modes the law behind a sample has at least.

A histogram shows as many peaks as its bins allow, and a kernel estimate as many as its
bandwidth allows. Here nothing is smoothed. With a given confidence the unknown
distribution function lies in a band around the empirical one, for every law and every
number of values. If no law with one mode fits into the band, the law has at least two
([EQ-STAT-MODES-001]). The simplest curve in the band is the string that is pulled tight
between its walls; no other curve in the band has fewer modes.

The band allows for every law and is therefore careful. For the single question of one
mode or more, the distance to the nearest law with one mode is compared with that of
uniform samples ([EQ-STAT-MODES-002]), which needs far fewer values.

Main entry points:
    ``count_modes``: both statements for a sample.
    ``ModeCount``: the result.

Assumptions:
    Independent values from one continuous law. Several values may agree after
    rounding, but not a large part of them.

Common pitfalls:
    - "At least one mode" is not "exactly one". A small second group stays invisible
      until there are enough values.
    - The number is about the law of the sample. A mixture of two groups that are near
      to each other has one mode.

References:
    [EQ-STAT-MODES-001], [EQ-STAT-MODES-002], [REF-DONOHO-1988], [REF-MASSART-1990],
    [REF-HARTIGAN-HARTIGAN-1985], [REF-DAVIES-KOVAC-2004].

"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core.random_streams import RandomStream, resolve_stream

__all__ = ["ModeCount", "count_modes"]

Knot = tuple[float, float]
#: Largest number of values of a simulated uniform sample; the distance of longer ones
#: is scaled with the square root of their number.
_LONGEST = 1000


@dataclass(frozen=True, slots=True)
class ModeCount:
    """What a sample says about the number of modes of its law.

    Attributes:
        at_least: With the stated confidence the law has at least this many modes.
        confidence: The confidence.
        modes: The intervals of largest density of the simplest law in the band. There
            are ``at_least`` of them.
        distances: The largest distance of the distribution functions of the sample and
            of the nearest law with one mode, with two modes, and so on.
        p_value: Probability of a first distance at least as large if the law is
            uniform. Below 0.05 one mode is rejected at the level 5 %.
        size: Number of values.

    References:
        [EQ-STAT-MODES-001], [EQ-STAT-MODES-002].

    """

    at_least: int
    confidence: float
    modes: tuple[tuple[float, float], ...]
    distances: tuple[float, ...]
    p_value: float
    size: int


@_equation("EQ-STAT-MODES-001")
@_equation("EQ-STAT-MODES-002")
@_source("REF-DONOHO-1988", where=None, relation="background")
@_source("REF-HARTIGAN-HARTIGAN-1985", where=None, relation="background")
@_source("REF-MASSART-1990", where=None, relation="background")
def count_modes(
    sample: Sequence[float],
    confidence: float = 0.95,
    *,
    distances: int = 3,
    replicates: int = 999,
    seed: int | RandomStream | None = None,
) -> ModeCount:
    """Return a lower bound of the number of modes, and a test of one mode.

    Args:
        sample: At least four values.
        confidence: Confidence of the lower bound.
        distances: Number of distances to simpler laws.
        replicates: Number of uniform samples for the test.
        seed: Seed or stream of the uniform samples.

    Raises:
        ValueError: If the sample is too small, not finite, or rounded so coarsely that
            no continuous law fits.

    Equation:
        [EQ-STAT-MODES-001], [EQ-STAT-MODES-002].

    References:
        [EQ-STAT-MODES-001], [EQ-STAT-MODES-002], [REF-DONOHO-1988],
        [REF-MASSART-1990], [REF-HARTIGAN-HARTIGAN-1985].

    """
    values = sorted(float(v) for v in sample)
    n = len(values)
    if n < 4 or not all(map(math.isfinite, values)):
        raise ValueError("at least four finite values are needed")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")
    integer_at_least(distances, "distances")
    integer_at_least(replicates, "replicates")
    band = _Band(values)
    if band.least > math.sqrt(math.log(40.0) / (2.0 * n)):
        raise ValueError(
            "too many values agree for a continuous law; add the lost digits or do not "
            "round the data"
        )
    # Dvoretzky, Kiefer, Wolfowitz and Massart; true for every law and every n.
    radius = math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * n))
    modes = band.modes(max(radius, band.least))
    found = tuple(band.distance(k) for k in range(1, distances + 1))
    return ModeCount(
        len(modes),
        confidence,
        tuple(modes),
        found,
        _uniform_share(found[0], n, replicates, resolve_stream(seed).generator()),
        n,
    )


class _Band:
    """All distribution functions that are near to an empirical one.

    A continuous one passes every value of the sample through a gate: it is there at
    most the share of smaller values plus the radius, and at least the share of values
    up to this one minus the radius.

    References:
        [EQ-STAT-MODES-001].

    """

    @_equation("EQ-STAT-MODES-001")
    def __init__(self, values: Sequence[float]) -> None:
        """Count the values up to every different one.

        References:
            [EQ-STAT-MODES-001]. No equation is evaluated.

        """
        self.size = len(values)
        self.x: list[float] = []
        self.below: list[int] = []
        self.upto: list[int] = []
        for k, v in enumerate(values):
            if self.x and self.x[-1] == v:
                self.upto[-1] = k + 1
            else:
                self.x.append(v)
                self.below.append(k)
                self.upto.append(k + 1)
        most = max(b - a for a, b in zip(self.below, self.upto, strict=True))
        self.least = 0.5 * most / self.size

    @_equation("EQ-STAT-MODES-001")
    @_source("REF-DAVIES-KOVAC-2004", where=None, relation="background")
    def modes(self, radius: float) -> list[tuple[float, float]]:
        """Return the intervals of largest density of the simplest law in the band.

        References:
            [EQ-STAT-MODES-001], [REF-DAVIES-KOVAC-2004]. The string between the gates.

        """
        x, n = self.x, self.size
        far = 1e6 * (x[-1] - x[0] or 1.0)
        high = [min(c / n + radius, 1.0) for c in self.below]
        low = [
            min(max(c / n - radius, 0.0), top)
            for c, top in zip(self.upto, high, strict=True)
        ]
        knots = _string(
            [x[0] - far, *x, x[-1] + far], [0.0, *low, 1.0], [0.0, *high, 1.0]
        )
        found = []
        rising: float | None = None
        slope = 0.0
        for (a, p), (b, q) in itertools.pairwise(knots):
            fresh = (q - p) / (b - a)
            if fresh > slope * (1.0 + 1e-9):
                rising = a
            elif fresh < slope * (1.0 - 1e-9) and rising is not None:
                found.append((rising, a))
                rising = None
            slope = fresh
        return found

    @_equation("EQ-STAT-MODES-002")
    @_source("REF-HARTIGAN-HARTIGAN-1985", where=None, relation="background")
    def distance(self, modes: int, highest: float = 0.5) -> float:
        """Return the distance to the nearest law with a number of modes.

        References:
            [EQ-STAT-MODES-002], [REF-HARTIGAN-HARTIGAN-1985]. The smallest radius with
            so few modes, by bisection to one part in a million.

        """
        low, high = self.least, highest
        if len(self.modes(low)) <= modes:
            return low
        while high - low > 1e-6 * high:
            middle = 0.5 * (low + high)
            if len(self.modes(middle)) <= modes:
                high = middle
            else:
                low = middle
        return high


@_equation("EQ-STAT-MODES-001")
@_source("REF-DAVIES-KOVAC-2004", where=None, relation="background")
def _string(
    x: Sequence[float], low: Sequence[float], high: Sequence[float]
) -> list[Knot]:
    """Return the knots of the shortest line through a row of gates.

    From the last fixed knot the line can still leave between two chains: a convex one
    under the upper ends and a concave one over the lower ends. A gate that lies beyond
    one of them fixes the next knot.

    References:
        [EQ-STAT-MODES-001], [REF-DAVIES-KOVAC-2004]. The first and the last gate are
        points.

    """
    start = (x[0], low[0])
    knots = [start]
    chains = {1: deque([start]), -1: deque([start])}
    for k in range(1, len(x)):
        for side, y in ((1, high[k]), (-1, low[k])):
            own, other = chains[side], chains[-side]
            point = (x[k], y)
            while len(own) > 1 and side * _turn(own[-2], own[-1], point) <= 0.0:
                own.pop()
            if len(own) == 1:
                while len(other) > 1 and side * _turn(other[0], other[1], point) < 0.0:
                    other.popleft()
                    knots.append(other[0])
                    own[0] = other[0]
            own.append(point)
    rest = max(chains.values(), key=len)
    return knots + list(rest)[1:]


@_equation("EQ-STAT-MODES-001")
def _turn(a: Knot, b: Knot, c: Knot) -> float:
    """Return a positive number if the way from ``a`` over ``b`` to ``c`` turns left.

    References:
        [EQ-STAT-MODES-001]. Twice the area of a triangle.

    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


@_equation("EQ-STAT-MODES-002")
@_source("REF-HARTIGAN-HARTIGAN-1985", where=None, relation="background")
def _uniform_share(
    distance: float, size: int, replicates: int, draw: random.Random
) -> float:
    """Return the share of uniform samples that are farther from one mode.

    References:
        [EQ-STAT-MODES-002], [REF-HARTIGAN-HARTIGAN-1985]. The uniform law is the
        hardest one to tell from two modes.

    """
    count = min(size, _LONGEST)
    radius = distance * math.sqrt(size / count) * (1.0 - 1e-6)
    farther = 0
    for _ in range(replicates):
        band = _Band(sorted(draw.random() for _ in range(count)))
        farther += radius <= band.least or len(band.modes(radius)) > 1
    return (farther + 1) / (replicates + 1)
