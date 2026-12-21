"""Bounds of the fuel that holds an unstable orbit, a small distance or a spiral.

``least_correction_rate`` treats an unstable deviation with constant coefficients.
Three extensions follow.

*Orbits.* Along an orbit the growth, the random walk of the estimate and the effect of
a correction change with the place. A correction that would act better a little later
can wait: only the best effect within reach counts, reduced by the growth until then.
With it the least fuel lies between two numbers that need no optimisation
[EQ-AERO-SKBOUND-001].

*Accuracy.* The least fuel for a given root mean square of the deviation belongs to a
narrower band [EQ-AERO-SKBOUND-002].

*Spirals.* A deviation that turns while it grows, as at a triangular point with too
heavy a companion, is best held in a disc [EQ-AERO-SKBOUND-003].

The inequalities behind the bounds are proved in Lean
(``formal/StatsLabFormal/StationKeepingOrbit.lean``, ``StationKeepingPareto.lean``,
``StationKeepingSpiral.lean``). The steps from the random process to them, by Ito's
formula, are written arguments in ADR-0609 and ADR-0610.

Assumptions and validity.
    Linear deviations with one growing mode, or one growing spiral, Gaussian white
    errors, corrections of any size at any time without execution errors. The other
    modes are not part of the bounds. In particular a correction along the best
    direction may change the energy of the orbit and so its period; see
    ``orbit_correction_bounds``.

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-SKBOUND-001], [EQ-AERO-SKBOUND-002], [EQ-AERO-SKBOUND-003],
    [REF-ALVAREZ-2018], [REF-SIMO-ETAL-1987].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.engineering.aerospace.station_keeping_floor import (
    _EDGE,
    CorrectionBand,
    _finite,
    _positive,
)

__all__ = [
    "OrbitCorrectionBounds",
    "accurate_correction_rate",
    "orbit_correction_bounds",
    "spiral_correction_rate",
]

# Integral from 0 to _EDGE of the slope 2 b D(x) of the cost function.
_VALUE = 0.6076259533617682
# Square root of the positive root of exp(y) = 1 + 2 y.
_RADIUS = 1.120906422778534


class OrbitCorrectionBounds(NamedTuple):
    """Bounds of the least mean velocity change along a periodic orbit.

    Attributes:
        floor: No rule needs less.
        ceiling: Mean velocity change that the rule described by the next two
            fields does not exceed.
        band: Size of the estimated deviation at the start of each part of the orbit
            to which the rule corrects.
        wait: Whether a correction in this part can be replaced by a cheaper one
            in another part, for each part. In a part with a negative growth rate the
            place for corrections is its end.

    """

    floor: float
    ceiling: float
    band: tuple[float, ...]
    wait: tuple[bool, ...]


@_equation("EQ-AERO-SKBOUND-001")
def _least_total(prices: Sequence[float], widths: Sequence[float]) -> float:
    """Return the largest certified cost over one period for a step function.

    The bound is the integral over all levels ``m`` of ``b l - V`` over the
    intervals of length ``l`` where the price is above ``m``, if positive. The parts
    are added in the order of falling prices, and intervals are joined.

    References:
        [EQ-AERO-SKBOUND-001].

    """
    n = len(prices)
    order = sorted(range(n), key=prices.__getitem__, reverse=True)
    # For both ends of each interval, its length and its other end.
    length: dict[int, float] = {}
    other: dict[int, int] = {}
    active = total = 0.0
    for place, i in enumerate(order[:-1]):
        first = last = i
        width = widths[i]
        for side in (-1, 1):
            j = (i + side) % n
            if j in other:
                part = length[j]
                active -= max(_EDGE * part - _VALUE, 0.0)
                width += part
                end = other[j]
                if side < 0:
                    first = end
                else:
                    last = end
        for end in {first, last}:
            length[end] = width
        # A cell inside an interval is never looked up again.
        other[i], other[first], other[last] = i, last, first
        active += max(_EDGE * width - _VALUE, 0.0)
        total += active * (prices[i] - prices[order[place + 1]])
    return total + _EDGE * math.fsum(widths) * prices[order[-1]]


@_equation("EQ-AERO-SKBOUND-001")
@_source(
    "REF-SIMO-ETAL-1987",
    where="section 4",
    relation="background",
    note="deterministic form of the deferral of corrections",
)
@_scientific_method(
    "uncertis.orbit_correction_bounds",
    operation="orbit.station_keeping.orbit_correction_bounds",
)
def orbit_correction_bounds(
    durations: Sequence[float],
    growth_rates: Sequence[float],
    intensities: Sequence[float],
    responses: Sequence[float],
    *,
    steps: int = 8,
) -> OrbitCorrectionBounds:
    """Return bounds of the least mean velocity change that holds an orbit.

    The orbit is cut into parts with constant coefficients. In each part the estimate
    of the growing component obeys ``dz = l z dt + s dW + c dU``. No rule for which the
    mean size of ``z`` stays bounded, or grows slower than time, needs less than
    ``floor``. The rule that corrects to the edge of ``band``, and replaces each
    correction by the one of largest effect within reach, needs at most ``ceiling``.
    With many cells the ratio of the two is below 2.92 for every orbit, and it is close
    to one if the coefficients change slowly or if the period is short against the time
    of growth. With few cells and parts in which much happens it can be far larger.

    For a periodic orbit of a spacecraft let ``p`` be the left Floquet vector of the
    growing mode, ``p' = l p - A^T p``. Then ``z = p . x``, the response is the
    length of the velocity part of ``p``, and ``s^2`` is the rate at which
    measurements reduce the variance of ``z``. If corrections must not change the
    energy, and with it the period, the response is the length of the part of the
    velocity part of ``p`` that is perpendicular to the velocity. The constant factor
    of ``p`` does not matter, nor does a sign that changes from one revolution to the
    next, as it does for a negative Floquet multiplier.

    Args:
        durations: Duration of each part, positive; their sum is the period.
        growth_rates: Growth rate ``l`` in each part; the growth over the period must
            be positive.
        intensities: Intensity ``s`` in each part, not negative and not all zero.
        responses: Largest change ``c`` of the component per unit of velocity
            change in each part, not negative and not all zero.
        steps: Cells in each part. The bounds hold for each value and approach their
            limits as it grows.

    Returns:
        The two bounds and the rule of the upper one.

    Raises:
        ValueError: If the sequences are empty or differ in length, a value is not
            finite or outside its range, the deviation does not grow over a period, or
            a result is outside the floating-point range.

    Equation:
        [EQ-AERO-SKBOUND-001].

    References:
        [EQ-AERO-SKBOUND-001], [REF-SIMO-ETAL-1987].

    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    n = len(durations)
    if n == 0 or not n == len(growth_rates) == len(intensities) == len(responses):
        raise ValueError("the sequences must have the same length, at least one")
    d = [_positive(v, "durations") for v in durations]
    rate = [_real(v, name="growth_rates") for v in growth_rates]
    s = [_real(v, name="intensities") for v in intensities]
    c = [_real(v, name="responses") for v in responses]
    if min(s) < 0.0 or min(c) < 0.0 or max(s) == 0.0 or max(c) == 0.0:
        raise ValueError(
            "intensities and responses must be zero or more, and not all zero"
        )
    # Scaled to largest values of one.
    walk, effect = max(s), max(c)
    s, c = [v / walk for v in s], [v / effect for v in c]
    growth = math.fsum(a * b for a, b in zip(rate, d, strict=True))
    if growth <= 0.0:
        raise ValueError("the deviation must grow over a period")
    if max(abs(a * b) for a, b in zip(rate, d, strict=True)) > 300.0 or growth > 300.0:
        raise ValueError("the growth is outside the supported range")
    # Cells, last one first. In a cell h' = 2 l h - s^2, solved backwards.
    cells = [(i, d[i] / steps) for i in range(n - 1, -1, -1) for _ in range(steps)]
    kept = [math.exp(-2.0 * rate[i] * t) for i, t in cells]
    added = [
        s[i] ** 2
        * (t if rate[i] == 0.0 else -math.expm1(-2.0 * rate[i] * t) / 2.0 / rate[i])
        for i, t in cells
    ]
    size = 0.0
    for a, b in zip(kept, added, strict=True):
        size = size * a + b
    size /= -math.expm1(-2.0 * growth)
    # Best response within reach at the end of the period: two passes are enough.
    reach = 0.0
    for _ in range(2):
        for i, t in cells:
            after = max(reach, c[i]) if rate[i] < 0.0 else reach
            reach = max(c[i], after * math.exp(-rate[i] * t))
    low, high, widths = [], [], []
    band, wait = [0.0] * n, [True] * n
    for (i, t), a, b in zip(cells, kept, added, strict=True):
        before = size * a + b
        far, near = math.sqrt(2.0 * size), math.sqrt(2.0 * before)
        # Another part must be better than the best place in this one, which is the
        # start for a growing and the end for a shrinking deviation.
        wait[i] = wait[i] and c[i] < reach * math.exp(-max(rate[i], 0.0) * t)
        # A deviation that shrinks is best corrected at the end of the cell.
        after = max(reach, c[i]) if rate[i] < 0.0 else reach
        earlier = after * math.exp(-rate[i] * t)
        # The price is the smaller one of two monotone functions in the cell: the one
        # of a correction now, and that of one after the cell.
        now = (near / c[i], far / c[i]) if c[i] > 0.0 else (math.inf, math.inf)
        later = (near / earlier, far / after) if earlier > 0.0 else (math.inf, math.inf)
        low.append(min(*now, *later))
        high.append(min(max(now), max(later)))
        # The clock advances by the integral of s^2 / (2 h).
        advance = rate[i] * t + 0.5 * math.log(before / size) if b > 0.0 else 0.0
        widths.append(max(advance, 0.0))
        reach = max(c[i], earlier)
        size, band[i] = before, _EDGE * near * walk
    unit = walk / effect / math.fsum(d)
    ceiling = _EDGE * math.fsum(a * b for a, b in zip(high, widths, strict=True)) * unit
    floor = _least_total(low, widths) * unit
    _finite(ceiling, floor)
    return OrbitCorrectionBounds(
        floor=floor, ceiling=ceiling, band=tuple(band), wait=tuple(wait)
    )


@_equation("EQ-AERO-SKBOUND-002")
def _band_square(edge: float) -> tuple[float, float]:
    """Return the mean square and the cost of reflection at ``edge``, scaled.

    References:
        [EQ-AERO-SKBOUND-002].

    """
    # 1 - D(x) / x as an alternating series, so that small edges lose no digits.
    square, term, lack, k = edge * edge, 1.0, 0.0, 0
    while abs(term) > 1e-18 * lack or k < 2:
        k += 1
        term *= -2.0 * square / (2 * k + 1)
        lack -= term
    return 0.5 * lack / (1.0 - lack), 0.5 / (edge * (1.0 - lack))


@_equation("EQ-AERO-SKBOUND-002")
@_source("REF-ALVAREZ-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.accurate_correction_rate",
    operation="orbit.station_keeping.accurate_correction_rate",
)
def accurate_correction_rate(
    growth_rate: float,
    intensity: float,
    *,
    response: float,
    deviation: float,
) -> CorrectionBand:
    """Return the least mean velocity change for a given accuracy.

    Among all rules whose estimated deviation has a root mean square of at most
    ``deviation``, the one that corrects to the edge of the returned band needs the
    least. Above ``0.595 s / sqrt(l)`` the limit costs nothing, and the result is that
    of ``least_correction_rate``. For a small deviation ``q`` the cost is
    ``s^2 / (2 sqrt(3) q c)``. The error of the estimate comes on top of the
    deviation: the mean squares add.

    Args:
        growth_rate: Growth rate ``l``, positive.
        intensity: Intensity ``s`` of the random walk of the estimate, positive.
        response: Change of the deviation per unit of velocity change, positive;
            see ``least_correction_rate``.
        deviation: Largest root mean square of the estimated deviation, positive.

    Returns:
        The band and the mean velocity change per unit time.

    Raises:
        ValueError: If an argument is not finite or not positive, or a result is
            outside the floating-point range.

    Equation:
        [EQ-AERO-SKBOUND-002].

    References:
        [EQ-AERO-SKBOUND-002], [REF-ALVAREZ-2018].

    """
    rate = _positive(growth_rate, "growth_rate")
    walk = _positive(intensity, "intensity")
    effect = _positive(response, "response")
    root = math.sqrt(rate)
    wanted = _positive(deviation, "deviation") / walk * root
    _finite(wanted)
    edge, factor = _EDGE, _EDGE
    if wanted * wanted < _band_square(_EDGE)[0]:
        # The mean square lies between edge^2 / 3 and 0.415 edge^2 on this range.
        low, high = 1.5 * wanted, min(1.7320508075688774 * wanted, _EDGE)
        for _ in range(60):
            edge = 0.5 * (low + high)
            if math.sqrt(_band_square(edge)[0]) < wanted:
                low = edge
            else:
                high = edge
        factor = _band_square(edge)[1]
    band, cost = edge * walk / root, factor * walk * root / effect
    _finite(band, cost)
    return CorrectionBand(band=band, rate=cost)


@_equation("EQ-AERO-SKBOUND-003")
@_scientific_method(
    "uncertis.spiral_correction_rate",
    operation="orbit.station_keeping.spiral_correction_rate",
)
def spiral_correction_rate(
    growth_rate: float, intensity: float, *, response: float
) -> CorrectionBand:
    """Return the least mean velocity change that holds a growing oscillation.

    The growing part is a complex number with ``dz = (l + i w) z dt + s dW + c dU``.
    The real and the imaginary part of the noise are independent with the intensity
    ``s`` each. The least rate is ``1.567 s sqrt(l) / c``, for every frequency ``w``,
    and the rule corrects towards zero to the edge of a disc of radius
    ``1.121 s / sqrt(l)``.

    If the effect of a correction depends on its direction, with the largest value
    ``response``, the rate is a lower bound only.

    Args:
        growth_rate: Growth rate ``l``, positive.
        intensity: Intensity ``s`` of each part of the noise of the estimate, positive.
        response: Change of ``|z|`` per unit of velocity change, positive.

    Returns:
        The radius of the disc and the mean velocity change per unit time.

    Raises:
        ValueError: If an argument is not finite or not positive, or a result is
            outside the floating-point range.

    Equation:
        [EQ-AERO-SKBOUND-003].

    References:
        [EQ-AERO-SKBOUND-003].

    """
    rate = _positive(growth_rate, "growth_rate")
    walk = _positive(intensity, "intensity")
    effect = _positive(response, "response")
    root = math.sqrt(rate)
    band = _RADIUS * walk / root
    cost = (_RADIUS + 0.5 / _RADIUS) * walk * root / effect
    _finite(band, cost)
    return CorrectionBand(band=band, rate=cost)
