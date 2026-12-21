"""Least fuel that holds an unstable point with impulses that cannot be small.

The rule of least fuel in ``station_keeping_floor`` makes arbitrarily many
arbitrarily small corrections. A thruster has a smallest impulse, and each correction
costs work. With either limit the best rule waits until the deviation reaches a trigger
and then corrects to a target closer to zero, not to zero. In scaled units the Dawson
function has the same value at the trigger and at the target [EQ-AERO-SKIMP-001].

The rule is the best one among all rules, with any number of targets and any
dependence on the past, not only among those with one trigger and one target. The
argument is in ADR-0611; its inequalities are proved in Lean
(``formal/StatsLabFormal/StationKeepingImpulse.lean``).

Assumptions and validity.
    One real growing mode with constant coefficients, Gaussian white errors, exact
    impulses at any time. Along an orbit whose coefficients change the result is an
    estimate, not a bound.

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-SKIMP-001], [EQ-AERO-SKFLOOR-002].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.engineering.aerospace.conjunction import _gauss_legendre
from uncertis.engineering.aerospace.station_keeping_floor import (
    _EDGE,
    _dawson,
    _finite,
    _positive,
)

__all__ = ["ImpulseRule", "limited_correction_rate"]


class ImpulseRule(NamedTuple):
    """Best rule for corrections with a smallest size or a fixed cost.

    Attributes:
        trigger: Size of the estimated deviation at which the rule corrects.
        target: Size of the deviation after the correction, on the same side of zero.
        cost: Least mean cost per unit time, with the fixed cost of the corrections.
        velocity: Velocity change per unit time without the fixed cost.
        frequency: Corrections per unit time; infinite without either limit.

    """

    trigger: float
    target: float
    cost: float
    velocity: float
    frequency: float


# Beyond this size in scaled units the rule is outside the supported range.
_LARGEST = 1e6


@_equation("EQ-AERO-SKIMP-001")
def _halve(low: float, high: float, above: Callable[[float], bool]) -> float:
    """Return the place in ``[low, high]`` where ``above`` turns from true to false.

    References:
        [EQ-AERO-SKIMP-001].

    """
    for _ in range(200):
        middle = 0.5 * (low + high)
        if not low < middle < high:
            break
        if above(middle):
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


@_equation("EQ-AERO-SKIMP-001")
def _partner(target: float) -> float:
    """Return the place beyond the largest value with the same Dawson function.

    References:
        [EQ-AERO-SKIMP-001].

    """
    level = _dawson(target)
    # x D(x) stays below 0.65.
    return _halve(_EDGE, max(0.65 / level, _EDGE), lambda x: _dawson(x) > level)


@_equation("EQ-AERO-SKIMP-001")
def _area(low: float, high: float, level: float) -> float:
    """Return the integral of the Dawson function less ``level``.

    References:
        [EQ-AERO-SKIMP-001].

    """
    nodes, weights = _gauss_legendre(16)
    parts, left = [], low
    while left < high:
        right = min(high, left + 0.5 * max(1.0, left))
        half, middle = 0.5 * (right - left), 0.5 * (right + left)
        parts += [
            half * w * (_dawson(middle + half * u) - level)
            for u, w in zip(nodes, weights, strict=True)
        ]
        left = right
    return math.fsum(parts)


@_equation("EQ-AERO-SKIMP-001")
@_scientific_method(
    "uncertis.limited_correction_rate",
    operation="orbit.station_keeping.limited_correction_rate",
)
def limited_correction_rate(
    growth_rate: float,
    intensity: float,
    *,
    response: float,
    smallest: float = 0.0,
    fixed_cost: float = 0.0,
) -> ImpulseRule:
    """Return the best rule for corrections with a smallest size or a fixed cost.

    The mean cost per unit time is the velocity change plus ``fixed_cost`` for each
    correction. Let ``u = s / (sqrt(l) c)`` be the unit of velocity change. A smallest
    impulse ``m`` raises the least cost by the factor ``1 + (m / u)^2 / 12`` as long as
    it is small, a fixed cost ``k`` by the factor ``1 + (3 k / (4 u))^(2/3)``. So an
    impulse as large as ``u / 2`` costs 2 % and one of ``u`` costs 8 %, with only one
    correction per time of growth ``1 / l``.

    Args:
        growth_rate: Growth rate ``l``, positive.
        intensity: Intensity ``s`` of the random walk of the estimate, positive.
        response: Change ``c`` of the deviation per unit of velocity change, positive;
            see ``least_correction_rate``.
        smallest: Smallest velocity change of a correction, zero or more.
        fixed_cost: Cost of each correction in units of velocity change, zero or more.

    Returns:
        The rule, its cost, velocity change and number of corrections per unit time.

    Raises:
        ValueError: If an argument is not finite or outside its range, a limit is
            above ``1e6 u``, or a result is outside the floating-point range.

    Equation:
        [EQ-AERO-SKIMP-001].

    References:
        [EQ-AERO-SKIMP-001].

    """
    rate = _positive(growth_rate, "growth_rate")
    walk = _positive(intensity, "intensity")
    effect = _positive(response, "response")
    size = _real(smallest, name="smallest")
    work = _real(fixed_cost, name="fixed_cost")
    if size < 0.0 or work < 0.0:
        raise ValueError("smallest and fixed_cost must be zero or more")
    root = math.sqrt(rate)
    unit = walk / root / effect
    _finite(unit)
    least, fixed = size / unit, work / unit
    if not (least <= _LARGEST and fixed <= _LARGEST):
        raise ValueError("a limit is outside the supported range")
    # Half the width of the window that a small fixed cost asks for. Below 1e-5 the
    # window cannot be resolved better than by this expansion.
    half = (0.75 * fixed) ** (1.0 / 3.0)
    low = high = _EDGE
    if half >= 1e-5:

        def dear(a: float) -> bool:
            """Return whether the window from ``a`` pays more than the fixed cost.

            References:
                [EQ-AERO-SKIMP-001].

            """
            level = _dawson(a)
            return _area(a, _partner(a), level) > fixed * level

        low = _halve(1e-7, _EDGE, dear)
        high = _partner(low)
    elif half > 0.0:
        low, high = _EDGE - half, _EDGE + half
    if high - low < least:
        if least >= 1e-5:
            low = _halve(0.0, _EDGE, lambda a: _dawson(a) < _dawson(a + least))
            high = low + least
        else:
            # The Dawson function is flat at its largest value, so equal values cannot
            # be found to better than this; the window is symmetric to first order.
            low, high = _EDGE - 0.5 * least, _EDGE + 0.5 * least
    step = high - low
    if step > 0.0:
        frequency = 0.5 / _area(low, high, 0.0)
        cost, velocity = (step + fixed) * frequency, step * frequency
    else:
        frequency, cost, velocity = math.inf, _EDGE, _EDGE
    scale = walk / root
    result = ImpulseRule(
        trigger=high * scale,
        target=low * scale,
        cost=cost * unit * rate,
        velocity=velocity * unit * rate,
        frequency=frequency * rate,
    )
    _finite(result.trigger, result.target, result.cost, result.velocity)
    return result
