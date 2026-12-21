"""The least fuel that holds an unstable point or orbit with imperfect knowledge.

A deviation from an unstable point grows like ``exp(l t)`` along one direction.
Its size ``z`` is known only from noisy measurements, and small disturbances act
on it. Two results follow.

*What can be known.* In a growing mode the velocity in the frame of the deviation is
``l`` times the position, whatever the forces are. A sensor of velocity therefore
tells as much about the mode as a sensor of position whose error is ``1 / l`` times as
large, and the steady error of the best filter depends on ``l`` and the sensors only
[EQ-AERO-SKFLOOR-001].

*What it costs.* The estimate of ``z`` performs a random walk of intensity ``s``
on top of its growth. Whatever rule chooses the impulses, the mean velocity change
per unit time is at least ``0.924 s sqrt(l) / c`` if the deviation stays bounded
in the mean, where ``c`` is the change of ``z`` per unit of velocity change. The
rule that attains it does nothing while ``|z|`` is below ``0.924 s / sqrt(l)`` and
otherwise pushes the estimate back to this edge, not to zero
[EQ-AERO-SKFLOOR-002]. Corrections to zero on a fixed schedule need 52 percent more
at the best interval, ``0.797 / l`` [EQ-AERO-SKFLOOR-003].

The calculus behind the bound is proved in Lean
(``formal/StatsLabFormal/StationKeepingFloor.lean``); the step from the random
process to it, by Ito's formula, is a written argument in ADR-0608.

Assumptions and validity.
    Linear deviations, constant coefficients, one real growing mode, Gaussian
    white errors, corrections of any size at any time without execution errors.
    Other modes are not part of the bound: the corrections drive the
    oscillations about a libration point, and damping them costs a little more.
    Station keeping with quadratic costs under noise [REF-FARQUHAR-1968],
    [REF-BREAKWELL-1973] and reflection at two barriers as the optimal form of such
    a control [REF-ALVAREZ-2018] are known. Results of ergodic singular control
    assume Brownian motion or a stable drift [REF-KARATZAS-1983],
    [REF-WEERASINGHE-2007]. The rule of one correction per growth time comes from
    [REF-SCHEERES-2003]; costs and upper bounds of given rules are in
    [REF-RENAULT-SCHEERES-2003] and [REF-GUSTAFSON-SCHEERES-2009].

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-SKFLOOR-001], [EQ-AERO-SKFLOOR-002], [EQ-AERO-SKFLOOR-003],
    [REF-ALVAREZ-2018], [REF-FARQUHAR-1968], [REF-BREAKWELL-1973],
    [REF-KARATZAS-1983], [REF-WEERASINGHE-2007], [REF-SCHEERES-2003],
    [REF-RENAULT-SCHEERES-2003], [REF-GUSTAFSON-SCHEERES-2009].

"""

from __future__ import annotations

import math
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real

__all__ = [
    "CorrectionBand",
    "CorrectionSchedule",
    "UnstableDeviationError",
    "least_correction_rate",
    "scheduled_correction_rate",
    "unstable_deviation_error",
]

# Root of 2 x D(x) = 1 with the Dawson function D, and where D is largest.
_EDGE = 0.9241388730045918
# Root of 1 - exp(-2 y) = y.
_INTERVAL = 0.7968121300200199


class UnstableDeviationError(NamedTuple):
    """Steady knowledge of the growing part of a deviation.

    Attributes:
        deviation: Standard deviation of the error of the best estimate, as a
            position along the growing direction.
        intensity: Intensity of the random walk of the estimate, a position per
            square root of time.

    """

    deviation: float
    intensity: float


class CorrectionBand(NamedTuple):
    """Corrections at the edge of a band.

    Attributes:
        band: Largest size of the estimated deviation that is left alone.
        rate: Mean velocity change per unit time.

    """

    band: float
    rate: float


class CorrectionSchedule(NamedTuple):
    """Corrections to zero at equal intervals.

    Attributes:
        interval: Time between two corrections.
        rate: Mean velocity change per unit time.

    """

    interval: float
    rate: float


@_equation("EQ-AERO-SKFLOOR-002")
def _dawson(x: float) -> float:
    """Return ``exp(-x^2)`` times the integral of ``exp(u^2)`` from 0 to ``x > 0``.

    References:
        [EQ-AERO-SKFLOOR-002].

    """
    square = x * x
    if x > 6.0:
        # The omitted terms are below 1e-15 of the sum.
        total = term = 1.0
        for k in range(1, 25):
            term *= (2 * k - 1) / (2.0 * square)
            total += term
        return 0.5 * total / x
    total = term = x
    k = 0
    while term > 1e-18 * total:
        k += 1
        term *= square / k
        total += term / (2 * k + 1)
    return math.exp(-square) * total


@_equation("EQ-AERO-SKFLOOR-002")
def _positive(value: float, name: str) -> float:
    """Return a finite number greater than zero.

    References:
        [EQ-AERO-SKFLOOR-002].

    """
    number = _real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


@_equation("EQ-AERO-SKFLOOR-002")
def _finite(*values: float) -> None:
    """Refuse results outside the floating-point range.

    References:
        [EQ-AERO-SKFLOOR-002].

    """
    if not all(math.isfinite(v) and v > 0.0 for v in values):
        raise ValueError("the result is outside the floating-point range")


@_equation("EQ-AERO-SKFLOOR-001")
@_scientific_method(
    "uncertis.unstable_deviation_error",
    operation="orbit.station_keeping.unstable_deviation_error",
)
def unstable_deviation_error(
    growth_rate: float,
    *,
    position_noise: float | None = None,
    velocity_noise: float | None = None,
    disturbance: float = 0.0,
) -> UnstableDeviationError:
    """Return how well the growing part of a deviation can be known.

    A measurement with standard deviation ``e`` along each axis, repeated after every
    time ``d``, has the noise ``e sqrt(d)`` if ``d`` is much shorter than ``1 /
    growth_rate``. The velocity is relative to the frame in which the deviation grows,
    for a libration point the rotating one; a sensor of inertial velocity also sees
    the turn of the deviation and gives a little more. With velocity measurements only
    and no disturbance the error is ``velocity_noise * sqrt(2 / growth_rate)``: the
    geometry of the forces does not matter. The values hold after the start has been
    forgotten and if the other parts of the deviation are known; otherwise they are
    lower bounds.

    Args:
        growth_rate: Growth rate ``l`` of the deviation, positive.
        position_noise: Noise of a position sensor, positive, a position times the
            square root of a time; no such sensor if omitted.
        velocity_noise: Noise of a velocity sensor, positive, a velocity times the
            square root of a time; no such sensor if omitted.
        disturbance: Intensity of the random disturbance of the growing part, a
            position per square root of time, not negative.

    Returns:
        The standard deviation of the error and the intensity that
        ``least_correction_rate`` needs.

    Raises:
        ValueError: If no sensor is given, an argument is not finite or outside its
            range, or a result is outside the floating-point range.

    Equation:
        [EQ-AERO-SKFLOOR-001].

    References:
        [EQ-AERO-SKFLOOR-001].

    """
    rate = _positive(growth_rate, "growth_rate")
    push = _real(disturbance, name="disturbance")
    if push < 0.0:
        raise ValueError("disturbance must not be negative")
    # Square root of the information about the deviation per unit time.
    known = []
    if position_noise is not None:
        known.append(1.0 / _positive(position_noise, "position_noise"))
    if velocity_noise is not None:
        known.append(rate / _positive(velocity_noise, "velocity_noise"))
    if not known:
        raise ValueError("position_noise or velocity_noise is needed")
    information = math.hypot(*known)
    _finite(information)
    # The variance P solves 2 l P + push^2 = (information P)^2.
    root = math.sqrt(rate)
    spread = push * information / rate
    factor = 1.0 + math.hypot(1.0, spread)
    deviation = root * math.sqrt(factor) / information
    intensity = rate * factor / information
    _finite(deviation, intensity)
    return UnstableDeviationError(deviation=deviation, intensity=intensity)


@_equation("EQ-AERO-SKFLOOR-002")
@_source("REF-ALVAREZ-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.least_correction_rate",
    operation="orbit.station_keeping.least_correction_rate",
)
def least_correction_rate(
    growth_rate: float,
    intensity: float,
    *,
    response: float,
    band: float | None = None,
) -> CorrectionBand:
    """Return the least mean velocity change that holds an unstable deviation.

    The estimate obeys ``dz = l z dt + s dW`` between corrections. No rule that
    keeps ``z`` bounded in the mean needs less than the returned rate, whether it
    uses impulses or thrust, on a schedule or not. The least rate belongs to the
    band ``0.924 s / sqrt(l)``, and there it equals the growth ``l`` times the band.
    With ``band`` given the function returns the rate for reflection at that edge.
    A narrow band costs ``s^2 / (2 band)`` and a wide one ``l band``, each divided
    by the response.

    Args:
        growth_rate: Growth rate ``l``, positive.
        intensity: Intensity ``s`` of the random walk of the estimate, positive;
            see ``unstable_deviation_error``.
        response: Change ``c`` of the deviation per unit of velocity change in the
            best direction, positive. It is the length of the velocity part of the
            left eigenvector scaled so that its product with the growing direction
            of unit position is one. For ``x'' = l^2 x`` it is ``1 / (2 l)``.
        band: Size of the deviation at which corrections start; the best one by
            default.

    Returns:
        The band and the mean velocity change per unit time.

    Raises:
        ValueError: If an argument is not finite or not positive, or a result is
            outside the floating-point range.

    Equation:
        [EQ-AERO-SKFLOOR-002].

    References:
        [EQ-AERO-SKFLOOR-002], [REF-ALVAREZ-2018].

    """
    rate = _positive(growth_rate, "growth_rate")
    walk = _positive(intensity, "intensity")
    effect = _positive(response, "response")
    root = math.sqrt(rate)
    if band is None:
        edge, factor = _EDGE * walk / root, _EDGE
    else:
        edge = _positive(band, "band")
        scaled = edge / walk * root
        _finite(scaled)
        factor = 0.5 / _dawson(scaled)
    cost = factor * walk * root / effect
    _finite(edge, cost)
    return CorrectionBand(band=edge, rate=cost)


@_equation("EQ-AERO-SKFLOOR-003")
@_source(
    "REF-SCHEERES-2003",
    where="section 4.3.2, eqs. 108-115",
    relation="adapts",
    note="same rule with process noise instead of an error of the estimate",
)
@_source("REF-RENAULT-SCHEERES-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.scheduled_correction_rate",
    operation="orbit.station_keeping.scheduled_correction_rate",
)
def scheduled_correction_rate(
    growth_rate: float,
    intensity: float,
    *,
    response: float,
    interval: float | None = None,
) -> CorrectionSchedule:
    """Return the mean velocity change of corrections to zero on a schedule.

    Each correction removes the estimated deviation that has built up since the
    last one. The best interval is ``0.797 / l``, about 1.15 doubling times; its rate
    is 1.52 times that of ``least_correction_rate``. With an error of the estimate
    instead of process noise the best interval is ``1 / l`` [REF-SCHEERES-2003].

    Args:
        growth_rate: Growth rate ``l``, positive.
        intensity: Intensity ``s`` of the random walk of the estimate, positive.
        response: Change of the deviation per unit of velocity change, positive;
            see ``least_correction_rate``.
        interval: Time between two corrections, positive and at most ``350 / l``;
            the best one by default.

    Returns:
        The interval and the mean velocity change per unit time.

    Raises:
        ValueError: If an argument is not finite or outside its range, or a result
            is outside the floating-point range.

    Equation:
        [EQ-AERO-SKFLOOR-003].

    References:
        [EQ-AERO-SKFLOOR-003], [REF-SCHEERES-2003], [REF-RENAULT-SCHEERES-2003].

    """
    rate = _positive(growth_rate, "growth_rate")
    walk = _positive(intensity, "intensity")
    effect = _positive(response, "response")
    if interval is None:
        time, angle = _INTERVAL / rate, _INTERVAL
    else:
        time = _positive(interval, "interval")
        angle = rate * time
        if not 0.0 < angle <= 350.0:
            raise ValueError("growth_rate * interval is out of range")
    # Mean size of a normal variable with the variance built up in one interval.
    factor = math.sqrt(math.expm1(2.0 * angle) / math.pi) / angle
    cost = factor * walk * math.sqrt(rate) / effect
    _finite(time, cost)
    return CorrectionSchedule(interval=time, rate=cost)
