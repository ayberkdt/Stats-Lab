"""When to correct an unstable orbit: the interval of least correction cost.

A libration-point orbit has one direction along which an error grows as
``e^(L t)``. Each manoeuvre cancels the measured error along that direction.
Frequent manoeuvres spend propellant on navigation noise, rare ones on
exponential growth, so the cost per unit time has a minimum. That a minimum
exists near the characteristic time ``1 / L`` was found numerically in
[REF-RENAULT-SCHEERES-2002]. This module gives it in closed form for
independent navigation fixes, a fixed and a proportional execution error and
random forcing [EQ-AERO-CORR-001], [EQ-AERO-CORR-002].

With ``u = L T`` the mean-square correction is ``a e^(2u) + b`` with
``|b| <= a``, and without proportional error the best interval solves
``u = 1 + (b / a) e^(-2u)``. Three consequences are proved in Lean
(``formal/StatsLabFormal/StationKeeping.lean``):

- without proportional error the best interval lies between 0.79 and 1.11
  e-folding times for every mixture of the other noises;
- without proportional error, one manoeuvre per e-folding time costs at most
  2 % more than the best interval, so the noise levels need not be known;
- a proportional execution error can only shorten the best interval.

Assumptions and validity.
    One unstable direction with a constant rate; a manoeuvre that cancels the
    measured error along that direction only; errors small enough for linear
    growth; a new independent fix at each manoeuvre. The window does not
    apply to a controller that also drives the position to a target: the one
    of [REF-RENAULT-SCHEERES-2002] has its best interval at about 1.35
    e-folding times. When a filter combines all past fixes there is no best
    interval and :func:`filtered_correction_rate` applies
    [EQ-AERO-CORR-003]. The cost is the root-mean-square correction per unit
    time along the unstable direction; converting it to propellant needs the
    geometry of the orbit.

Experimental (added in 0.28).

References:
    [EQ-AERO-CORR-001], [EQ-AERO-CORR-002], [EQ-AERO-CORR-003],
    [REF-RENAULT-SCHEERES-2002].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.numerics.optimize.root_finding import brent_root

__all__ = [
    "CorrectionInterval",
    "CorrectionNoise",
    "correction_rate",
    "filtered_correction_rate",
    "optimal_correction_interval",
]


@dataclass(frozen=True, slots=True)
class CorrectionNoise:
    """Noise along the unstable direction, in the unit of the coordinate.

    Attributes:
        navigation_std: Standard deviation of the fix used by a manoeuvre.
        process_density: Two-sided spectral density of random forcing, in
            squared units per unit time.
        execution_std: Standard deviation of the part of the execution error
            that does not depend on the size of the manoeuvre.
        execution_error: Relative standard deviation of the part that is
            proportional to the manoeuvre, below one.

    References:
        [EQ-AERO-CORR-001].

    """

    navigation_std: float
    process_density: float = 0.0
    execution_std: float = 0.0
    execution_error: float = 0.0

    @_equation("EQ-AERO-CORR-001")
    def __post_init__(self) -> None:
        """Validate the four levels.

        References:
            [EQ-AERO-CORR-001]. No equation is evaluated.

        """
        for name in (
            "navigation_std",
            "process_density",
            "execution_std",
            "execution_error",
        ):
            if _real(getattr(self, name), name=name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.execution_error >= 1.0:
            raise ValueError("execution_error must be below one")
        if self.navigation_std + self.process_density + self.execution_std == 0.0:
            raise ValueError("at least one additive noise level must be positive")


@dataclass(frozen=True, slots=True)
class CorrectionInterval:
    """The interval of least cost.

    Attributes:
        interval: Best time between manoeuvres.
        efolds: The same in e-folding times, ``growth_rate * interval``.
        rate: Root-mean-square correction per unit time at that interval.
        one_efold_excess: Relative extra cost of one manoeuvre per e-folding
            time, infinite when that interval does not keep the error bounded.

    References:
        [EQ-AERO-CORR-002].

    """

    interval: float
    efolds: float
    rate: float
    one_efold_excess: float


@_equation("EQ-AERO-CORR-001")
def _growth(value: float) -> float:
    """Return a positive growth rate.

    References:
        [EQ-AERO-CORR-001]. No equation is evaluated.

    """
    rate = _real(value, name="growth_rate")
    if rate <= 0.0:
        raise ValueError("growth_rate must be positive")
    return rate


@_equation("EQ-AERO-CORR-001")
def _levels(noise: CorrectionNoise, growth_rate: float) -> tuple[float, float, float]:
    """Return the variances ``s^2``, ``q / (2 L)`` and ``f^2``.

    The mean-square correction is ``a e^(2u) + b`` with ``a`` their sum and
    ``b`` the first minus the second.

    References:
        [EQ-AERO-CORR-001].

    """
    fix = noise.navigation_std * noise.navigation_std
    forcing = 0.5 * noise.process_density / growth_rate
    fixed = noise.execution_std * noise.execution_std
    if not 0.0 < fix + forcing + fixed < math.inf:
        raise ValueError("the squared noise levels leave the floating-point range")
    return fix, forcing, fixed


@_equation("EQ-AERO-CORR-001")
@_source("REF-RENAULT-SCHEERES-2002", where="Optimal spacing", relation="background")
@_scientific_method(
    "uncertis.orbit_correction_rate", operation="orbit.station_keeping.cost_rate"
)
def correction_rate(
    interval: float, growth_rate: float, noise: CorrectionNoise
) -> float:
    """Return the steady root-mean-square correction per unit time.

    ``sqrt((a e^(2u) + b) / (1 - h^2 e^(2u))) / T`` with ``u = L T`` and ``h``
    the proportional execution error.

    Args:
        interval: Time ``T`` between manoeuvres, positive.
        growth_rate: Rate ``L`` of the unstable direction, positive.
        noise: Noise levels along that direction.

    Returns:
        The rate, or ``math.inf`` when ``h e^u >= 1``: the manoeuvres then
        add more error than they remove and there is no steady state. It is
        also ``math.inf`` when ``e^u`` exceeds the floating-point range.

    Raises:
        ValueError: If the interval or the growth rate is not positive, or a
            squared noise level leaves the floating-point range.

    Equation:
        [EQ-AERO-CORR-001].

    References:
        [EQ-AERO-CORR-001], [REF-RENAULT-SCHEERES-2002].

    """
    time = _real(interval, name="interval")
    if time <= 0.0:
        raise ValueError("interval must be positive")
    u = _growth(growth_rate) * time
    fix, forcing, fixed = _levels(noise, growth_rate)
    try:
        growth = math.exp(u)
    except OverflowError:
        return math.inf
    lost = noise.execution_error * growth
    if lost >= 1.0:
        return math.inf
    # Divide by e^(2u) first, so a long interval does not overflow early.
    drift = -math.expm1(-2.0 * u)
    square = fix * (1.0 + math.exp(-2.0 * u)) + forcing * drift + fixed
    return growth * math.sqrt(square / ((1.0 - lost) * (1.0 + lost))) / time


@_equation("EQ-AERO-CORR-002")
@_source("REF-RENAULT-SCHEERES-2002", where="Optimal spacing", relation="background")
@_scientific_method(
    "uncertis.optimal_correction_interval",
    operation="orbit.station_keeping.optimal_interval",
)
def optimal_correction_interval(
    growth_rate: float, noise: CorrectionNoise
) -> CorrectionInterval:
    """Return the time between manoeuvres that costs least per unit time.

    The stationarity condition is
    ``u E (a + h^2 b) = (a E + b) (1 - h^2 E)`` with ``E = e^(2u)``. For
    ``h = 0`` it is ``u = 1 + (b / a) e^(-2u)``.

    Args:
        growth_rate: Rate ``L`` of the unstable direction, positive.
        noise: Noise levels along that direction.

    Returns:
        The best interval, its cost and the excess cost of the rule of one
        manoeuvre per e-folding time.

    Raises:
        ValueError: If the growth rate is not positive, or a squared noise
            level leaves the floating-point range.

    Equation:
        [EQ-AERO-CORR-002].

    References:
        [EQ-AERO-CORR-002], [REF-RENAULT-SCHEERES-2002].

    """
    rate = _growth(growth_rate)
    fix, forcing, fixed = _levels(noise, rate)
    beta = (fix - forcing) / (fix + forcing + fixed)
    error = noise.execution_error
    h2 = error * error
    # The end of the stable range, where ``h e^u = 1``.
    end = -math.log(error) if error > 0.0 else math.inf

    def slope(u: float) -> float:
        """Return the stationarity residual divided by ``a e^(2u)``.

        References:
            [EQ-AERO-CORR-002].

        """
        decay = math.exp(-2.0 * u)
        kept = -math.expm1(2.0 * (u - end))
        return u * (1.0 + h2 * beta) - (1.0 + beta * decay) * kept

    # The residual is negative before its only positive root and positive at
    # ``upper``: 1.2 e-foldings, or the end of the stable range if it is nearer.
    upper = min(1.2, end)
    lower = 0.5 * upper
    while slope(lower) >= 0.0:
        lower *= 0.5
    efolds = brent_root(slope, lower, upper, tolerance=1e-14 * upper).root
    best = efolds / rate
    cost = correction_rate(best, rate, noise)
    return CorrectionInterval(
        interval=best,
        efolds=efolds,
        rate=cost,
        one_efold_excess=correction_rate(1.0 / rate, rate, noise) / cost - 1.0,
    )


@_equation("EQ-AERO-CORR-003")
@_scientific_method(
    "uncertis.filtered_orbit_correction_rate",
    operation="orbit.station_keeping.filtered_cost_rate",
)
def filtered_correction_rate(
    interval: float, growth_rate: float, navigation_std: float
) -> float:
    """Return the correction per unit time when a filter combines all fixes.

    One independent fix of standard deviation ``s`` arrives at each
    manoeuvre, the filter is optimal and in steady state, and there is no
    other noise. The root-mean-square correction is ``2 s sinh(L T)``.

    Args:
        interval: Time ``T`` between manoeuvres, positive.
        growth_rate: Rate ``L`` of the unstable direction, positive.
        navigation_std: Standard deviation ``s`` of one fix, non-negative.

    Returns:
        ``2 s sinh(L T) / T``. It increases with ``T`` and is never below
        ``2 s L``, so in this model a shorter interval is always better. It is
        ``math.inf`` when the hyperbolic sine exceeds the floating-point range.

    Raises:
        ValueError: If the interval or the growth rate is not positive or the
            standard deviation is negative.

    Equation:
        [EQ-AERO-CORR-003].

    References:
        [EQ-AERO-CORR-003].

    """
    time = _real(interval, name="interval")
    if time <= 0.0:
        raise ValueError("interval must be positive")
    sigma = _real(navigation_std, name="navigation_std")
    if sigma < 0.0:
        raise ValueError("navigation_std must be non-negative")
    u = _growth(growth_rate) * time
    if sigma == 0.0:
        return 0.0
    try:
        return 2.0 * sigma * math.sinh(u) / time
    except OverflowError:
        return math.inf
