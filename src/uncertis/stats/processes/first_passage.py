"""When a process first reaches a limit that may move.

A crack grows, a gyro drifts, a tank fills: the question is when the limit is first
reached. For Brownian motion with drift and for processes that return to a level the
density of this time solves a Volterra equation, also for a limit that changes with
time.

References:
    [REF-BUONOCORE-NOBILE-RICCIARDI-1987].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, finite_real, positive_real
from uncertis.numerics.autodiff.forward import derivative
from uncertis.numerics.integral_equations import SampledSolution, solve_volterra
from uncertis.numerics.quadrature.gauss import power_gauss_rule
from uncertis.stats.processes.continuous import BrownianMotion, OrnsteinUhlenbeck

Boundary = Callable[[Any], Any] | float

_ROOT = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class FirstPassage:
    """The law of the time at which a limit is first reached.

    Args:
        horizon: The density is known up to this time.
        error: Estimate of the largest error of the density, from two resolutions.
        probability: Probability that the limit is reached up to the horizon.

    References:
        [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

    """

    horizon: float
    error: float
    probability: float
    _solution: SampledSolution = field(repr=False, compare=False)
    _envelope: Callable[[float], float] = field(repr=False, compare=False)

    @_equation("EQ-PROC-PASSAGE-001")
    def density(self, time: float) -> float:
        """Return the density at a time up to the horizon.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        t = finite_real(time, "time")
        return max(self._value(t), 0.0) if t > 0.0 else 0.0

    @_equation("EQ-PROC-PASSAGE-001")
    def quantile(self, probability: float) -> float:
        """Return the time up to which the limit is reached with a probability.

        Raises:
            ValueError: If the probability is not positive, or not reached before the
                horizon.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        p = finite_real(probability, "probability")
        if not 0.0 < p <= self.probability:
            raise ValueError("the probability is not reached before the horizon")
        low, high = 0.0, self.horizon
        while high - low > 1e-13 * self.horizon:
            middle = 0.5 * (low + high)
            if self.cdf(middle) < p:
                low = middle
            else:
                high = middle
        return high

    @_equation("EQ-PROC-PASSAGE-001")
    def _value(self, t: float) -> float:
        """Return the smooth factor times the envelope.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        return self._solution(t) * self._envelope(t)

    @_equation("EQ-PROC-PASSAGE-001")
    def cdf(self, time: float) -> float:
        """Return the probability that the limit is reached up to a time.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        t = finite_real(time, "time")
        if t <= 0.0:
            return 0.0
        return min(max(_integral(self._value, t), 0.0), 1.0)


@_equation("EQ-PROC-PASSAGE-001")
@_source("REF-BUONOCORE-NOBILE-RICCIARDI-1987", where=None, relation="background")
def first_passage(
    process: BrownianMotion | OrnsteinUhlenbeck,
    boundary: Boundary,
    initial: float,
    horizon: float,
    *,
    nodes: int = 60,
) -> FirstPassage:
    """Return the law of the time at which a process first reaches a limit.

    Args:
        process: Brownian motion with drift or an Ornstein-Uhlenbeck process.
        boundary: The limit, a number or a smooth function of time written with
            operators and ``admath``.
        initial: Value of the process at time zero, above or below the limit.
        horizon: Largest time of interest. Much longer times than the usual time of the
            passage need more nodes.
        nodes: Number of nodes for the density. Its error is estimated with two thirds
            of them.

    Raises:
        ValueError: If the process starts on the limit or a setting is out of range.

    References:
        [EQ-PROC-PASSAGE-001], [REF-BUONOCORE-NOBILE-RICCIARDI-1987]. No other equation
        is evaluated.

    """
    start, end = finite_real(initial, "initial"), positive_real(horizon, "horizon")

    @_equation("EQ-PROC-PASSAGE-001")
    def limit(t: Any) -> Any:
        """Return the limit at a time.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        return boundary(t) if callable(boundary) else 0.0 * t + float(boundary)

    first = finite_real(float(limit(0.0)), "the boundary")
    side = 1.0 if start < first else -1.0
    if start == first:
        raise ValueError("the process starts on the limit")
    places: dict[float, tuple[float, float]] = {}

    @_equation("EQ-PROC-PASSAGE-001")
    def line(t: float) -> tuple[float, float]:
        """Return the limit and its rate of change.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        found = places.get(t)
        if found is None:
            found = places[t] = float(limit(t)), derivative(limit, t)
            finite_entries(found, "the boundary and its slope")
        return found

    @_equation("EQ-PROC-PASSAGE-001")
    def distance(t: float, y: float, lag: float) -> tuple[float, float]:
        """Return the limit minus the mean, for a start at ``y``, and the deviation.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        level = line(t)[0]
        if isinstance(process, BrownianMotion):
            spread = process.volatility * math.sqrt(lag)
            return level - y - process.drift * lag, spread
        k, sigma = process.reversion, process.volatility
        spread = sigma * math.sqrt(-math.expm1(-2.0 * k * lag) / (2.0 * k))
        return level - y - (y - process.level) * math.expm1(-k * lag), spread

    @_equation("EQ-PROC-PASSAGE-001")
    def push(t: float, y: float, lag: float) -> tuple[float, float]:
        """Return the source for a process that was at ``y`` a time ``lag`` ago.

        This is ``d/dt F + k f`` for the distribution function ``F`` and the density
        ``f`` of the process at the limit, as a factor and ``z^2/2`` in
        ``factor exp(-z^2/2)``. ``k`` is half of the drift relative to the limit; with
        it the source vanishes when ``y`` lies on the limit and ``lag`` goes to zero.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        level, rate = line(t)
        gap, spread = distance(t, y, lag)
        z = gap / spread
        if isinstance(process, BrownianMotion):
            factor = 0.5 * (rate - (level - y) / lag)
        else:
            k = process.reversion
            fall = math.exp(-k * lag)
            moved = rate + k * (y - process.level) * fall
            turn = 0.5 * gap * (process.volatility * fall / spread) ** 2
            factor = moved - turn + 0.5 * (k * (process.level - level) - rate)
        return factor / (_ROOT * spread), 0.5 * z * z

    @_equation("EQ-PROC-PASSAGE-001")
    def outer(t: float) -> tuple[float, float]:
        """Return the envelope ``factor exp(-power)`` of the density.

        For short times the density is ``exp(-c/t)`` times a power of the time. Only the
        quotient of the density and the envelope is computed.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        gap, spread = distance(t, start, t)
        return 1.0 / (_ROOT * spread * t), 0.5 * (gap / spread) ** 2

    @_equation("EQ-PROC-PASSAGE-001")
    def kernel(t: float, s: float) -> float:
        """Return the kernel for the quotient without the root of the time between.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        if not 0.0 < s < t:
            return 0.0
        (factor, power), (first, low) = push(t, line(s)[0], t - s), outer(s)
        last, high = outer(t)
        exponent = high - low - power
        if exponent < -700.0:
            return 0.0
        return (
            2.0 * side * factor * first / last * math.exp(exponent) / math.sqrt(t - s)
        )

    @_equation("EQ-PROC-PASSAGE-001")
    def source(t: float) -> float:
        """Return the density of paths at the limit, divided by the envelope.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        t = max(t, 1e-12 * end)
        return -2.0 * side * push(t, start, t)[0] / outer(t)[0]

    @_equation("EQ-PROC-PASSAGE-001")
    def envelope(t: float) -> float:
        """Return the envelope of the density.

        References:
            [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

        """
        factor, power = outer(t)
        return factor * math.exp(-min(power, 745.0))

    solution = solve_volterra(
        kernel, source, (0.0, end), power=0.5, grading=2, nodes=nodes
    )
    top = max(envelope(end * ((k + 1) / 200) ** 3) for k in range(200))
    found = FirstPassage(end, solution.error * top, 0.0, solution, envelope)
    return replace(found, probability=found.cdf(end))


@_equation("EQ-PROC-PASSAGE-001")
def _integral(value: Callable[[float], float], end: float) -> float:
    """Return the integral of the density up to a time.

    References:
        [EQ-PROC-PASSAGE-001]. No other equation is evaluated.

    """
    nodes, weights = power_gauss_rule(100)
    return math.fsum(
        w * 3.0 * z * z * end * value(end * z**3)
        for z, w in zip(nodes, weights, strict=True)
    )
