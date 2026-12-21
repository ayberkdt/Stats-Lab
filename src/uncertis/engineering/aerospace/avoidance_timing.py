"""When to make a collision-avoidance manoeuvre.

Waiting for more tracking makes the prediction of a close approach better, but
the same displacement then costs more. Let ``t`` be the time left before the
closest approach. A small tangential manoeuvre ``dv`` moves the crossing by
about ``k t dv`` along the track, with ``k = 3`` in a nearly circular orbit. If
the miss distance required for a prediction made at ``t`` is ``D(t)`` and the
predicted miss distance is spread evenly on the scale of ``D``, the expected
manoeuvre is proportional to ``D(t)^2 / t`` [EQ-AERO-AVOID-001].

For a single decision the best time is the one where the required distance
grows like the square root of the time left, ``t D' / D = 1 / 2``. This holds
for every convex ``D`` and does not depend on the traffic density or on ``k``
[EQ-AERO-AVOID-002]. For the error model used here it is proved in Lean
(``best_time_margin`` in ``formal/StatsLabFormal/AvoidanceTiming.lean``).

:func:`avoidance_policy` treats repeated decisions, one after each new track. The
best rule has two thresholds at each time: act when the predicted miss
distance is between them, and then only as far as the upper one. Close to a
predicted direct hit it is better to wait early on, because the side on which
to pass is still open [EQ-AERO-AVOID-003].

The two rules do not promise the same. After a single decision later
predictions are ignored. The repeated rule answers each of them up to the last
time, which often costs less but can cost more.

Without a margin and for a body much smaller than the prediction error, a
single decision leaves the same fraction of the collision probability at every
time (:func:`avoidance_residual_risk`). The best time needs only the way the
error grows, but this fraction depends on the law of the error: with the heavy
tails found in real conjunction messages, three sigmas leave far more than the
normal law says [EQ-AERO-AVOID-004]. Costs at different times are then compared
at equal risk. The two rules are not at equal risk for equal ``sigmas``;
``benchmarks/avoidance_policies.py`` tunes them to the same risk.

Assumptions and validity.
    A single decision restores the full required distance if it is missing.
    New predictions differ from old ones by Gaussian steps whose variances add
    up to the error given. The miss distance is measured along the track. The linear
    displacement needs some revolutions: after ``N`` of them the periodic term
    changes it by at most ``0.22 / N`` of its size. Execution error, the return to the
    original orbit and other conjunctions are left out.

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-AVOID-001], [EQ-AERO-AVOID-002], [EQ-AERO-AVOID-003],
    [EQ-AERO-AVOID-004], [REF-FERRARA-ETAL-2025].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.numerics.optimize.root_finding import brent_root
from uncertis.stats.distributions import Normal, StudentT

__all__ = [
    "AvoidanceDecision",
    "AvoidancePolicy",
    "PredictionError",
    "avoidance_correction",
    "avoidance_decision_time",
    "avoidance_policy",
    "avoidance_residual_risk",
]


@dataclass(frozen=True, slots=True)
class PredictionError:
    """Growth of the miss-distance error with the time left ``t``.

    The variance is ``fixed_std^2 + (drift_rate t)^2 + forcing t^exponent``.

    Attributes:
        fixed_std: Standard deviation that remains when ``t`` is small.
        drift_rate: Standard deviation gained per unit time from the error of
            the orbital period.
        forcing: Factor of the faster growth, from drag for example.
        exponent: Integer exponent of that growth, at least two. White noise
            in the along-track acceleration gives three, a constant unknown
            acceleration gives four.

    References:
        [EQ-AERO-AVOID-001].

    """

    fixed_std: float
    drift_rate: float
    forcing: float = 0.0
    exponent: int = 3

    @_equation("EQ-AERO-AVOID-001")
    def __post_init__(self) -> None:
        """Validate the four numbers.

        References:
            [EQ-AERO-AVOID-001]. No equation is evaluated.

        """
        for name in ("fixed_std", "drift_rate", "forcing"):
            if _real(getattr(self, name), name=name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if isinstance(self.exponent, bool) or not isinstance(self.exponent, int):
            raise TypeError("exponent must be an integer")
        if not 2 <= self.exponent <= 16:
            raise ValueError("exponent must be between 2 and 16")
        if self.drift_rate == 0.0 and self.forcing == 0.0:
            raise ValueError("the prediction error must grow with the time left")

    @_equation("EQ-AERO-AVOID-001")
    def std(self, time_left: float) -> float:
        """Return the standard deviation for a prediction made at ``time_left``.

        Raises:
            ValueError: If the time is not positive or the result exceeds the
                floating-point range.

        References:
            [EQ-AERO-AVOID-001].

        """
        t = _level(time_left, name="time_left")
        try:
            forced = math.sqrt(self.forcing) * t ** (0.5 * self.exponent)
        except OverflowError:
            forced = math.inf
        result = math.hypot(self.fixed_std, self.drift_rate * t, forced)
        if not math.isfinite(result):
            raise ValueError("the prediction error exceeds the floating-point range")
        return result


@dataclass(frozen=True, slots=True)
class AvoidanceDecision:
    """The best single decision.

    Attributes:
        time_left: Time before closest approach at which to decide.
        required_distance: Miss distance to restore at that time.
        correction: Expected manoeuvre per unit density of the predicted miss
            distance.

    References:
        [EQ-AERO-AVOID-002].

    """

    time_left: float
    required_distance: float
    correction: float


@dataclass(frozen=True, slots=True)
class AvoidancePolicy:
    """Thresholds for repeated decisions.

    At ``times[i]`` a manoeuvre is made when the size of the predicted miss
    distance is at least ``lower[i]`` and below ``upper[i]``. It moves the
    prediction outward to ``upper[i]``.

    Attributes:
        times: Times left at the decisions, from the earliest to the last.
        lower: Lower thresholds. Below them it is better to wait.
        upper: Upper thresholds; equal to the lower one where no manoeuvre is
            made. The last one is the required distance at the last time.
        correction: Expected total manoeuvre per unit density of the miss
            distance predicted at the first time.

    References:
        [EQ-AERO-AVOID-003].

    """

    times: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    correction: float


@_equation("EQ-AERO-AVOID-001")
def _level(value: float, *, name: str) -> float:
    """Return a positive number.

    References:
        [EQ-AERO-AVOID-001]. No equation is evaluated.

    """
    number = _real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


@_equation("EQ-AERO-AVOID-001")
def _margin(value: float) -> float:
    """Return a non-negative fixed distance.

    References:
        [EQ-AERO-AVOID-001]. No equation is evaluated.

    """
    number = _real(value, name="margin")
    if number < 0.0:
        raise ValueError("margin must be non-negative")
    return number


@_equation("EQ-AERO-AVOID-001")
@_source("REF-FERRARA-ETAL-2025", where="Section 1", relation="background")
@_scientific_method(
    "uncertis.avoidance_correction",
    operation="orbit.collision_avoidance.expected_correction",
)
def avoidance_correction(
    time_left: float,
    error: PredictionError,
    sigmas: float,
    margin: float = 0.0,
    *,
    displacement_rate: float = 3.0,
) -> float:
    """Return the expected manoeuvre for one decision at a given time.

    Args:
        time_left: Time before closest approach, positive.
        error: Growth of the prediction error.
        sigmas: Number of standard deviations to keep, positive.
        margin: Fixed distance added to them, such as the size of the bodies.
        displacement_rate: Displacement at the crossing per unit manoeuvre and
            time left.

    Returns:
        ``D^2 / (k t)`` with ``D = sigmas * std + margin``. Multiply by the
        probability density of the predicted miss distance near zero to get
        the expected velocity change of an encounter.

    Raises:
        ValueError: If a positive argument is not positive or the margin is
            negative.

    Equation:
        [EQ-AERO-AVOID-001].

    References:
        [EQ-AERO-AVOID-001], [REF-FERRARA-ETAL-2025].

    """
    t = _level(time_left, name="time_left")
    rate = _level(displacement_rate, name="displacement_rate")
    distance = _level(sigmas, name="sigmas") * error.std(t) + _margin(margin)
    return distance * (distance / t) / rate


@_equation("EQ-AERO-AVOID-002")
@_source("REF-FERRARA-ETAL-2025", where="Section 1", relation="background")
@_scientific_method(
    "uncertis.avoidance_decision_time",
    operation="orbit.collision_avoidance.decision_time",
)
def avoidance_decision_time(
    error: PredictionError,
    sigmas: float,
    margin: float = 0.0,
    *,
    displacement_rate: float = 3.0,
) -> AvoidanceDecision:
    """Return the time left at which a single decision costs least.

    The condition ``t D' / D = 1 / 2`` reads
    ``n (b^2 t^2 + (m - 1) c t^m - a^2) = R std(t)`` for ``n`` sigmas, the margin
    ``R`` and the error levels ``a``, ``b``, ``c``, ``m``.

    Args:
        error: Growth of the prediction error.
        sigmas: Number of standard deviations to keep, positive.
        margin: Fixed distance added to them.
        displacement_rate: Displacement at the crossing per unit manoeuvre and
            time left. It scales the cost and does not move the best time.

    Returns:
        The best time, the distance required then and the expected manoeuvre.
        Without a margin and with drift alone the time is
        ``fixed_std / drift_rate``.

    Raises:
        ValueError: If an argument is out of range, the best time exceeds the
            floating-point range, or both the fixed error and the margin are
            zero: the latest time is then the best.

    Equation:
        [EQ-AERO-AVOID-002].

    References:
        [EQ-AERO-AVOID-002], [REF-FERRARA-ETAL-2025].

    """
    n = _level(sigmas, name="sigmas")
    extra = _margin(margin) / n
    a, m = error.fixed_std, error.exponent
    size = a + extra
    if size == 0.0:
        raise ValueError("a fixed error or a margin is needed for a best time")

    # Logarithms of the times at which each growing part equals the fixed distance.
    drift_time = forced_time = math.inf
    if error.drift_rate > 0.0:
        drift_time = math.log(size) - math.log(error.drift_rate)
    if error.forcing > 0.0:
        forced_time = (2.0 * math.log(size) - math.log(error.forcing)) / m

    def excess(log_time: float) -> float:
        """Return ``2 t D' - D`` in units of the fixed distance.

        References:
            [EQ-AERO-AVOID-002].

        """
        fixed = a / size
        drift = math.exp(log_time - drift_time)
        forced = math.exp(0.5 * m * (log_time - forced_time))
        std = math.hypot(fixed, drift, forced)
        grown = drift * drift + (m - 1) * forced * forced - fixed * fixed
        return grown / std - extra / size

    first = min(drift_time, forced_time)
    upper, lower = first + 1.0, first - 1.0
    while excess(lower) >= 0.0:
        lower -= 1.0
    root = brent_root(excess, lower, upper, tolerance=1e-14).root
    if not -700.0 < root < 700.0:
        raise ValueError("the best time exceeds the floating-point range")
    best = math.exp(root)
    return AvoidanceDecision(
        time_left=best,
        required_distance=n * error.std(best) + n * extra,
        correction=avoidance_correction(
            best, error, n, margin, displacement_rate=displacement_rate
        ),
    )


@_equation("EQ-AERO-AVOID-003")
def _smoothed(
    cost: list[float], step: float, spread: float, stride: int, size: int
) -> list[float]:
    """Average a cost over the next Gaussian change of the prediction.

    The cost is even, linear between grid points and zero beyond the last one.
    Its average is exact: a kink at distance ``y`` contributes its change of
    slope times ``E max(x + e - y, 0)``.

    Args:
        cost: Cost at the multiples of ``step``.
        step: Grid step of ``cost``.
        spread: Standard deviation of the change.
        stride: New grid step in units of ``step``.
        size: Number of steps of the new grid.

    Returns:
        The averages at the multiples of ``stride * step``.

    References:
        [EQ-AERO-AVOID-003].

    """
    last = len(cost) - 1
    if spread <= 1e-9 * step:
        return [
            cost[stride * i] if stride * i <= last else 0.0 for i in range(size + 1)
        ]
    ratio = step / spread
    # Weights of the linear interpolant by distance; zero beyond nine deviations.
    window = min(int(9.0 / ratio) + 2, stride * size + last)

    def ramp(k: int) -> float:
        """Return ``E max(k ratio + Z, 0)`` for a standard normal ``Z``.

        References:
            [EQ-AERO-AVOID-003].

        """
        u = k * ratio
        density = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
        return 0.5 * u * math.erfc(-u / math.sqrt(2.0)) + density

    ramps = [ramp(-k) for k in range(-1, window + 2)]
    half = [
        max(ramps[k] - 2.0 * ramps[k + 1] + ramps[k + 2], 0.0) / ratio
        for k in range(window + 1)
    ]
    weights = half[:0:-1] + half
    values = cost[:0:-1] + cost
    result = []
    for i in range(size + 1):
        # Index in ``values`` that meets the first weight.
        shift = last + stride * i - window
        start = max(shift, 0)
        stop = min(shift + len(weights), len(values))
        result.append(
            sum(map(mul, weights[start - shift : stop - shift], values[start:stop]))
            if stop > start
            else 0.0
        )
    return result


@_equation("EQ-AERO-AVOID-003")
@_source("REF-FERRARA-ETAL-2025", where="Section 1", relation="background")
@_scientific_method(
    "uncertis.avoidance_policy", operation="orbit.collision_avoidance.policy"
)
def avoidance_policy(
    times: Sequence[float],
    error: PredictionError,
    sigmas: float,
    margin: float = 0.0,
    *,
    displacement_rate: float = 3.0,
    grid: int = 400,
) -> AvoidancePolicy:
    """Return the cheapest rule for decisions repeated at given times.

    Dynamic programming backwards from the last time, where the required
    distance must be restored in full. The expected cost is kept on a grid of
    miss distances, interpolated linearly and averaged exactly over the Gaussian
    change of the prediction, so sparse and dense times are treated alike.

    Args:
        times: Times left at which a new prediction and a decision are made,
            strictly decreasing and positive.
        error: Growth of the prediction error.
        sigmas: Number of standard deviations to keep at the last time.
        margin: Fixed distance added to them.
        displacement_rate: Displacement at the crossing per unit manoeuvre and
            time left.
        grid: Least number of grid steps for the miss distance, at least 50. The
            thresholds are multiples of the step. The work grows with its
            square.

    Returns:
        The thresholds and the expected total manoeuvre, in the unit of
        :func:`avoidance_correction`. It is the least cost among rules that
        restore the required distance at the last time. It can exceed the cost
        of one early decision, which leaves later predictions unanswered.

    Raises:
        ValueError: If the times do not decrease, a positive argument is not
            positive or the grid is too small.
        TypeError: If the grid is not an integer.

    Equation:
        [EQ-AERO-AVOID-003].

    References:
        [EQ-AERO-AVOID-003], [REF-FERRARA-ETAL-2025].

    """
    left = tuple(_level(t, name="times") for t in times)
    if not left or any(b >= a for a, b in zip(left, left[1:], strict=False)):
        raise ValueError("times must be a strictly decreasing sequence")
    if isinstance(grid, bool) or not isinstance(grid, int):
        raise TypeError("grid must be an integer")
    if grid < 50:
        raise ValueError("grid must be at least 50")
    rate = _level(displacement_rate, name="displacement_rate")
    stds = [error.std(t) for t in left]
    needed = _level(sigmas, name="sigmas") * stds[-1] + _margin(margin)

    # ``cost[i]`` is the expected remaining manoeuvre, times ``k``, at ``i step``.
    step = needed / grid
    cost = [(needed - i * step) / left[-1] for i in range(grid)] + [0.0]
    lower, upper = [0.0], [needed]
    for j in range(len(left) - 2, -1, -1):
        spread = math.sqrt((stds[j] - stds[j + 1]) * (stds[j] + stds[j + 1]))
        ahead = math.sqrt((stds[j] - stds[-1]) * (stds[j] + stds[-1]))
        # Beyond six standard deviations the last test fails with chance 2e-9.
        reach = needed + 6.0 * ahead
        stride = max(1, int(reach / (grid * step)))
        size = math.ceil(reach / (stride * step))
        cost = _smoothed(cost, step, spread, stride, size)
        step *= stride
        # A manoeuvre moves outward at the price ``1 / t`` per unit distance.
        price = step / left[j]
        tie = 1e-12 * cost[0]
        acting = []
        for i in range(size - 1, -1, -1):
            if cost[i + 1] + price < cost[i] - tie:
                cost[i] = cost[i + 1] + price
                acting.append(i)
        lower.append(acting[-1] * step if acting else 0.0)
        upper.append((acting[0] + 1) * step if acting else 0.0)
    total = step * (2.0 * math.fsum(cost) - cost[0] - cost[-1])
    return AvoidancePolicy(
        times=left,
        lower=tuple(reversed(lower)),
        upper=tuple(reversed(upper)),
        correction=total / rate,
    )


@_equation("EQ-AERO-AVOID-004")
@_scientific_method(
    "uncertis.avoidance_residual_risk",
    operation="orbit.collision_avoidance.residual_risk",
)
def avoidance_residual_risk(
    sigmas: float, *, freedom: float | None = None, scale: float = 1.0
) -> float:
    """Return the fraction of the collision probability left by one decision.

    The predicted miss distance is raised to ``n`` standard deviations if it is
    smaller. The true miss distance is spread evenly on the scale of the error,
    and the body is much smaller than it. The error of the prediction, divided
    by its reported standard deviation, follows a normal or a Student t law.

    Args:
        sigmas: Number ``n`` of reported standard deviations, positive.
        freedom: Degrees of freedom of the Student t law, positive; the normal
            law by default.
        scale: Scale of the law in reported standard deviations, positive. The
            Student t law of scale one has a larger or infinite variance.

    Returns:
        ``2 (n f(n) + 1 - F(n))`` with the density ``f`` and distribution
        function ``F`` of the scaled error, relative to the probability
        without a manoeuvre.

    Raises:
        ValueError: If an argument is not positive and finite.

    Equation:
        [EQ-AERO-AVOID-004].

    References:
        [EQ-AERO-AVOID-004].

    """
    size = _level(sigmas, name="sigmas") / _level(scale, name="scale")
    if not 0.0 < size < math.inf:
        raise ValueError("sigmas / scale exceeds the floating-point range")
    law = Normal() if freedom is None else StudentT(_level(freedom, name="freedom"))
    return 2.0 * (size * law.pdf(size) + law.sf(size))
