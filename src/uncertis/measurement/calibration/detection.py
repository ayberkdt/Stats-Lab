"""Detection decisions and confidence sets for a ratio.

A detection decision compares a net signal with a critical value chosen for
a false-positive probability ``alpha``; the minimum detectable value is the
true value detected with probability ``1 - beta`` [EQ-MEAS-DET-001]. With a
Poisson background the critical count is the smallest ``c`` whose upper tail
does not exceed ``alpha``, and its actual false-positive probability is
reported because a discrete law cannot hit ``alpha`` exactly
[EQ-MEAS-DET-002]; the normal approximation is shown beside it, since at
small background means it exceeds ``alpha``.

A calibration inverts a ratio, and a ratio's confidence set need not be an
interval. :func:`fieller_set` returns the exact shape of the set
``{x : (num - x den)^2 <= t^2 (v11 - 2 x v12 + x^2 v22)}`` -- a bounded
interval, one ray, two rays or the whole line [EQ-MEAS-DET-003] -- and never
truncates it to finite limits.

References:
    [REF-CURRIE-1968], [REF-FIELLER-1954].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability

_STANDARD = NormalDist()


@dataclass(frozen=True)
class NormalDetectionLimits:
    """Critical value and minimum detectable value for a known blank SD.

    Args:
        critical_signal: Net signal ``y_C = z_(1-alpha) s0`` above which a
            detection is declared.
        detectable_signal: Net signal ``y_D = (z_(1-alpha) + z_(1-beta)) s0``
            detected with probability ``1 - beta``.
        critical_value: ``y_C / slope`` in measurand units.
        minimum_detectable_value: ``y_D / slope`` in measurand units.
        alpha: False-positive probability.
        beta: False-negative probability at the minimum detectable value.

    References:
        [EQ-MEAS-DET-001], [REF-CURRIE-1968].

    """

    critical_signal: float
    detectable_signal: float
    critical_value: float
    minimum_detectable_value: float
    alpha: float
    beta: float


@_equation("EQ-MEAS-DET-001")
@_source("REF-CURRIE-1968", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_detection_limits",
    operation="measurement.detection.critical_and_minimum_detectable_values",
)
def normal_detection_limits(
    blank_sd: float, slope: float, *, alpha: float = 0.05, beta: float = 0.05
) -> NormalDetectionLimits:
    """Return the critical and minimum detectable values for a normal net signal.

    The net signal is normal with known standard deviation ``s0`` at zero
    and at the detection limit (homoscedastic case) [EQ-MEAS-DET-001].

    Args:
        blank_sd: Positive standard deviation ``s0`` of the net signal.
        slope: Positive calibration slope converting signal to measurand.
        alpha: False-positive probability in ``(0, 0.5)``.
        beta: False-negative probability in ``(0, 0.5)``.

    Returns:
        The limits in signal and in measurand units.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-DET-001], [REF-CURRIE-1968].

    """
    s0 = require_finite_real(blank_sd, name="blank_sd")
    b = require_finite_real(slope, name="slope")
    a = require_probability(alpha, name="alpha")
    bt = require_probability(beta, name="beta")
    if s0 <= 0.0 or b <= 0.0:
        raise ValueError("blank_sd and slope must be positive")
    if not (0.0 < a < 0.5 and 0.0 < bt < 0.5):
        raise ValueError("alpha and beta must lie in (0, 0.5)")
    yc = _STANDARD.inv_cdf(1.0 - a) * s0
    yd = yc + _STANDARD.inv_cdf(1.0 - bt) * s0
    return NormalDetectionLimits(yc, yd, yc / b, yd / b, a, bt)


@_equation("EQ-MEAS-DET-002")
@_source("REF-CURRIE-1968", where=None, relation="background")
def _poisson_upper_tail(mean: float, c: int) -> float:
    """Return ``P(N > c)`` for ``N ~ Poisson(mean)``.

    Below the mean the lower part is summed and subtracted; at or above it
    the upper terms are summed directly from ``exp(k log(mean) - mean -
    log k!)``, so small tail probabilities keep their relative accuracy.

    Args:
        mean: Positive mean.
        c: Non-negative count.

    Returns:
        The upper-tail probability.

    References:
        [EQ-MEAS-DET-002], [REF-CURRIE-1968].

    """
    if c < mean:
        term = math.exp(-mean)
        total = term
        for k in range(1, c + 1):
            term *= mean / k
            total += term
        return max(0.0, 1.0 - total)
    k = c + 1
    term = math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))
    total = 0.0
    while term > 1e-17 * total or total == 0.0:
        total += term
        k += 1
        term *= mean / k
        if term == 0.0:
            break
    return total


@dataclass(frozen=True)
class PoissonCriticalCount:
    """Exact and approximate critical counts for a known Poisson background.

    Args:
        critical_count: Smallest ``c`` with ``P(N > c) <= alpha``; detect
            when ``N > c``.
        false_positive: ``P(N > c)`` actually achieved.
        normal_threshold: ``mu + z_(1-alpha) sqrt(mu)``.
        normal_rule_false_positive: ``P(N > floor(normal_threshold))``,
            which can exceed ``alpha``.
        alpha: Requested false-positive probability.

    References:
        [EQ-MEAS-DET-002], [REF-CURRIE-1968].

    """

    critical_count: int
    false_positive: float
    normal_threshold: float
    normal_rule_false_positive: float
    alpha: float


@_equation("EQ-MEAS-DET-002")
@_source("REF-CURRIE-1968", where=None, relation="background")
@_scientific_method(
    "uncertis.poisson_critical_count", operation="measurement.detection.critical_value"
)
def poisson_critical_count(
    background_mean: float, alpha: float = 0.05
) -> PoissonCriticalCount:
    """Return the exact critical count for a known Poisson background mean.

    Args:
        background_mean: Positive expected background count.
        alpha: False-positive probability in ``(0, 1)``.

    Returns:
        The exact rule, its achieved false-positive probability and the
        normal-approximation rule with its own achieved probability.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-DET-002], [REF-CURRIE-1968].

    """
    mu = require_finite_real(background_mean, name="background_mean")
    a = require_probability(alpha, name="alpha")
    if mu <= 0.0:
        raise ValueError("background_mean must be positive")
    if not 0.0 < a < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    c = 0
    while _poisson_upper_tail(mu, c) > a:
        c += 1
    threshold = mu + _STANDARD.inv_cdf(1.0 - a) * math.sqrt(mu)
    normal_c = max(math.floor(threshold), 0)
    return PoissonCriticalCount(
        c, _poisson_upper_tail(mu, c), threshold, _poisson_upper_tail(mu, normal_c), a
    )


@dataclass(frozen=True)
class FiellerSet:
    """Exact confidence set for a ratio ``num / den``.

    Args:
        shape: ``"bounded"``, ``"single_ray"``, ``"two_rays"`` or
            ``"whole_line"``.
        estimate: ``num / den``.
        bounds: For ``bounded``, ``(low, high)``; for ``two_rays``,
            ``(r1, r2)`` with the set ``(-inf, r1] U [r2, inf)``; for
            ``single_ray``, ``(root,)``; for ``whole_line``, ``()``.
        ray_direction: For ``single_ray``, ``+1`` if the set is
            ``[root, inf)`` and ``-1`` if ``(-inf, root]``; otherwise 0.
        leading_coefficient: ``A = den^2 - t^2 v22``.

    References:
        [EQ-MEAS-DET-003], [REF-FIELLER-1954].

    """

    shape: str
    estimate: float
    bounds: tuple[float, ...]
    ray_direction: int
    leading_coefficient: float

    @property
    @_source("REF-FIELLER-1954", where=None, relation="background")
    def bounded(self) -> bool:
        """Return whether the set is a finite interval.

        References:
            [REF-FIELLER-1954]. No mathematical equation is evaluated.

        """
        return self.shape == "bounded"

    @_equation("EQ-MEAS-DET-003")
    @_source("REF-FIELLER-1954", where=None, relation="background")
    def contains(self, x: float) -> bool:
        """Return whether ``x`` belongs to the set.

        Args:
            x: Candidate value of the ratio.

        Returns:
            Membership.

        References:
            [EQ-MEAS-DET-003], [REF-FIELLER-1954].

        """
        v = require_finite_real(x, name="x")
        if self.shape == "whole_line":
            return True
        if self.shape == "bounded":
            return self.bounds[0] <= v <= self.bounds[1]
        if self.shape == "two_rays":
            return v <= self.bounds[0] or v >= self.bounds[1]
        return v >= self.bounds[0] if self.ray_direction > 0 else v <= self.bounds[0]


@_equation("EQ-MEAS-DET-003")
@_source("REF-FIELLER-1954", where=None, relation="background")
@_scientific_method(
    "uncertis.fieller_set", operation="stats.inference.ratio_confidence_set"
)
def fieller_set(
    numerator: float,
    denominator: float,
    var_numerator: float,
    var_denominator: float,
    covariance: float,
    quantile: float,
) -> FiellerSet:
    """Return Fieller's confidence set for ``numerator / denominator``.

    The set solves ``A x^2 + B x + C <= 0`` with ``A = den^2 - t^2 v22``,
    ``B = -2 (num den - t^2 v12)`` and ``C = num^2 - t^2 v11``
    [EQ-MEAS-DET-003]. An unbounded set is a property of the problem when
    the denominator is not clearly away from zero, not a failure of the
    method.

    Args:
        numerator: Estimate of the numerator.
        denominator: Estimate of the denominator.
        var_numerator: Its non-negative variance ``v11``.
        var_denominator: Non-negative variance ``v22`` of the denominator.
        covariance: Their covariance ``v12``.
        quantile: Positive reference quantile ``t`` (normal or t).

    Returns:
        The set and its shape.

    Raises:
        ValueError: If the covariance matrix is not positive semidefinite
            or the quantile is not positive.

    References:
        [EQ-MEAS-DET-003], [REF-FIELLER-1954].

    """
    num = require_finite_real(numerator, name="numerator")
    den = require_finite_real(denominator, name="denominator")
    v11 = require_finite_real(var_numerator, name="var_numerator")
    v22 = require_finite_real(var_denominator, name="var_denominator")
    v12 = require_finite_real(covariance, name="covariance")
    t = require_finite_real(quantile, name="quantile")
    if v11 < 0.0 or v22 < 0.0 or v12 * v12 > v11 * v22 * (1.0 + 1e-12):
        raise ValueError("the covariance matrix must be positive semidefinite")
    if t <= 0.0:
        raise ValueError("quantile must be positive")
    if den == 0.0:
        raise ValueError("the denominator estimate is zero; the ratio is undefined")
    t2 = t * t
    a = den * den - t2 * v22
    b = -2.0 * (num * den - t2 * v12)
    c = num * num - t2 * v11
    estimate = num / den
    scale = max(den * den, t2 * v22)
    if abs(a) <= 1e-12 * scale:
        root = -c / b
        return FiellerSet("single_ray", estimate, (root,), 1 if b < 0.0 else -1, a)
    disc = b * b - 4.0 * a * c
    if a > 0.0:
        half = math.sqrt(max(disc, 0.0))
        roots = sorted(((-b - half) / (2.0 * a), (-b + half) / (2.0 * a)))
        return FiellerSet("bounded", estimate, (roots[0], roots[1]), 0, a)
    if disc > 0.0:
        half = math.sqrt(disc)
        roots = sorted(((-b - half) / (2.0 * a), (-b + half) / (2.0 * a)))
        return FiellerSet("two_rays", estimate, (roots[0], roots[1]), 0, a)
    return FiellerSet("whole_line", estimate, (), 0, a)
