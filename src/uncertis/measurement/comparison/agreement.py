"""Agreement between two measurement methods.

Correlation is not agreement: two methods that differ by a constant are
perfectly correlated. The Bland-Altman analysis looks at the paired
differences directly, their mean (the bias), their spread (the limits of
agreement) and their trend with the level [EQ-MEAS-AGR-001]; Lin's
concordance correlation penalizes both scatter and bias [EQ-MEAS-AGR-002].

References:
    [REF-BLAND-ALTMAN-1986], [REF-LIN-1989], [REF-POSSOLO-2015, Example E31].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.stats.descriptive.descriptive import (
    _corrected_cross_sum,
    _refined_center,
    _scaled_deviations,
    _scaled_moments,
)
from uncertis.stats.distributions import StudentT

__all__ = [
    "BlandAltman",
    "bland_altman",
    "concordance_correlation",
    "pearson_correlation",
]


@_source("REF-BLAND-ALTMAN-1986", where=None, relation="background")
def _pairs(
    a: Sequence[float], b: Sequence[float], minimum: int
) -> tuple[list[float], list[float]]:
    """Validate two paired samples.

    Args:
        a: First method.
        b: Second method.
        minimum: Smallest acceptable number of pairs.

    Returns:
        The two samples as lists of floats.

    Raises:
        ValueError: If the lengths differ, are too short or a value is not
            finite.

    References:
        [REF-BLAND-ALTMAN-1986]. No mathematical equation is evaluated.

    """
    if len(a) != len(b):
        raise ValueError("the two methods need the same number of paired readings")
    if len(a) < minimum:
        raise ValueError(f"at least {minimum} pairs are required")
    xs = [require_finite_real(v, name="reading") for v in a]
    ys = [require_finite_real(v, name="reading") for v in b]
    return xs, ys


@_equation("EQ-MEAS-AGR-002")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
def _correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Pearson's correlation of two paired finite samples.

    Each sample is centred on its refined mean and its deviations are divided
    by a power of two near their largest magnitude before any product is
    formed, so the value does not depend on the scale or the origin of either
    sample, whatever their magnitude. The cross sum carries the usual
    correction for the rounding of the centres.

    Args:
        xs: First sample, at least two values.
        ys: Second sample, paired with ``xs``.

    Returns:
        The correlation, clipped to ``[-1, 1]``, or ``None`` if a sample is
        constant.

    References:
        [EQ-MEAS-AGR-002] (its denominator terms),
        [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    x_scaled, x_total, _ = _scaled_moments(tuple(xs))
    y_scaled, y_total, _ = _scaled_moments(tuple(ys))
    if x_total == 0.0 or y_total == 0.0:
        return None
    cross = _corrected_cross_sum(x_scaled, y_scaled)
    return max(-1.0, min(1.0, cross / (math.sqrt(x_total) * math.sqrt(y_total))))


@_equation("EQ-MEAS-AGR-001")
def _differences(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """Return the paired differences ``x - y``.

    Args:
        xs: First method.
        ys: Second method, paired with ``xs``.

    Returns:
        The differences, each finite.

    Raises:
        ValueError: If a difference overflows (readings of opposite sign and
            magnitude near the largest float).

    References:
        [EQ-MEAS-AGR-001]. No mathematical equation is evaluated beyond the
        difference.

    """
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    if not all(math.isfinite(v) for v in diffs):
        raise ValueError("a difference of paired readings is not representable")
    return diffs


@_equation("EQ-MEAS-AGR-001")
def _ldexp(value: float, exponent: int, what: str) -> float:
    """Return ``value * 2**exponent`` or refuse if it is not representable.

    Args:
        value: Finite float.
        exponent: Binary exponent.
        what: Name of the quantity, for the message.

    Returns:
        The scaled value (underflow gives zero or a subnormal as usual).

    Raises:
        ValueError: If the result overflows.

    References:
        [EQ-MEAS-AGR-001]. No mathematical equation is evaluated.

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        raise ValueError(f"{what} is not representable as a float") from None


@_equation("EQ-MEAS-AGR-002")
@_scientific_method(
    "uncertis.pearson_correlation", operation="stats.dependence.correlation_coefficient"
)
def pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Pearson's correlation of two paired samples.

    The value does not depend on a positive scale or on a shift of either
    sample, for samples of any magnitude.

    Args:
        a: First sample.
        b: Second sample, paired with ``a``.

    Returns:
        ``s_ab / (s_a s_b)``.

    Raises:
        ValueError: If a sample is constant.

    References:
        [EQ-MEAS-AGR-002] (its denominator terms).

    """
    xs, ys = _pairs(a, b, 2)
    value = _correlation(xs, ys)
    if value is None:
        raise ValueError("a constant sample has no correlation")
    return value


@_equation("EQ-MEAS-AGR-002")
@_source("REF-LIN-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.concordance_correlation",
    operation="measurement.comparison.concordance_coefficient",
)
def concordance_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Lin's concordance correlation coefficient (moment estimator).

    Args:
        a: First method.
        b: Second method, paired with ``a``.

    Returns:
        ``2 s_ab / (s_a^2 + s_b^2 + (mean_a - mean_b)^2)`` with divisor ``n``;
        1 only when every pair is equal. The deviations and the mean
        difference are formed first and scaled by one power of two, so the
        value does not depend on a common offset or a common unit of the
        readings, whatever their magnitude.

    Raises:
        ValueError: If both samples are constant and equal to each other, or
            a paired difference is not representable.

    References:
        [EQ-MEAS-AGR-002], [REF-LIN-1989].

    """
    xs, ys = _pairs(a, b, 2)
    n = len(xs)
    delta = _refined_center(tuple(_differences(xs, ys)))
    x_dev, x_total, kx = _scaled_moments(tuple(xs))
    y_dev, y_total, ky = _scaled_moments(tuple(ys))
    exponents = [k for k, total in ((kx, x_total), (ky, y_total)) if total > 0.0]
    if delta != 0.0:
        exponents.append(math.frexp(delta)[1])
    if not exponents:
        raise ValueError("both samples are the same constant; concordance is undefined")
    top = max(exponents)
    sxx = math.ldexp(x_total, 2 * (kx - top)) / n
    syy = math.ldexp(y_total, 2 * (ky - top)) / n
    sxy = math.ldexp(_corrected_cross_sum(x_dev, y_dev), kx + ky - 2 * top) / n
    shift = math.ldexp(delta, -top)
    value = 2.0 * sxy / (sxx + syy + shift * shift)
    return max(-1.0, min(1.0, value))


@dataclass(frozen=True)
class BlandAltman:
    """Bland-Altman analysis of paired differences ``d = a - b``.

    Args:
        n: Number of pairs.
        multiplier: Factor ``k`` of the limits ``mean(d) +- k sd(d)``.
        mean_difference: The bias ``mean(d)``.
        sd_difference: ``sd(d)`` with divisor ``n - 1``.
        limits: ``(mean(d) - k sd(d), mean(d) + k sd(d))``.
        bias_interval: Student-t interval for the mean difference at
            ``level``.
        level: Confidence level of ``bias_interval``.
        t_statistic: Paired t statistic ``mean(d) / (sd(d) / sqrt(n))``.
        p_value: Two-sided p-value of the paired t test.
        trend_intercept: ``alpha`` of the least-squares line
            ``d = alpha + beta (a + b) / 2``.
        trend_slope: ``beta``; non-zero means a proportional bias.
        trend_residual_sd: Residual standard deviation of that line
            (divisor ``n - 2``).
        trend_slope_se: Standard error of ``beta``.

    References:
        [EQ-MEAS-AGR-001], [REF-BLAND-ALTMAN-1986].

    """

    n: int
    multiplier: float
    mean_difference: float
    sd_difference: float
    limits: tuple[float, float]
    bias_interval: tuple[float, float]
    level: float
    t_statistic: float
    p_value: float
    trend_intercept: float
    trend_slope: float
    trend_residual_sd: float
    trend_slope_se: float

    @_equation("EQ-MEAS-AGR-001")
    @_source(
        "REF-POSSOLO-2015",
        where="Example E31",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (doi.org).",
    )
    def conversion(self) -> tuple[float, float, float]:
        """Solve the trend line for ``a`` as a function of ``b``.

        With ``d = a - b`` and ``A = (a + b) / 2``, the line
        ``d = alpha + beta A`` gives ``a = c0 + c1 b`` with
        ``c0 = alpha / (1 - beta / 2)`` and
        ``c1 = (1 + beta / 2) / (1 - beta / 2)``.

        Returns:
            ``(c0, c1, s)`` where ``s = trend_residual_sd / (1 - beta / 2)``
            is the residual standard deviation on the scale of ``a``.

        Raises:
            ValueError: If ``beta = 2``.

        References:
            [EQ-MEAS-AGR-001], [REF-POSSOLO-2015, Example E31].

        """
        scale = 1.0 - self.trend_slope / 2.0
        if scale == 0.0:
            raise ValueError("a trend slope of 2 has no conversion")
        return (
            self.trend_intercept / scale,
            (1.0 + self.trend_slope / 2.0) / scale,
            self.trend_residual_sd / scale,
        )


@_equation("EQ-MEAS-AGR-001")
@_source("REF-BLAND-ALTMAN-1986", where=None, relation="background")
@_scientific_method(
    "uncertis.bland_altman", operation="measurement.comparison.method_agreement"
)
def bland_altman(
    a: Sequence[float],
    b: Sequence[float],
    *,
    multiplier: float = 1.96,
    level: float = 0.95,
) -> BlandAltman:
    """Analyze the agreement of two methods measured on the same items.

    Args:
        a: Readings of the first method.
        b: Readings of the second method on the same items, in order.
        multiplier: Factor of the limits of agreement; 1.96 and 2 are both
            in use and the result records which one was taken.
        level: Confidence level of the interval for the bias.

    Returns:
        The bias, the limits, the paired t test and the trend of the
        difference with the level. The differences and the deviations of the
        levels are formed about refined means and scaled by powers of two, so
        every statistic except the intercept is unchanged by a common offset
        of both methods (the intercept moves by ``-beta`` times the offset),
        and the statistics follow a common unit exactly.

    Raises:
        ValueError: If fewer than three pairs are given, the multiplier is
            not positive, every level is equal so that the trend is
            undefined, a paired difference overflows, or the spread, the
            slope or the standard error of the slope is not representable
            as a float.

    References:
        [EQ-MEAS-AGR-001], [REF-BLAND-ALTMAN-1986].

    """
    xs, ys = _pairs(a, b, 3)
    k = require_finite_real(multiplier, name="multiplier")
    if k <= 0.0:
        raise ValueError("multiplier must be positive")
    conf = require_probability(level, name="level")
    n = len(xs)
    d = _differences(xs, ys)
    md = _refined_center(tuple(d))
    d_dev, d_total, d_exp = _scaled_moments(tuple(d))
    sd = _ldexp(math.sqrt(d_total / (n - 1)), d_exp, "the standard deviation")
    t_dist = StudentT(n - 1)
    half = float(t_dist.quantile(0.5 + conf / 2.0)) * sd / math.sqrt(n)
    if d_total > 0.0:
        t_stat = md / (sd / math.sqrt(n))
        p_value = 2.0 * float(t_dist.cdf(-abs(t_stat)))
    else:
        t_stat = 0.0 if md == 0.0 else math.copysign(math.inf, md)
        p_value = 1.0 if md == 0.0 else 0.0
    cx, cy = _refined_center(tuple(xs)), _refined_center(tuple(ys))
    level_dev = [0.5 * (x - cx) + 0.5 * (y - cy) for x, y in zip(xs, ys, strict=True)]
    level_centre = _refined_center(tuple(level_dev))
    ma = 0.5 * cx + 0.5 * cy + level_centre
    u_dev, u_exp = _scaled_deviations(tuple(level_dev), level_centre)
    saa = max(0.0, _corrected_cross_sum(u_dev, u_dev))
    if saa == 0.0:
        raise ValueError("every pair has the same level; the trend is undefined")
    slope = _corrected_cross_sum(u_dev, d_dev) / saa
    beta = _ldexp(slope, d_exp - u_exp, "the trend slope")
    alpha = md - beta * ma
    residual = [v - slope * u for u, v in zip(u_dev, d_dev, strict=True)]
    rss = max(0.0, _corrected_cross_sum(residual, residual))
    s_res = _ldexp(math.sqrt(rss / (n - 2)), d_exp, "the residual standard deviation")
    slope_se = _ldexp(
        math.sqrt(rss / (n - 2) / saa), d_exp - u_exp, "the standard error of the slope"
    )
    return BlandAltman(
        n=n,
        multiplier=k,
        mean_difference=md,
        sd_difference=sd,
        limits=(md - k * sd, md + k * sd),
        bias_interval=(md - half, md + half),
        level=conf,
        t_statistic=t_stat,
        p_value=p_value,
        trend_intercept=alpha,
        trend_slope=beta,
        trend_residual_sd=s_res,
        trend_slope_se=slope_se,
    )
