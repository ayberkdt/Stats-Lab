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

from uncertis.core import require_finite_real, require_probability
from uncertis.stats.descriptive.descriptive import (
    _corrected_cross_sum,
    _scaled_moments,
)
from uncertis.stats.distributions import StudentT

__all__ = [
    "BlandAltman",
    "bland_altman",
    "concordance_correlation",
    "pearson_correlation",
]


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


def concordance_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Lin's concordance correlation coefficient (moment estimator).

    Args:
        a: First method.
        b: Second method, paired with ``a``.

    Returns:
        ``2 s_ab / (s_a^2 + s_b^2 + (mean_a - mean_b)^2)`` with divisor ``n``;
        1 only when every pair is equal.

    Raises:
        ValueError: If both samples are constant and equal to each other.

    References:
        [EQ-MEAS-AGR-002], [REF-LIN-1989].

    """
    xs, ys = _pairs(a, b, 2)
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs) / n
    syy = math.fsum((y - my) ** 2 for y in ys) / n
    denominator = sxx + syy + (mx - my) ** 2
    if denominator == 0.0:
        raise ValueError("both samples are the same constant; concordance is undefined")
    return 2.0 * sxy / denominator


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
        difference with the level.

    Raises:
        ValueError: If fewer than three pairs are given, the multiplier is
            not positive, or every difference is equal and the trend is
            undefined because every level is equal.

    References:
        [EQ-MEAS-AGR-001], [REF-BLAND-ALTMAN-1986].

    """
    xs, ys = _pairs(a, b, 3)
    k = require_finite_real(multiplier, name="multiplier")
    if k <= 0.0:
        raise ValueError("multiplier must be positive")
    conf = require_probability(level, name="level")
    n = len(xs)
    d = [x - y for x, y in zip(xs, ys, strict=True)]
    level_mean = [(x + y) / 2.0 for x, y in zip(xs, ys, strict=True)]
    md = math.fsum(d) / n
    sd = math.sqrt(math.fsum((v - md) ** 2 for v in d) / (n - 1))
    t_dist = StudentT(n - 1)
    half = float(t_dist.quantile(0.5 + conf / 2.0)) * sd / math.sqrt(n)
    if sd > 0.0:
        t_stat = md / (sd / math.sqrt(n))
        p_value = 2.0 * float(t_dist.cdf(-abs(t_stat)))
    else:
        t_stat = 0.0 if md == 0.0 else math.copysign(math.inf, md)
        p_value = 1.0 if md == 0.0 else 0.0
    ma = math.fsum(level_mean) / n
    saa = math.fsum((v - ma) ** 2 for v in level_mean)
    if saa == 0.0:
        raise ValueError("every pair has the same level; the trend is undefined")
    beta = (
        math.fsum((u - ma) * (v - md) for u, v in zip(level_mean, d, strict=True)) / saa
    )
    alpha = md - beta * ma
    rss = math.fsum(
        (v - alpha - beta * u) ** 2 for u, v in zip(level_mean, d, strict=True)
    )
    s_res = math.sqrt(rss / (n - 2))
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
        trend_slope_se=s_res / math.sqrt(saa),
    )
