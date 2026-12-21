"""Score confidence interval for a ratio of two proportions.

For ``x1 ~ Bin(n1, p1)`` and ``x2 ~ Bin(n2, p2)`` the interval for
``theta = p1 / p2`` is the set of ratios not rejected by the two-sided score
test of ``H0: p1 / p2 = theta`` with the constrained maximum-likelihood
estimates of :mod:`uncertis.measurement.comparison.noninferiority_ratio`
[EQ-MEAS-INT-070]. Its ends are the two ratios at which the statistic
``z(theta)`` equals plus and minus the critical value; they are found by
bisection on ``log theta`` after bracketing, and the statistic is evaluated
at both ends and returned so that the inversion can be checked.

Zero counts are handled in closed form: with ``x1 = 0`` the lower end is 0,
with ``x2 = 0`` the upper end is infinite, and with both zero the statistic
vanishes for every ratio, so the interval is ``[0, inf)``. A table with
``x1 = n1`` or ``x2 = n2`` is not special: the bracketing handles it.

The exact coverage of the interval for given group sizes is computed by
enumeration of all tables over a grid of true proportions
[EQ-MEAS-INT-071].

Not implemented here: a continuity or small-sample correction, the
Miettinen-Nurminen bias factor ``(N - 1) / N`` on the variance, stratified
analyses and exact (conditional) intervals. No source read prints this
interval, so the formulas are derived here and checked by independent routes
in the tests.

Experimental (unreleased; ADR-0256).

References:
    [EQ-MEAS-INT-070], [EQ-MEAS-INT-071]; the constrained estimates and the
    statistic are [EQ-MEAS-INT-060] and [EQ-MEAS-INT-061]; the interval for a
    difference by the same inversion is [EQ-MEAS-INT-019].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.validation import require_probability
from uncertis.measurement.comparison.noninferiority import _check_counts, _pmf_vector
from uncertis.measurement.comparison.noninferiority_ratio import _ratio_z
from uncertis.stats.distributions import Normal

__all__ = [
    "RatioConfidenceInterval",
    "RatioCoverage",
    "ratio_interval_coverage",
    "ratio_score_interval",
    "ratio_score_statistic",
]

_NORMAL = Normal(0.0, 1.0)
_LOG_LIMIT = math.log(1e300)


@_equation("EQ-MEAS-INT-061")
@_equation("EQ-MEAS-INT-070")
@_scientific_method(
    "uncertis.ratio_score_statistic",
    operation="stats.inference.ratio_of_proportions_test",
)
def ratio_score_statistic(x1: int, n1: int, x2: int, n2: int, ratio: float) -> float:
    """Return the two-sided score statistic of ``H0: p1 / p2 = ratio``.

    This is the signed statistic ``z = (p1_hat - theta p2_hat) / sqrt(v0)``
    of the one-sided ratio test, evaluated at any positive ratio.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        ratio: Hypothesized ``p1 / p2``, positive and finite.

    Returns:
        The statistic, which decreases in ``ratio``; ``0`` for a table with
        zero numerator and variance.

    Raises:
        ValueError: If a count is invalid or the ratio is not positive and
            finite.

    Equation:
        [EQ-MEAS-INT-061].

    References:
        [EQ-MEAS-INT-061], [EQ-MEAS-INT-070].

    """
    _check_counts(x1, n1, "group one")
    _check_counts(x2, n2, "group two")
    theta = float(ratio)
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError("ratio must be positive and finite")
    return float(_ratio_z(x1, n1, x2, n2, theta)[0])


@dataclass(frozen=True)
class RatioConfidenceInterval:
    """Score interval of a ratio of two proportions.

    Attributes:
        estimate: Observed ``p1_hat / p2_hat`` (``inf`` when only the second
            proportion is zero, ``nan`` when both are).
        lower: Lower end, ``0`` when ``x1 = 0``.
        upper: Upper end, ``inf`` when ``x2 = 0``.
        level: Two-sided confidence level.
        critical_value: Normal quantile ``z_((1 + level) / 2)``.
        statistic_lower: Score statistic at the lower end (``critical_value``
            to the bisection tolerance), ``nan`` when the end is fixed by a
            zero count.
        statistic_upper: Score statistic at the upper end (minus the critical
            value), ``nan`` when the end is fixed by a zero count.
        notes: Remarks on zero counts.

    References:
        [EQ-MEAS-INT-070]. No mathematical equation is evaluated.

    """

    estimate: float
    lower: float
    upper: float
    level: float
    critical_value: float
    statistic_lower: float
    statistic_upper: float
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-070")
def _crossing(x1: int, n1: int, x2: int, n2: int, target: float) -> float:
    """Return the ratio at which the decreasing statistic equals ``target``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        target: Value of the statistic, plus or minus the critical value.

    Returns:
        The ratio ``theta`` with ``z(theta) = target``, found by bracketing
        on ``log theta`` from ``theta = 1`` in steps of ``log 4`` and then
        bisection until the bracket is below ``2e-16`` relative.

    Raises:
        ValueError: If no bracket is found between ``1e-300`` and ``1e300``.

    References:
        [EQ-MEAS-INT-070] (derived here).

    """

    def z_at(log_theta: float) -> float:
        """Return the statistic at ``exp(log_theta)``.

        Args:
            log_theta: Natural logarithm of the ratio.

        Returns:
            The score statistic.

        References:
            [EQ-MEAS-INT-061].

        """
        return float(_ratio_z(x1, n1, x2, n2, math.exp(log_theta))[0])

    step = math.log(4.0)
    lo = hi = 0.0
    if z_at(0.0) >= target:
        # z(1) >= target: the crossing lies above, z decreases in theta.
        lo = 0.0
        hi = step
        while z_at(hi) >= target:
            lo = hi
            hi += step
            if hi > _LOG_LIMIT:
                raise ValueError("no ratio found at which the statistic crosses")
    else:
        hi = 0.0
        lo = -step
        while z_at(lo) < target:
            hi = lo
            lo -= step
            if lo < -_LOG_LIMIT:
                raise ValueError("no ratio found at which the statistic crosses")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if z_at(mid) >= target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


@_equation("EQ-MEAS-INT-061")
@_equation("EQ-MEAS-INT-070")
@_scientific_method(
    "uncertis.ratio_score_interval",
    operation="stats.inference.ratio_of_proportions_interval",
)
def ratio_score_interval(
    x1: int, n1: int, x2: int, n2: int, *, level: float = 0.95
) -> RatioConfidenceInterval:
    """Return the score interval of ``p1 / p2`` by inverting the test.

    The interval is ``{theta: |z(theta)| <= z_((1 + level) / 2)}`` with the
    statistic of [EQ-MEAS-INT-061], which decreases in ``theta``, so the
    lower end solves ``z = +z_crit`` and the upper end ``z = -z_crit``. With
    ``x1 = 0`` the lower end is 0, with ``x2 = 0`` the upper end is
    ``inf`` and with both zero the interval is ``[0, inf)`` (the statistic
    is zero at every ratio); these cases are named in ``notes``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        level: Two-sided confidence level in ``(0, 1)``.

    Returns:
        The interval with the statistic at its ends.

    Raises:
        ValueError: If a count or the level is invalid.

    Equation:
        [EQ-MEAS-INT-070].

    References:
        [EQ-MEAS-INT-070] (derived here).

    """
    _check_counts(x1, n1, "group one")
    _check_counts(x2, n2, "group two")
    lev = require_probability(level, name="level")
    if not 0.0 < lev < 1.0:
        raise ValueError("level must lie in (0, 1)")
    zc = float(_NORMAL.quantile(0.5 * (1.0 + lev)))
    p1, p2 = x1 / n1, x2 / n2
    if p2 > 0.0:
        estimate = p1 / p2
    else:
        estimate = math.nan if p1 == 0.0 else math.inf
    notes: list[str] = []
    zl = zu = math.nan
    if x1 == 0:
        lower = 0.0
        notes.append("no responders in group one: lower end is 0")
    else:
        lower = _crossing(x1, n1, x2, n2, zc)
        zl = float(_ratio_z(x1, n1, x2, n2, lower)[0])
    if x2 == 0:
        upper = math.inf
        notes.append("no responders in group two: upper end is infinite")
    else:
        upper = _crossing(x1, n1, x2, n2, -zc)
        zu = float(_ratio_z(x1, n1, x2, n2, upper)[0])
    if x1 == 0 and x2 == 0:
        notes.append(
            "both groups have no responders: the statistic is zero for every ratio"
        )
    return RatioConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        level=lev,
        critical_value=zc,
        statistic_lower=zl,
        statistic_upper=zu,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class RatioCoverage:
    """Exact coverage of the score interval over a grid of proportions.

    Attributes:
        n1: Size of group one.
        n2: Size of group two.
        level: Nominal two-sided level.
        minimum: Smallest coverage over the grid.
        mean: Mean coverage over the grid.
        argmin: ``(p1, p2)`` at the smallest coverage.
        points: Number of grid points.
        coverage: Coverage at each grid point, in the order of ``p1`` major
            then ``p2``.
        notes: Remarks on the grid.

    References:
        [EQ-MEAS-INT-071]. No mathematical equation is evaluated.

    """

    n1: int
    n2: int
    level: float
    minimum: float
    mean: float
    argmin: tuple[float, float]
    points: int
    coverage: tuple[float, ...]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-071")
@_scientific_method(
    "uncertis.ratio_interval_coverage",
    operation="measurement.comparison.ratio_of_proportions_coverage",
)
def ratio_interval_coverage(
    n1: int,
    n2: int,
    p1_grid: Sequence[float],
    p2_grid: Sequence[float],
    *,
    level: float = 0.95,
) -> RatioCoverage:
    """Return the exact coverage of the score interval by enumeration.

    Every table ``(x1, x2)`` is mapped to its interval once; the coverage at
    ``(p1, p2)`` is ``sum b(x1; n1, p1) b(x2; n2, p2)`` over the tables whose
    interval contains ``p1 / p2``. Points with ``p2 = 0`` have no ratio and
    are refused; the end points are included with a relative tolerance of
    ``1e-12``.

    Args:
        n1: Size of group one.
        n2: Size of group two.
        p1_grid: True proportions of group one, in ``[0, 1]``.
        p2_grid: True proportions of group two, in ``(0, 1]``.
        level: Two-sided confidence level.

    Returns:
        The minimum and the mean coverage and the coverage at each point.

    Raises:
        ValueError: If a size, the level or a grid value is invalid, or a
            grid is empty.

    Equation:
        [EQ-MEAS-INT-071].

    References:
        [EQ-MEAS-INT-071] (derived here).

    """
    _check_counts(0, n1, "group one")
    _check_counts(0, n2, "group two")
    g1 = [require_probability(p, name="p1") for p in p1_grid]
    g2 = [require_probability(p, name="p2") for p in p2_grid]
    if not g1 or not g2:
        raise ValueError("grids must not be empty")
    if any(p <= 0.0 for p in g2):
        raise ValueError("p2 must be positive: the ratio is undefined at zero")
    table = [
        [ratio_score_interval(a, n1, b, n2, level=level) for b in range(n2 + 1)]
        for a in range(n1 + 1)
    ]
    tol = 1e-12
    cover: list[float] = []
    for p1 in g1:
        pm1 = _pmf_vector(n1, p1)
        for p2 in g2:
            pm2 = _pmf_vector(n2, p2)
            theta = p1 / p2
            total = 0.0
            for a in range(n1 + 1):
                for b in range(n2 + 1):
                    iv = table[a][b]
                    if iv.lower * (1.0 - tol) <= theta <= iv.upper * (1.0 + tol):
                        total += pm1[a] * pm2[b]
            cover.append(total)
    k = min(range(len(cover)), key=cover.__getitem__)
    notes: list[str] = []
    if any(p == 0.0 for p in g1):
        notes.append("p1 = 0 is on the grid: the true ratio is 0")
    return RatioCoverage(
        n1=n1,
        n2=n2,
        level=float(level),
        minimum=cover[k],
        mean=sum(cover) / len(cover),
        argmin=(g1[k // len(g2)], g2[k % len(g2)]),
        points=len(cover),
        coverage=tuple(cover),
        notes=tuple(notes),
    )
