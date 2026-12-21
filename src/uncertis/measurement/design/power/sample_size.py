"""Prospective planning: power, precision, sample size and group-sequential looks.

Planning happens before the data. This module answers the questions a
measurement campaign is designed around:

- the exact power of a one-way ANOVA from the noncentral F distribution
  [EQ-MEAS-PLAN-001];
- the precision floor set by a shared calibration bias, and the smallest
  number of repeats that reaches a target when one exists [EQ-MEAS-PLAN-002];
- the design effect of equicorrelated clusters [EQ-MEAS-PLAN-003];
- the power of two one-sided tests of equivalence [EQ-MEAS-PLAN-004];
- group-sequential boundaries (Pocock, O'Brien-Fleming) and the overall
  error of any two-sided boundary sequence, by recursive integration of the
  crossing probability [EQ-MEAS-PLAN-005];
- approximate sample sizes for a mean shift and a proportion, each reported
  next to the exact power at the chosen size [EQ-MEAS-PLAN-006];
- the assurance of a one-sided z test under a normal design prior
  [EQ-MEAS-PLAN-007].

Power is a planning quantity. Power computed from an observed effect is a
monotone function of the p-value and adds no evidence to it; report a
confidence interval instead [REF-HOENIG-HEISEY-2001].

References:
    [REF-NIST-SEMATECH-SAMPLE-SIZE], [REF-SCHUIRMANN-1987],
    [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
    [REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-HOENIG-HEISEY-2001].

"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.stats.distributions import Binomial, FisherF, StudentT
from uncertis.stats.distributions._special import regularized_beta
from uncertis.stats.inference import t_test_power

__all__ = [
    "AnovaPower",
    "GroupSequentialDesign",
    "PrecisionPlan",
    "ProportionSampleSize",
    "ShiftSampleSize",
    "anova_power",
    "design_effect",
    "effective_sample_size",
    "exact_binomial_power",
    "group_sequential_boundaries",
    "noncentral_f_sf",
    "normal_assurance",
    "proportion_sample_size",
    "sequential_crossing_probability",
    "shared_bias_sample_size",
    "shift_sample_size",
    "tost_power",
]

_NORMAL = NormalDist()


@_source("REF-NIST-SEMATECH-SAMPLE-SIZE", where=None, relation="background")
def _positive(value: object, name: str) -> float:
    """Return ``value`` as a positive finite float.

    Args:
        value: Candidate.
        name: Name used in the error message.

    Returns:
        The value.

    Raises:
        ValueError: If the value is not positive.

    References:
        [REF-NIST-SEMATECH-SAMPLE-SIZE]. No mathematical equation is
        evaluated.

    """
    v = require_finite_real(value, name=name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


@_equation("EQ-MEAS-PLAN-001")
def noncentral_f_sf(x: float, df1: float, df2: float, noncentrality: float) -> float:
    """Return ``P(F' > x)`` for the noncentral F distribution.

    The survival function is the Poisson(``lambda / 2``) mixture of central
    survival functions, ``sum_j w_j (1 - I_y(df1/2 + j, df2/2))`` with
    ``y = df1 x / (df1 x + df2)``; the sum runs until the Poisson tail beyond
    the mode is below ``1e-18``.

    Args:
        x: Point, non-negative.
        df1: Numerator degrees of freedom.
        df2: Denominator degrees of freedom.
        noncentrality: ``lambda >= 0``.

    Returns:
        The survival probability.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-001].

    """
    xv = require_finite_real(x, name="x")
    d1, d2 = _positive(df1, "df1"), _positive(df2, "df2")
    lam = require_finite_real(noncentrality, name="noncentrality")
    if xv < 0.0 or lam < 0.0:
        raise ValueError("x and the noncentrality must be non-negative")
    if xv == 0.0:
        return 1.0
    y = d1 * xv / (d1 * xv + d2)
    half = lam / 2.0
    terms: list[float] = []
    j = 0
    while True:
        if half == 0.0:
            weight = 1.0 if j == 0 else 0.0
        else:
            weight = math.exp(-half + j * math.log(half) - math.lgamma(j + 1.0))
        terms.append(weight * (1.0 - regularized_beta(y, d1 / 2.0 + j, d2 / 2.0)))
        if j > half and weight < 1e-18:
            break
        j += 1
    return min(1.0, math.fsum(terms))


@dataclass(frozen=True)
class AnovaPower:
    """Power of the one-way ANOVA F test.

    Args:
        groups: Number of groups ``k``.
        n_per_group: Observations per group ``n``.
        noncentrality: ``lambda = n sum (mu_i - mu_bar)^2 / sigma^2``.
        df: ``(k - 1, k (n - 1))``.
        f_critical: ``F_(1 - alpha)(k - 1, k (n - 1))``.
        power: ``P(F' > f_critical)``.

    References:
        [EQ-MEAS-PLAN-001].

    """

    groups: int
    n_per_group: int
    noncentrality: float
    df: tuple[int, int]
    f_critical: float
    power: float


@_equation("EQ-MEAS-PLAN-001")
@_scientific_method(
    "uncertis.anova_power", operation="measurement.design.power_analysis"
)
def anova_power(
    means: Sequence[float], n_per_group: int, sigma: float, *, alpha: float = 0.05
) -> AnovaPower:
    """Return the exact power of a balanced one-way ANOVA.

    Args:
        means: Group means under the alternative, at least two.
        n_per_group: Observations per group, at least two.
        sigma: Common within-group standard deviation.
        alpha: Significance level.

    Returns:
        The noncentrality, critical value and power.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-001].

    """
    if len(means) < 2:
        raise ValueError("at least two group means are required")
    if (
        isinstance(n_per_group, bool)
        or not isinstance(n_per_group, int)
        or n_per_group < 2
    ):
        raise ValueError("n_per_group must be an integer of at least 2")
    mu = [require_finite_real(m, name="mean") for m in means]
    s = _positive(sigma, "sigma")
    level = require_probability(alpha, name="alpha")
    k, n = len(mu), n_per_group
    bar = math.fsum(mu) / k
    lam = n * math.fsum((m - bar) ** 2 for m in mu) / s**2
    df1, df2 = k - 1, k * (n - 1)
    critical = float(FisherF(df1, df2).quantile(1.0 - level))
    return AnovaPower(
        k, n, lam, (df1, df2), critical, noncentral_f_sf(critical, df1, df2, lam)
    )


@dataclass(frozen=True)
class PrecisionPlan:
    """Repeats needed for a target standard uncertainty of a mean.

    Args:
        target_u: Requested standard uncertainty of the mean.
        floor_u: ``u_b``, the value approached as ``n`` grows.
        feasible: Whether any finite ``n`` reaches the target.
        n: Smallest ``n`` reaching the target, or ``None`` when infeasible.
        achieved_u: Standard uncertainty at ``n``, or ``None``.

    References:
        [EQ-MEAS-PLAN-002].

    """

    target_u: float
    floor_u: float
    feasible: bool
    n: int | None
    achieved_u: float | None


@_equation("EQ-MEAS-PLAN-002")
@_scientific_method(
    "uncertis.shared_bias_sample_size",
    operation="measurement.design.precision_sample_size",
)
def shared_bias_sample_size(
    sigma: float, shared_u: float, target_u: float
) -> PrecisionPlan:
    """Return the repeats needed when every reading shares one calibration bias.

    Args:
        sigma: Standard deviation of one reading's independent noise.
        shared_u: Standard uncertainty ``u_b`` of the shared bias.
        target_u: Requested standard uncertainty of the mean.

    Returns:
        The smallest ``n`` with ``sqrt(sigma^2 / n + u_b^2) <= target``; a
        target at or below ``u_b`` is infeasible for every ``n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-002].

    """
    s = _positive(sigma, "sigma")
    ub = require_finite_real(shared_u, name="shared_u")
    target = _positive(target_u, "target_u")
    if ub < 0.0:
        raise ValueError("shared_u must be non-negative")
    room = target**2 - ub**2
    if room <= 0.0:
        return PrecisionPlan(target, ub, False, None, None)
    n = max(1, math.ceil(s**2 / room))
    while n > 1 and s**2 / (n - 1) + ub**2 <= target**2:
        n -= 1
    while s**2 / n + ub**2 > target**2:
        n += 1
    return PrecisionPlan(target, ub, True, n, math.sqrt(s**2 / n + ub**2))


@_equation("EQ-MEAS-PLAN-003")
@_scientific_method(
    "uncertis.design_effect",
    operation="measurement.design.clustering_variance_inflation",
)
def design_effect(cluster_size: int, intracluster_correlation: float) -> float:
    """Return the design effect ``1 + (m - 1) rho`` of equal equicorrelated clusters.

    Args:
        cluster_size: Observations per cluster ``m >= 1``.
        intracluster_correlation: ``rho`` in ``[-1 / (m - 1), 1]``.

    Returns:
        The variance inflation of the mean relative to independent data.

    Raises:
        ValueError: If ``rho`` makes the covariance indefinite.

    References:
        [EQ-MEAS-PLAN-003].

    """
    if (
        isinstance(cluster_size, bool)
        or not isinstance(cluster_size, int)
        or cluster_size < 1
    ):
        raise ValueError("cluster_size must be a positive integer")
    rho = require_finite_real(intracluster_correlation, name="intracluster_correlation")
    if rho > 1.0 or (cluster_size > 1 and rho < -1.0 / (cluster_size - 1)):
        raise ValueError("the intracluster correlation gives an indefinite covariance")
    return 1.0 + (cluster_size - 1) * rho


@_equation("EQ-MEAS-PLAN-003")
@_scientific_method(
    "uncertis.sample_size.effective_sample_size",
    operation="measurement.design.design_effect_adjustment",
)
def effective_sample_size(
    observations: int, cluster_size: int, intracluster_correlation: float
) -> float:
    """Return the number of independent observations carrying the same information.

    Args:
        observations: Total observations in equal clusters.
        cluster_size: Observations per cluster.
        intracluster_correlation: ``rho``.

    Returns:
        ``observations / design_effect``.

    Raises:
        ValueError: If the design effect is zero or an argument is invalid.

    References:
        [EQ-MEAS-PLAN-003].

    """
    if (
        isinstance(observations, bool)
        or not isinstance(observations, int)
        or observations < 1
    ):
        raise ValueError("observations must be a positive integer")
    deff = design_effect(cluster_size, intracluster_correlation)
    if deff == 0.0:
        raise ValueError("a design effect of zero has no effective sample size")
    return observations / deff


@_equation("EQ-MEAS-PLAN-004")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.tost_power", operation="measurement.design.equivalence_power"
)
def tost_power(
    margin: float, standard_error: float, true_difference: float, *, alpha: float = 0.05
) -> float:
    """Return the power of two one-sided tests with a known standard error.

    Args:
        margin: Equivalence margin ``Delta > 0``; equivalence means
            ``|difference| < Delta``.
        standard_error: Standard error of the estimated difference.
        true_difference: Difference under which the power is evaluated.
        alpha: Level of each one-sided test.

    Returns:
        ``P(-Delta + z se < d_hat < Delta - z se)``, the joint rejection
        probability; zero when the interval is empty.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-004], [REF-SCHUIRMANN-1987].

    """
    delta = _positive(margin, "margin")
    se = _positive(standard_error, "standard_error")
    d = require_finite_real(true_difference, name="true_difference")
    level = require_probability(alpha, name="alpha")
    z = _NORMAL.inv_cdf(1.0 - level)
    upper = (delta - z * se - d) / se
    lower = (-delta + z * se - d) / se
    return max(0.0, _NORMAL.cdf(upper) - _NORMAL.cdf(lower))


@functools.cache
@_equation("EQ-MEAS-PLAN-005")
def _gauss_legendre(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Args:
        order: Number of nodes.

    Returns:
        ``(nodes, weights)`` from Newton iteration on the Legendre
        polynomial.

    References:
        [EQ-MEAS-PLAN-005]. Standard Gauss-Legendre construction.

    """
    nodes: list[float] = []
    weights: list[float] = []
    for i in range(1, order + 1):
        x = math.cos(math.pi * (i - 0.25) / (order + 0.5))
        dp = 1.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, order + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = order * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-15:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


@_equation("EQ-MEAS-PLAN-005")
def _panel_nodes(
    low: float, high: float, panels: int
) -> tuple[list[float], list[float]]:
    """Return composite Gauss-Legendre nodes and weights on ``[low, high]``.

    Args:
        low: Lower limit.
        high: Upper limit.
        panels: Number of equal panels of 24 nodes each.

    Returns:
        ``(points, weights)``.

    References:
        [EQ-MEAS-PLAN-005]. No mathematical equation is evaluated beyond the
        affine map of the rule.

    """
    x, w = _gauss_legendre(24)
    h = (high - low) / panels
    points: list[float] = []
    wts: list[float] = []
    for k in range(panels):
        start = low + k * h
        for xi, wi in zip(x, w, strict=True):
            points.append(start + h * (xi + 1.0) / 2.0)
            wts.append(wi * h / 2.0)
    return points, wts


@_equation("EQ-MEAS-PLAN-005")
@_scientific_method(
    "uncertis.sequential_crossing_probability",
    operation="measurement.design.sequential_rejection_probability",
)
def sequential_crossing_probability(
    boundaries: Sequence[float],
    information_fractions: Sequence[float],
    *,
    drift: float = 0.0,
    panels: int = 12,
) -> float:
    """Return the probability that ``|Z_k|`` crosses ``c_k`` at some look.

    ``Z_k = B(t_k) / sqrt(t_k)`` for a Brownian motion ``B`` with drift
    ``theta`` per unit information; the density of ``B(t_k)`` on the
    continuation region is propagated look by look with composite
    Gauss-Legendre quadrature.

    Args:
        boundaries: Two-sided critical values ``c_k > 0`` on the Z scale.
        information_fractions: Increasing ``0 < t_1 < ... < t_K``.
        drift: ``theta``; zero gives the type I error.
        panels: Panels of 24 nodes per look.

    Returns:
        ``P(|Z_k| >= c_k for some k)``.

    Raises:
        ValueError: If the inputs are inconsistent.

    References:
        [EQ-MEAS-PLAN-005].

    """
    if len(boundaries) != len(information_fractions) or not boundaries:
        raise ValueError("one boundary per look is required")
    c = [_positive(v, "boundary") for v in boundaries]
    t = [_positive(v, "information fraction") for v in information_fractions]
    if any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("information fractions must increase")
    theta = require_finite_real(drift, name="drift")
    norm = 1.0 / math.sqrt(2.0 * math.pi)
    crossings: list[float] = []
    previous: tuple[list[float], list[float], list[float]] | None = None
    last_t = 0.0
    for ck, tk in zip(c, t, strict=True):
        bound = ck * math.sqrt(tk)
        dt = tk - last_t
        s = math.sqrt(dt)
        shift = theta * dt
        pts, wts = _panel_nodes(-bound, bound, panels)
        if previous is None:
            crossings.append(
                _NORMAL.cdf((-bound - shift) / s)
                + 1.0
                - _NORMAL.cdf((bound - shift) / s)
            )
            dens = [norm / s * math.exp(-0.5 * ((b - shift) / s) ** 2) for b in pts]
        else:
            ppts, pwts, pdens = previous
            crossings.append(
                math.fsum(
                    w
                    * d
                    * (
                        _NORMAL.cdf((-bound - u - shift) / s)
                        + 1.0
                        - _NORMAL.cdf((bound - u - shift) / s)
                    )
                    for u, w, d in zip(ppts, pwts, pdens, strict=True)
                )
            )
            dens = [
                norm
                / s
                * math.fsum(
                    w * d * math.exp(-0.5 * ((b - u - shift) / s) ** 2)
                    for u, w, d in zip(ppts, pwts, pdens, strict=True)
                )
                for b in pts
            ]
        previous = (pts, wts, dens)
        last_t = tk
    return min(1.0, math.fsum(crossings))


@dataclass(frozen=True)
class GroupSequentialDesign:
    """Two-sided group-sequential boundaries for a planned set of looks.

    Args:
        kind: ``"pocock"`` (constant) or ``"obrien-fleming"``
            (``C / sqrt(t_k)``).
        information_fractions: Planned look times.
        alpha: Overall two-sided type I error.
        constant: Pocock's constant, or the final O'Brien-Fleming value.
        boundaries: Critical values on the Z scale, one per look.
        achieved_alpha: Crossing probability of ``boundaries`` under the
            null, recomputed.

    References:
        [EQ-MEAS-PLAN-005], [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979].

    """

    kind: str
    information_fractions: tuple[float, ...]
    alpha: float
    constant: float
    boundaries: tuple[float, ...]
    achieved_alpha: float


@_equation("EQ-MEAS-PLAN-005")
@_source("REF-OBRIEN-FLEMING-1979", where=None, relation="background")
@_source("REF-POCOCK-1977", where=None, relation="background")
@_scientific_method(
    "uncertis.group_sequential_boundaries",
    operation="measurement.design.sequential_stopping_boundaries",
)
def group_sequential_boundaries(
    information_fractions: Sequence[float],
    *,
    alpha: float = 0.05,
    kind: str = "pocock",
    panels: int = 12,
) -> GroupSequentialDesign:
    """Solve the Pocock or O'Brien-Fleming boundaries for planned looks.

    Args:
        information_fractions: Increasing look times ending at 1.
        alpha: Overall two-sided type I error.
        kind: ``"pocock"`` or ``"obrien-fleming"``.
        panels: Quadrature panels per look.

    Returns:
        The boundaries and the type I error they achieve; the constant is
        found by bisection to ``1e-10``.

    Raises:
        ValueError: If the kind is unknown or the looks are invalid.

    References:
        [EQ-MEAS-PLAN-005], [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979].

    """
    t = tuple(_positive(v, "information fraction") for v in information_fractions)
    if not t or abs(t[-1] - 1.0) > 1e-12:
        raise ValueError("the last information fraction must be 1")
    level = require_probability(alpha, name="alpha")
    if kind == "pocock":

        def bounds(constant: float) -> list[float]:
            """Return the constant Pocock boundaries.

            References:
                [EQ-MEAS-PLAN-005], [REF-POCOCK-1977].

            """
            return [constant] * len(t)

    elif kind == "obrien-fleming":

        def bounds(constant: float) -> list[float]:
            """Return the O'Brien-Fleming boundaries ``C / sqrt(t_k)``.

            References:
                [EQ-MEAS-PLAN-005], [REF-OBRIEN-FLEMING-1979].

            """
            return [constant / math.sqrt(x) for x in t]

    else:
        raise ValueError("kind must be 'pocock' or 'obrien-fleming'")

    low, high = _NORMAL.inv_cdf(1.0 - level / 2.0) * 0.5, 10.0
    while high - low > 1e-10:
        mid = 0.5 * (low + high)
        if sequential_crossing_probability(bounds(mid), t, panels=panels) > level:
            low = mid
        else:
            high = mid
    constant = 0.5 * (low + high)
    final = tuple(bounds(constant))
    achieved = sequential_crossing_probability(final, t, panels=panels)
    return GroupSequentialDesign(kind, t, level, constant, final, achieved)


@dataclass(frozen=True)
class ShiftSampleSize:
    """Sample size for detecting a mean shift, approximate and exact.

    Args:
        n_normal: ``((z_(1-a) + z_(1-b)) / delta)^2`` (two-sided uses
            ``z_(1-a/2)``), unrounded.
        t_history: Rounded-up sizes of the t iteration, starting from
            ``ceil(n_normal)`` and ending at its fixed point.
        n_t_first_iteration: Unrounded value of the first t iteration.
        n: The final size (the fixed point).
        exact_power: Exact noncentral-t power at ``n``.

    References:
        [EQ-MEAS-PLAN-006], [REF-NIST-SEMATECH-SAMPLE-SIZE].

    """

    n_normal: float
    t_history: tuple[int, ...]
    n_t_first_iteration: float
    n: int
    exact_power: float


@_equation("EQ-MEAS-PLAN-006")
@_source(
    "REF-NIST-SEMATECH-SAMPLE-SIZE",
    where="Section 7.2.2.2",
    relation="background",
)
@_scientific_method(
    "uncertis.shift_sample_size", operation="measurement.design.mean_shift_sample_size"
)
def shift_sample_size(
    shift_in_sd: float, *, alpha: float = 0.05, beta: float = 0.1, sided: str = "one"
) -> ShiftSampleSize:
    """Return the one-sample size for a shift of ``delta`` standard deviations.

    Args:
        shift_in_sd: Shift ``delta`` in units of the standard deviation.
        alpha: Type I error.
        beta: Type II error (power ``1 - beta``).
        sided: ``"one"`` or ``"two"``.

    Returns:
        The normal-theory size, the t iteration and the exact power at the
        final size.

    Raises:
        ValueError: If an argument is outside its domain or the iteration
            does not settle within 50 steps.

    References:
        [EQ-MEAS-PLAN-006], [REF-NIST-SEMATECH-SAMPLE-SIZE].

    """
    delta = _positive(shift_in_sd, "shift_in_sd")
    a = require_probability(alpha, name="alpha")
    b = require_probability(beta, name="beta")
    if sided not in ("one", "two"):
        raise ValueError("sided must be 'one' or 'two'")
    q = 1.0 - a if sided == "one" else 1.0 - a / 2.0
    n_normal = ((_NORMAL.inv_cdf(q) + _NORMAL.inv_cdf(1.0 - b)) / delta) ** 2
    history = [max(2, math.ceil(n_normal))]
    first = math.nan
    for _ in range(50):
        df = history[-1] - 1
        tq = StudentT(df)
        value = ((float(tq.quantile(q)) + float(tq.quantile(1.0 - b))) / delta) ** 2
        if math.isnan(first):
            first = value
        nxt = max(2, math.ceil(value))
        history.append(nxt)
        if nxt == history[-2]:
            break
    else:
        raise ValueError("the t iteration did not settle")
    n = history[-1]
    if sided == "one":
        power = t_test_power(delta, n, alpha=a, alternative="greater")
    else:
        power = t_test_power(delta, n, alpha=a, alternative="two-sided")
    return ShiftSampleSize(n_normal, tuple(history), first, n, power)


@_equation("EQ-MEAS-PLAN-006")
@_scientific_method(
    "uncertis.exact_binomial_power",
    operation="measurement.design.exact_proportion_power",
)
def exact_binomial_power(
    n: int, p0: float, p1: float, *, alpha: float = 0.05, randomized: bool = False
) -> float:
    """Return the exact power of the one-sided binomial test of ``p <= p0``.

    Args:
        n: Number of trials.
        p0: Proportion under the null.
        p1: Proportion under the alternative, above ``p0``.
        alpha: Size; the non-randomized test has size at most ``alpha``.
        randomized: Randomize at the critical count to reach size exactly
            ``alpha``.

    Returns:
        ``P(X >= c | p1)`` with ``c`` the smallest count whose null tail is
        at most ``alpha``, plus the randomized share when requested.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-006].

    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    q0 = require_probability(p0, name="p0")
    q1 = require_probability(p1, name="p1")
    level = require_probability(alpha, name="alpha")
    if q1 <= q0:
        raise ValueError("p1 must exceed p0")
    null, alt = Binomial(n, q0), Binomial(n, q1)

    def tail(dist: Binomial, c: int) -> float:
        """Return ``P(X >= c)``.

        References:
            [EQ-MEAS-PLAN-006].

        """
        return 1.0 if c <= 0 else 1.0 - float(dist.cdf(c - 1))

    c = 0
    while tail(null, c) > level:
        c += 1
    power = tail(alt, c)
    if randomized and c > 0:
        share = (level - tail(null, c)) / float(null.pmf(c - 1))
        power += share * float(alt.pmf(c - 1))
    return power


@dataclass(frozen=True)
class ProportionSampleSize:
    """Sample size for a rise in a proportion, approximate and exact.

    Args:
        n_normal: Normal-approximation size, unrounded.
        n: ``ceil(n_normal)``.
        n_continuity: Continuity-corrected size from ``n``, rounded up.
        exact_power: Exact binomial power at ``n``.
        exact_power_continuity: Exact binomial power at ``n_continuity``.

    References:
        [EQ-MEAS-PLAN-006], [REF-NIST-SEMATECH-SAMPLE-SIZE].

    """

    n_normal: float
    n: int
    n_continuity: int
    exact_power: float
    exact_power_continuity: float


@_equation("EQ-MEAS-PLAN-006")
@_source(
    "REF-NIST-SEMATECH-SAMPLE-SIZE",
    where="Section 7.2.4.2",
    relation="background",
)
@_scientific_method(
    "uncertis.proportion_sample_size",
    operation="measurement.design.sample_size_planning",
)
def proportion_sample_size(
    p0: float, p1: float, *, alpha: float = 0.05, beta: float = 0.1
) -> ProportionSampleSize:
    """Return the one-sided sample size for detecting ``p1 > p0``.

    Args:
        p0: Proportion under the null.
        p1: Proportion to detect.
        alpha: Type I error.
        beta: Type II error.

    Returns:
        The normal-approximation size, the continuity-corrected size and
        the exact binomial power at both; exact power is not monotone in
        ``n``, so neither size is guaranteed to reach ``1 - beta``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-006], [REF-NIST-SEMATECH-SAMPLE-SIZE].

    """
    q0 = require_probability(p0, name="p0")
    q1 = require_probability(p1, name="p1")
    a = require_probability(alpha, name="alpha")
    b = require_probability(beta, name="beta")
    if q1 <= q0:
        raise ValueError("p1 must exceed p0")
    za, zb = _NORMAL.inv_cdf(1.0 - a), _NORMAL.inv_cdf(1.0 - b)
    gap = q1 - q0
    n_normal = (
        (za * math.sqrt(q0 * (1 - q0)) + zb * math.sqrt(q1 * (1 - q1))) / gap
    ) ** 2
    n = math.ceil(n_normal)
    n_cc = math.ceil(n / 4.0 * (1.0 + math.sqrt(1.0 + 2.0 / (n * gap))) ** 2)
    return ProportionSampleSize(
        n_normal,
        n,
        n_cc,
        exact_binomial_power(n, q0, q1, alpha=a),
        exact_binomial_power(n_cc, q0, q1, alpha=a),
    )


@_equation("EQ-MEAS-PLAN-007")
@_source("REF-OHAGAN-STEVENS-CAMPBELL-2005", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_assurance", operation="measurement.design.test_assurance"
)
def normal_assurance(
    prior_mean: float, prior_sd: float, sigma: float, n: int, *, alpha: float = 0.05
) -> float:
    """Return the assurance of a one-sided z test under a normal design prior.

    The test rejects when the mean of ``n`` readings exceeds
    ``z_(1-alpha) sigma / sqrt(n)``; averaging its power over
    ``theta ~ N(m, v)`` gives a closed form.

    Args:
        prior_mean: Design-prior mean ``m`` of the effect.
        prior_sd: Design-prior standard deviation ``sqrt(v) >= 0``.
        sigma: Standard deviation of one reading.
        n: Number of readings.
        alpha: Level of the test.

    Returns:
        ``Phi((m - z_(1-alpha) sigma / sqrt(n)) / sqrt(v + sigma^2 / n))``;
        with ``v = 0`` this is the power at ``m``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-007], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """
    m = require_finite_real(prior_mean, name="prior_mean")
    sd = require_finite_real(prior_sd, name="prior_sd")
    s = _positive(sigma, "sigma")
    if sd < 0.0:
        raise ValueError("prior_sd must be non-negative")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    level = require_probability(alpha, name="alpha")
    critical = _NORMAL.inv_cdf(1.0 - level) * s / math.sqrt(n)
    return _NORMAL.cdf((m - critical) / math.sqrt(sd**2 + s**2 / n))
