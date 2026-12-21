"""Alpha spending, simulated power for clustered designs, and cost curves.

This module completes the prospective-planning tools of
:mod:`uncertis.measurement.design.power.sample_size`:

- Lan-DeMets alpha-spending functions (O'Brien-Fleming-type and
  Pocock-type) and the two-sided boundaries they imply for arbitrary
  information fractions, solved look by look from the recursive integral of
  the crossing probability [EQ-MEAS-PLAN-008];
- the analytic power of a balanced two-arm cluster design (a t test on
  cluster means) and of the F test for a random intercept, the benchmarks of
  the simulations [EQ-MEAS-PLAN-009];
- simulation-based power of the same designs with the binomial Monte Carlo
  standard error, a Wilson interval and fit failures counted separately
  [EQ-MEAS-PLAN-010];
- cost-versus-precision curves for a design with a cost per setup (cluster)
  and a cost per run, with the closed-form optimal number of runs per setup
  [EQ-MEAS-PLAN-011].

Power is a planning quantity; nothing here takes observed data.

References:
    [REF-LAN-DEMETS-1983], [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
    [REF-HOENIG-HEISEY-2001].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.power.sample_size import (
    _NORMAL,
    _panel_nodes,
    _positive,
    sequential_crossing_probability,
)
from uncertis.stats.distributions import FisherF, StudentT
from uncertis.stats.inference import t_test_power

__all__ = [
    "AlphaSpendingDesign",
    "CostFrontierPoint",
    "CostOptimum",
    "CostPoint",
    "SimulatedPower",
    "alpha_spending_boundaries",
    "cluster_mean_variance",
    "cluster_treatment_power",
    "cost_by_replicates",
    "cost_precision_frontier",
    "optimal_cost_allocation",
    "optimal_replicates",
    "pocock_spending",
    "obrien_fleming_spending",
    "simulate_cluster_treatment_power",
    "simulate_variance_component_power",
    "variance_component_power",
]

_BOUND_CAP = 40.0


@_equation("EQ-MEAS-PLAN-008")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.obrien_fleming_spending", operation="measurement.design.alpha_spending"
)
def obrien_fleming_spending(t: float, alpha: float = 0.05) -> float:
    """Return the O'Brien-Fleming-type cumulative alpha ``2 - 2 Phi(z / sqrt(t))``.

    Args:
        t: Information fraction in ``(0, 1]``.
        alpha: Overall two-sided level; ``z = z_(1-alpha/2)``.

    Returns:
        The cumulative error spent by information fraction ``t``.

    Raises:
        ValueError: If ``t`` is outside ``(0, 1]`` or ``alpha`` is invalid.

    References:
        [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

    """
    level = require_probability(alpha, name="alpha")
    frac = _fraction(t)
    z = _NORMAL.inv_cdf(1.0 - level / 2.0)
    return 2.0 - 2.0 * _NORMAL.cdf(z / math.sqrt(frac))


@_equation("EQ-MEAS-PLAN-008")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.pocock_spending", operation="measurement.design.alpha_spending"
)
def pocock_spending(t: float, alpha: float = 0.05) -> float:
    """Return the Pocock-type cumulative alpha ``alpha ln(1 + (e - 1) t)``.

    Args:
        t: Information fraction in ``(0, 1]``.
        alpha: Overall two-sided level.

    Returns:
        The cumulative error spent by information fraction ``t``.

    Raises:
        ValueError: If ``t`` is outside ``(0, 1]`` or ``alpha`` is invalid.

    References:
        [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

    """
    level = require_probability(alpha, name="alpha")
    frac = _fraction(t)
    return level * math.log(1.0 + (math.e - 1.0) * frac)


@_equation("EQ-MEAS-PLAN-008")
def _fraction(t: float) -> float:
    """Validate an information fraction in ``(0, 1]``.

    Args:
        t: Candidate fraction.

    Returns:
        The value as a float.

    Raises:
        ValueError: If outside ``(0, 1]``.

    References:
        [EQ-MEAS-PLAN-008]. No mathematical equation is evaluated.

    """
    value = _positive(t, "information fraction")
    if value > 1.0 + 1e-12:
        raise ValueError("information fractions must not exceed 1")
    return min(value, 1.0)


@dataclass(frozen=True)
class AlphaSpendingDesign:
    """Two-sided group-sequential boundaries from an alpha-spending function.

    Args:
        kind: ``"obrien-fleming"``, ``"pocock"`` or ``"custom"``.
        information_fractions: Look times ``0 < t_1 < ... < t_K <= 1``.
        alpha: Overall two-sided level (the spending function at ``t = 1``).
        cumulative_alpha: Target cumulative spent alpha ``a(t_k)``.
        incremental_alpha: Target alpha spent at each look.
        boundaries: Critical values on the Z scale.
        achieved_cumulative_alpha: Crossing probability of the boundaries up
            to each look, recomputed under the null.
        achieved_alpha: The last entry of ``achieved_cumulative_alpha``.

    References:
        [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

    """

    kind: str
    information_fractions: tuple[float, ...]
    alpha: float
    cumulative_alpha: tuple[float, ...]
    incremental_alpha: tuple[float, ...]
    boundaries: tuple[float, ...]
    achieved_cumulative_alpha: tuple[float, ...]
    achieved_alpha: float


@_equation("EQ-MEAS-PLAN-008")
def _look_crossing(
    previous: tuple[list[float], list[float], list[float]] | None,
    bound: float,
    dt: float,
) -> float:
    """Return the probability of first crossing ``|B| >= bound`` at one look.

    Args:
        previous: ``(points, weights, density)`` of the continuation density
            at the previous look, or ``None`` at the first look.
        bound: Boundary on the Brownian-motion scale ``c sqrt(t)``.
        dt: Information elapsed since the previous look.

    Returns:
        The null probability of crossing at this look and not before.

    References:
        [EQ-MEAS-PLAN-008].

    """
    s = math.sqrt(dt)
    if previous is None:
        return _NORMAL.cdf(-bound / s) + 1.0 - _NORMAL.cdf(bound / s)
    pts, wts, dens = previous
    return math.fsum(
        w * d * (_NORMAL.cdf((-bound - u) / s) + 1.0 - _NORMAL.cdf((bound - u) / s))
        for u, w, d in zip(pts, wts, dens, strict=True)
    )


@_equation("EQ-MEAS-PLAN-008")
def _propagate(
    previous: tuple[list[float], list[float], list[float]] | None,
    bound: float,
    dt: float,
    panels: int,
) -> tuple[list[float], list[float], list[float]]:
    """Return the continuation density on ``(-bound, bound)`` after one look.

    Args:
        previous: Density at the previous look, or ``None`` at the first.
        bound: Boundary on the Brownian-motion scale.
        dt: Information elapsed since the previous look.
        panels: Quadrature panels of 24 nodes.

    Returns:
        ``(points, weights, density)`` on the new continuation region.

    References:
        [EQ-MEAS-PLAN-008].

    """
    s = math.sqrt(dt)
    norm = 1.0 / math.sqrt(2.0 * math.pi)
    pts, wts = _panel_nodes(-bound, bound, panels)
    if previous is None:
        dens = [norm / s * math.exp(-0.5 * (b / s) ** 2) for b in pts]
    else:
        ppts, pwts, pdens = previous
        dens = [
            norm
            / s
            * math.fsum(
                w * d * math.exp(-0.5 * ((b - u) / s) ** 2)
                for u, w, d in zip(ppts, pwts, pdens, strict=True)
            )
            for b in pts
        ]
    return pts, wts, dens


@_equation("EQ-MEAS-PLAN-005")
@_equation("EQ-MEAS-PLAN-008")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.alpha_spending_boundaries",
    operation="stats.design.group_sequential_boundaries",
)
def alpha_spending_boundaries(
    information_fractions: Sequence[float],
    *,
    alpha: float = 0.05,
    spending: str | Callable[[float], float] = "obrien-fleming",
    panels: int = 12,
) -> AlphaSpendingDesign:
    """Solve two-sided boundaries so that each look spends its alpha.

    At look ``k`` the boundary ``c_k`` is the root of
    ``P(first crossing at look k) = a(t_k) - a(t_(k-1))``, where the
    probability is the recursive integral of [EQ-MEAS-PLAN-005] under the
    null. Look times need not be equally spaced.

    Args:
        information_fractions: Increasing ``0 < t_1 < ... < t_K <= 1``.
        alpha: Overall two-sided level, used by the named spending functions.
        spending: ``"obrien-fleming"``, ``"pocock"``, or a nondecreasing
            callable ``a(t)`` of the information fraction with ``a(0) = 0``;
            the total error is ``a(t_K)``.
        panels: Quadrature panels of 24 nodes per look.

    Returns:
        The boundaries with the target and recomputed cumulative alpha.

    Raises:
        ValueError: If the looks are invalid or the spending function is not
            increasing across the looks.

    References:
        [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

    """
    t = tuple(_fraction(v) for v in information_fractions)
    if not t or any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("information fractions must be non-empty and increase")
    level = require_probability(alpha, name="alpha")
    func: Callable[[float], float]
    if spending == "obrien-fleming":
        kind = "obrien-fleming"

        def func(x: float) -> float:
            """Return the O'Brien-Fleming-type spending at ``x``.

            References:
                [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

            """
            return obrien_fleming_spending(x, level)

    elif spending == "pocock":
        kind = "pocock"

        def func(x: float) -> float:
            """Return the Pocock-type spending at ``x``.

            References:
                [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

            """
            return pocock_spending(x, level)

    elif callable(spending):
        kind = "custom"
        func = spending
    else:
        raise ValueError("spending must be 'obrien-fleming', 'pocock' or a callable")
    cumulative = [require_finite_real(func(x), name="spent alpha") for x in t]
    increments = [
        b - a for a, b in zip([0.0, *cumulative[:-1]], cumulative, strict=True)
    ]
    if any(v <= 0.0 for v in increments) or cumulative[-1] >= 1.0:
        raise ValueError("the spending function must increase strictly over the looks")
    bounds: list[float] = []
    previous: tuple[list[float], list[float], list[float]] | None = None
    last = 0.0
    for tk, inc in zip(t, increments, strict=True):
        dt = tk - last
        low, high = 0.0, _BOUND_CAP
        while high - low > 1e-13:
            mid = 0.5 * (low + high)
            if _look_crossing(previous, mid * math.sqrt(tk), dt) > inc:
                low = mid
            else:
                high = mid
        c = 0.5 * (low + high)
        bounds.append(c)
        previous = _propagate(previous, c * math.sqrt(tk), dt, panels)
        last = tk
    achieved = tuple(
        sequential_crossing_probability(bounds[: k + 1], t[: k + 1], panels=panels)
        for k in range(len(t))
    )
    return AlphaSpendingDesign(
        kind,
        t,
        level,
        tuple(cumulative),
        tuple(increments),
        tuple(bounds),
        achieved,
        achieved[-1],
    )


@_equation("EQ-MEAS-PLAN-009")
def _nonneg(value: float, name: str) -> float:
    """Validate a finite non-negative float.

    Args:
        value: Candidate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If negative or not finite.

    References:
        [EQ-MEAS-PLAN-009]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return v


@_equation("EQ-MEAS-PLAN-009")
@_scientific_method(
    "uncertis.cluster_treatment_power", operation="measurement.design.treatment_power"
)
def cluster_treatment_power(
    clusters_per_arm: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    alpha: float = 0.05,
) -> float:
    """Return the exact power for a treatment effect in a balanced cluster design.

    Two arms of ``a`` clusters with ``m`` replicates each; the cluster means
    have variance ``sigma_b^2 + sigma_w^2 / m``, so the two-sided pooled t
    test on cluster means has standardized effect
    ``d = effect / sqrt(sigma_b^2 + sigma_w^2 / m)`` and ``2a - 2`` degrees
    of freedom.

    Args:
        clusters_per_arm: Clusters per arm, at least 2.
        replicates: Replicates per cluster, at least 1.
        sigma_between: Between-cluster standard deviation (random intercept).
        sigma_within: Within-cluster standard deviation, positive.
        effect: True difference between the arm means.
        alpha: Two-sided level.

    Returns:
        The noncentral-t power.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-009].

    """
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    m = _count(replicates, "replicates", 1)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    delta = require_finite_real(effect, name="effect")
    level = require_probability(alpha, name="alpha")
    sd = math.sqrt(sb**2 + sw**2 / m)
    return t_test_power(
        abs(delta) / sd, a, alpha=level, alternative="two-sided", design="two-sample"
    )


@_equation("EQ-MEAS-PLAN-009")
@_scientific_method(
    "uncertis.variance_component_power",
    operation="measurement.design.variance_test_power",
)
def variance_component_power(
    clusters: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    *,
    alpha: float = 0.05,
) -> float:
    """Return the exact power of the F test for a random intercept.

    ``MSB / MSE`` follows ``(1 + m sigma_b^2 / sigma_w^2) F(g - 1, g (m - 1))``
    in a balanced one-way random-effects layout of ``g`` clusters, so the
    power of the level-``alpha`` test of ``sigma_b^2 = 0`` is a central F
    tail.

    Args:
        clusters: Number of clusters ``g``, at least 2.
        replicates: Replicates per cluster ``m``, at least 2.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        alpha: Level of the test.

    Returns:
        ``P(F(g - 1, g (m - 1)) > F_(1-alpha) / (1 + m sigma_b^2 / sigma_w^2))``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-009].

    """
    g = _count(clusters, "clusters", 2)
    m = _count(replicates, "replicates", 2)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    level = require_probability(alpha, name="alpha")
    dist = FisherF(g - 1, g * (m - 1))
    critical = float(dist.quantile(1.0 - level))
    return float(dist.sf(critical / (1.0 + m * sb**2 / sw**2)))


@dataclass(frozen=True)
class SimulatedPower:
    """A simulated rejection probability with its Monte Carlo error.

    Args:
        quantity: What was estimated, for the report.
        power: Rejections over all replications; failed fits count as
            non-rejections (the unconditional rate).
        mcse: Binomial standard error ``sqrt(p (1 - p) / R)`` of ``power``.
        interval: Wilson 95 percent interval for ``power``.
        replications: Number of simulated data sets ``R``.
        rejections: Number of rejections.
        failures: Replications whose analysis could not be computed.
        conditional_power: Rejections over the replications that did not
            fail, or ``nan`` when all failed.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-PLAN-010].

    """

    quantity: str
    power: float
    mcse: float
    interval: tuple[float, float]
    replications: int
    rejections: int
    failures: int
    conditional_power: float
    seed: int


@_equation("EQ-MEAS-PLAN-010")
def _summarize(
    quantity: str, rejections: int, failures: int, replications: int, seed: int
) -> SimulatedPower:
    """Return the Monte Carlo summary of a rejection count.

    Args:
        quantity: Label of the estimated probability.
        rejections: Number of rejections.
        failures: Number of failed analyses.
        replications: Number of replications.
        seed: Seed used.

    Returns:
        The estimate, MCSE and Wilson interval.

    References:
        [EQ-MEAS-PLAN-010].

    """
    r = replications
    p = rejections / r
    mcse = math.sqrt(p * (1.0 - p) / r)
    z = NormalDist().inv_cdf(0.975)
    centre = (p + z * z / (2 * r)) / (1.0 + z * z / r)
    half = z * math.sqrt(p * (1.0 - p) / r + z * z / (4 * r * r)) / (1.0 + z * z / r)
    ok = r - failures
    cond = rejections / ok if ok > 0 else math.nan
    return SimulatedPower(
        quantity,
        p,
        mcse,
        (max(0.0, centre - half), min(1.0, centre + half)),
        r,
        rejections,
        failures,
        cond,
        seed,
    )


@_equation("EQ-MEAS-PLAN-009")
@_equation("EQ-MEAS-PLAN-010")
@_scientific_method(
    "uncertis.simulate_cluster_treatment_power",
    operation="measurement.design.simulated_power",
)
def simulate_cluster_treatment_power(
    clusters_per_arm: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    alpha: float = 0.05,
    replications: int = 2000,
    seed: int = 0,
) -> SimulatedPower:
    """Simulate the power of the cluster-mean t test for a treatment effect.

    Each replication draws ``y_ij = arm_i effect + b_i + e_ij`` for two arms
    of ``a`` clusters with ``m`` replicates, averages within clusters and
    applies the two-sided pooled t test to the cluster means. A replication
    whose pooled variance is zero or not finite is a fit failure.

    Args:
        clusters_per_arm: Clusters per arm, at least 2.
        replicates: Replicates per cluster, at least 1.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm difference; zero estimates the false-positive rate.
        alpha: Two-sided level.
        replications: Number of simulated data sets, at least 10.
        seed: Seed of the generator.

    Returns:
        The estimate, its standard error and its failure counts.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-009], [EQ-MEAS-PLAN-010].

    """
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    m = _count(replicates, "replicates", 1)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    delta = require_finite_real(effect, name="effect")
    level = require_probability(alpha, name="alpha")
    reps = _count(replications, "replications", 10)
    rng = random.Random(seed)
    critical = float(StudentT(2 * a - 2).quantile(1.0 - level / 2.0))
    rejections = failures = 0
    for _ in range(reps):
        means: list[list[float]] = []
        for arm in (0.0, delta):
            cluster_means = []
            for _c in range(a):
                shift = arm + rng.gauss(0.0, sb)
                cluster_means.append(
                    math.fsum(shift + rng.gauss(0.0, sw) for _r in range(m)) / m
                )
            means.append(cluster_means)
        m0, m1 = (math.fsum(v) / a for v in means)
        ss = math.fsum((x - m0) ** 2 for x in means[0]) + math.fsum(
            (x - m1) ** 2 for x in means[1]
        )
        pooled = ss / (2 * a - 2)
        if not (pooled > 0.0 and math.isfinite(pooled)):
            failures += 1
            continue
        if abs(m1 - m0) / math.sqrt(pooled * 2.0 / a) > critical:
            rejections += 1
    return _summarize(
        "power of the cluster-mean t test", rejections, failures, reps, seed
    )


@_equation("EQ-MEAS-PLAN-009")
@_equation("EQ-MEAS-PLAN-010")
@_scientific_method(
    "uncertis.simulate_variance_component_power",
    operation="measurement.design.simulated_power",
)
def simulate_variance_component_power(
    clusters: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    *,
    alpha: float = 0.05,
    replications: int = 2000,
    seed: int = 0,
) -> SimulatedPower:
    """Simulate the power of the F test for a random intercept.

    Each replication draws a balanced one-way random-effects data set of
    ``g`` clusters with ``m`` replicates and applies the F test
    ``MSB / MSE > F_(1-alpha)``. A zero error mean square is a fit failure.

    Args:
        clusters: Number of clusters, at least 2.
        replicates: Replicates per cluster, at least 2.
        sigma_between: Between-cluster standard deviation; zero estimates the
            false-positive rate.
        sigma_within: Within-cluster standard deviation, positive.
        alpha: Level of the test.
        replications: Number of simulated data sets, at least 10.
        seed: Seed of the generator.

    Returns:
        The estimate, its standard error and its failure counts.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-009], [EQ-MEAS-PLAN-010].

    """
    g = _count(clusters, "clusters", 2)
    m = _count(replicates, "replicates", 2)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    level = require_probability(alpha, name="alpha")
    reps = _count(replications, "replications", 10)
    rng = random.Random(seed)
    critical = float(FisherF(g - 1, g * (m - 1)).quantile(1.0 - level))
    rejections = failures = 0
    for _ in range(reps):
        cluster_means = []
        ss_within = 0.0
        for _c in range(g):
            shift = rng.gauss(0.0, sb)
            y = [shift + rng.gauss(0.0, sw) for _r in range(m)]
            ybar = math.fsum(y) / m
            cluster_means.append(ybar)
            ss_within += math.fsum((v - ybar) ** 2 for v in y)
        grand = math.fsum(cluster_means) / g
        msb = m * math.fsum((v - grand) ** 2 for v in cluster_means) / (g - 1)
        mse = ss_within / (g * (m - 1))
        if not (mse > 0.0 and math.isfinite(mse)):
            failures += 1
            continue
        if msb / mse > critical:
            rejections += 1
    return _summarize(
        "power of the random-intercept F test", rejections, failures, reps, seed
    )


@_equation("EQ-MEAS-PLAN-002")
@_equation("EQ-MEAS-PLAN-011")
def cluster_mean_variance(
    units: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    *,
    shared_bias_sd: float = 0.0,
) -> float:
    """Return the variance of the grand mean of a balanced nested design.

    Args:
        units: Number of setups (clusters) ``a``, at least 1.
        replicates: Runs per setup ``m``, at least 1.
        sigma_between: Between-setup standard deviation.
        sigma_within: Within-setup (run-to-run) standard deviation.
        shared_bias_sd: Standard deviation ``u_b`` of a bias shared by every
            run, which no allocation reduces.

    Returns:
        ``(sigma_b^2 + sigma_w^2 / m) / a + u_b^2``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-011], [EQ-MEAS-PLAN-002].

    """
    a = _count(units, "units", 1)
    m = _count(replicates, "replicates", 1)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _nonneg(sigma_within, "sigma_within")
    ub = _nonneg(shared_bias_sd, "shared_bias_sd")
    return (sb**2 + sw**2 / m) / a + ub**2


@_equation("EQ-MEAS-PLAN-011")
@_scientific_method(
    "uncertis.optimal_replicates",
    operation="measurement.design.cost_optimal_replicates",
)
def optimal_replicates(
    sigma_between: float, sigma_within: float, setup_cost: float, run_cost: float
) -> float:
    """Return the cost-optimal number of runs per setup, continuous.

    Args:
        sigma_between: Between-setup standard deviation, positive.
        sigma_within: Within-setup standard deviation, non-negative.
        setup_cost: Cost ``c_s`` of one setup, non-negative.
        run_cost: Cost ``c_r`` of one run, positive.

    Returns:
        ``m* = sqrt(c_s sigma_w^2 / (c_r sigma_b^2))``, the minimizer of the
        cost at a fixed variance and of the variance at a fixed cost.

    Raises:
        ValueError: If an argument is outside its domain (with
            ``sigma_between = 0`` the best design is one setup and as many
            runs as the budget allows, so no finite optimum exists).

    References:
        [EQ-MEAS-PLAN-011].

    """
    sb = _positive(sigma_between, "sigma_between")
    sw = _nonneg(sigma_within, "sigma_within")
    cs = _nonneg(setup_cost, "setup_cost")
    cr = _positive(run_cost, "run_cost")
    return math.sqrt(cs * sw**2 / (cr * sb**2))


@dataclass(frozen=True)
class CostPoint:
    """Cheapest design reaching a target standard deviation for given ``m``.

    Args:
        replicates: Runs per setup ``m``.
        units: Smallest number of setups ``a`` that reaches the target.
        runs: Total runs ``a m``.
        cost: Total cost ``a (c_s + c_r m)``.
        standard_deviation: Achieved standard deviation of the grand mean.

    References:
        [EQ-MEAS-PLAN-011].

    """

    replicates: int
    units: int
    runs: int
    cost: float
    standard_deviation: float


@_equation("EQ-MEAS-PLAN-011")
def _units_needed(
    target_variance: float, sb: float, sw: float, m: int, floor: float
) -> int:
    """Return the smallest ``a`` with ``(sb^2 + sw^2/m)/a + floor <= target``.

    Args:
        target_variance: Target variance of the grand mean.
        sb: Between-setup standard deviation.
        sw: Within-setup standard deviation.
        m: Runs per setup.
        floor: Shared-bias variance ``u_b^2``.

    Returns:
        The number of setups.

    References:
        [EQ-MEAS-PLAN-011].

    """
    need = (sb**2 + sw**2 / m) / (target_variance - floor)
    a = max(1, math.ceil(need * (1.0 - 1e-12)))
    while (sb**2 + sw**2 / m) / a + floor > target_variance and a < 10**12:
        a += 1
    return a


@_equation("EQ-MEAS-PLAN-002")
@_equation("EQ-MEAS-PLAN-011")
@_scientific_method(
    "uncertis.cost_by_replicates", operation="measurement.design.cost_curve"
)
def cost_by_replicates(
    sigma_between: float,
    sigma_within: float,
    setup_cost: float,
    run_cost: float,
    target_sd: float,
    replicates: Sequence[int],
    *,
    shared_bias_sd: float = 0.0,
) -> list[CostPoint]:
    """Return the cost curve over runs per setup at a fixed target precision.

    Args:
        sigma_between: Between-setup standard deviation.
        sigma_within: Within-setup standard deviation.
        setup_cost: Cost of one setup.
        run_cost: Cost of one run.
        target_sd: Target standard deviation of the grand mean; it must
            exceed ``shared_bias_sd``.
        replicates: Candidate runs per setup.
        shared_bias_sd: Standard deviation of a bias shared by every run.

    Returns:
        One :class:`CostPoint` per candidate ``m``.

    Raises:
        ValueError: If an argument is outside its domain or the target is at
            or below the shared-bias floor.

    References:
        [EQ-MEAS-PLAN-011], [EQ-MEAS-PLAN-002].

    """
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _nonneg(sigma_within, "sigma_within")
    cs = _nonneg(setup_cost, "setup_cost")
    cr = _nonneg(run_cost, "run_cost")
    ub = _nonneg(shared_bias_sd, "shared_bias_sd")
    target = _positive(target_sd, "target_sd")
    if target <= ub:
        raise ValueError("the target is at or below the shared-bias floor")
    if not replicates:
        raise ValueError("at least one candidate m is required")
    points: list[CostPoint] = []
    for m in replicates:
        mm = _count(m, "replicates", 1)
        a = _units_needed(target**2, sb, sw, mm, ub**2)
        sd = math.sqrt(cluster_mean_variance(a, mm, sb, sw, shared_bias_sd=ub))
        points.append(CostPoint(mm, a, a * mm, a * (cs + cr * mm), sd))
    return points


@dataclass(frozen=True)
class CostOptimum:
    """Cost-optimal allocation at a target standard deviation.

    Args:
        target_sd: Target standard deviation of the grand mean.
        continuous_replicates: Closed-form ``m*``.
        continuous_units: Closed-form ``a*`` at ``m*`` (not rounded).
        continuous_cost: Closed-form minimum cost
            ``(sigma_b sqrt(c_s) + sigma_w sqrt(c_r))^2 / (target^2 - u_b^2)``.
        best: Cheapest integer design from an exhaustive search over ``m``.
        search_limit: Largest ``m`` searched.

    References:
        [EQ-MEAS-PLAN-011].

    """

    target_sd: float
    continuous_replicates: float
    continuous_units: float
    continuous_cost: float
    best: CostPoint
    search_limit: int


@_equation("EQ-MEAS-PLAN-011")
@_scientific_method(
    "uncertis.optimal_cost_allocation",
    operation="measurement.design.cost_optimal_allocation",
)
def optimal_cost_allocation(
    sigma_between: float,
    sigma_within: float,
    setup_cost: float,
    run_cost: float,
    target_sd: float,
    *,
    shared_bias_sd: float = 0.0,
    max_replicates: int | None = None,
) -> CostOptimum:
    """Return the closed-form and integer cost-optimal allocation.

    For the variance target ``V = target^2 - u_b^2`` the cost of ``(a, m)`` is
    ``a (c_s + c_r m)`` with ``a = (sigma_b^2 + sigma_w^2 / m) / V``; this is
    minimized at ``m*`` of :func:`optimal_replicates`. The integer design is
    found by searching ``m = 1 .. max_replicates`` with the smallest ``a`` for
    each ``m``, so ties and rounding are resolved by the actual costs.

    Args:
        sigma_between: Between-setup standard deviation, positive.
        sigma_within: Within-setup standard deviation, non-negative.
        setup_cost: Cost of one setup.
        run_cost: Cost of one run, positive.
        target_sd: Target standard deviation, above ``shared_bias_sd``.
        shared_bias_sd: Standard deviation of a bias shared by every run.
        max_replicates: Largest ``m`` searched; default
            ``max(10, 4 ceil(m*))``.

    Returns:
        The continuous optimum and the best integer design.

    Raises:
        ValueError: If an argument is outside its domain or the target is
            infeasible.

    References:
        [EQ-MEAS-PLAN-011].

    """
    sb = _positive(sigma_between, "sigma_between")
    sw = _nonneg(sigma_within, "sigma_within")
    cs = _nonneg(setup_cost, "setup_cost")
    cr = _positive(run_cost, "run_cost")
    ub = _nonneg(shared_bias_sd, "shared_bias_sd")
    target = _positive(target_sd, "target_sd")
    if target <= ub:
        raise ValueError("the target is at or below the shared-bias floor")
    m_star = optimal_replicates(sb, sw, cs, cr)
    variance = target**2 - ub**2
    a_star = (sb**2 + sw**2 / m_star) / variance
    cost_star = (sb * math.sqrt(cs) + sw * math.sqrt(cr)) ** 2 / variance
    limit = (
        max(10, 4 * math.ceil(m_star))
        if max_replicates is None
        else _count(max_replicates, "max_replicates", 1)
    )
    curve = cost_by_replicates(
        sb, sw, cs, cr, target, range(1, limit + 1), shared_bias_sd=ub
    )
    best = min(curve, key=lambda p: (p.cost, p.replicates))
    return CostOptimum(target, m_star, a_star, cost_star, best, limit)


@dataclass(frozen=True)
class CostFrontierPoint:
    """One point of the cost-versus-precision frontier.

    Args:
        target_sd: Target standard deviation of the grand mean.
        feasible: ``False`` when the target is at or below the shared-bias
            floor, where no number of runs or setups reaches it.
        design: Cheapest integer design, ``None`` when infeasible.

    References:
        [EQ-MEAS-PLAN-011], [EQ-MEAS-PLAN-002].

    """

    target_sd: float
    feasible: bool
    design: CostPoint | None


@_equation("EQ-MEAS-PLAN-002")
@_equation("EQ-MEAS-PLAN-011")
@_scientific_method(
    "uncertis.cost_precision_frontier",
    operation="measurement.design.cost_optimal_allocation",
)
def cost_precision_frontier(
    sigma_between: float,
    sigma_within: float,
    setup_cost: float,
    run_cost: float,
    target_sds: Sequence[float],
    *,
    shared_bias_sd: float = 0.0,
    max_replicates: int | None = None,
) -> list[CostFrontierPoint]:
    """Return the cheapest integer design for each target precision.

    Targets at or below the shared-bias floor are returned as infeasible
    instead of raising, so the floor is visible on the curve.

    Args:
        sigma_between: Between-setup standard deviation, positive.
        sigma_within: Within-setup standard deviation.
        setup_cost: Cost of one setup.
        run_cost: Cost of one run, positive.
        target_sds: Target standard deviations of the grand mean.
        shared_bias_sd: Standard deviation of a bias shared by every run.
        max_replicates: Largest ``m`` searched.

    Returns:
        One :class:`CostFrontierPoint` per target.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-011], [EQ-MEAS-PLAN-002].

    """
    ub = _nonneg(shared_bias_sd, "shared_bias_sd")
    out: list[CostFrontierPoint] = []
    for raw in target_sds:
        target = _positive(raw, "target_sd")
        if target <= ub:
            out.append(CostFrontierPoint(target, False, None))
            continue
        opt = optimal_cost_allocation(
            sigma_between,
            sigma_within,
            setup_cost,
            run_cost,
            target,
            shared_bias_sd=ub,
            max_replicates=max_replicates,
        )
        out.append(CostFrontierPoint(target, True, opt.best))
    return out
