"""Power by simulation for binary and count readings with a cluster effect.

:mod:`uncertis.measurement.design.power.mixed_unbalanced`,
:mod:`uncertis.measurement.design.power.mixed_random_slope` and
:mod:`uncertis.measurement.design.power.mixed_informative_dropout` plan Gaussian
readings. Here the readings of a cluster are binary or counts and the cluster has a
random effect on the link scale:

- binary: cluster ``i`` of arm ``a`` has ``p_i = expit(b0 + b1 a + u_i)``,
  ``u_i ~ N(0, tau^2)``, and ``m`` readings that are Bernoulli ``p_i``, so
  that the number of events is binomial ``(m, p_i)`` [EQ-MEAS-PLAN-100];
- count: the cluster rate is ``lambda_i = exp(b0 + b1 a + u_i)`` per reading
  (log-normal) and the cluster total is Poisson ``(m lambda_i)``, the sum of
  ``m`` Poisson ``lambda_i`` readings [EQ-MEAS-PLAN-100].

The cluster summary is the proportion or the rate ``Y_i / m``. Two analyses
of the summaries are simulated: the pooled two-sample t test and a Wald test
with unpooled variances and a normal reference [EQ-MEAS-PLAN-101]. The mean
and variance of a summary are ``E g(u)`` and ``Var g(u) + E v(g(u)) / m``
with ``g`` the inverse link and ``v`` the variance of one reading; they are
evaluated by Gauss-Hermite quadrature over ``u`` (the rule is classical and
was not read, see [EQ-MOD-GH-001]) and, for the count case, also by the
closed forms of the log-normal law [EQ-MEAS-PLAN-100]. The distribution of
the cluster total is the quadrature average of the binomial or Poisson
probabilities, which small clusters let a test enumerate.

With ``tau`` small and ``m`` large the summary is nearly normal with a
between-cluster standard deviation ``g'(eta) tau`` and a within-cluster
variance ``v(g(eta))``, the model of
:func:`uncertis.measurement.design.cluster_treatment_power`;
:func:`gaussian_limit_power` evaluates that power and the tests compare it
with the simulation as ``tau`` falls and ``m`` grows [EQ-MEAS-PLAN-103].

Choices where the references are silent (derived here): the exposure of a
count reading is one unit, so a count cluster of ``m`` readings has the
Poisson mean ``m lambda_i``; the arms have equal numbers of clusters; a
data set whose pooled variance (or both unpooled variances) is zero is a
failure and counts as a non-rejection; no random effect is drawn when
``tau = 0``; the random-number stream is ``random.Random(seed)`` with the
cluster effect first and then one uniform for the inversion sampler of the
cluster total [EQ-MEAS-PLAN-102].

References:
    [EQ-MEAS-PLAN-009], [EQ-MEAS-PLAN-010], [EQ-MEAS-PLAN-100],
    [EQ-MEAS-PLAN-101], [EQ-MEAS-PLAN-102], [EQ-MEAS-PLAN-103],
    [EQ-MOD-GH-001].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import integer_at_least, seeded_generator
from uncertis.core._checks import non_negative_real as _nonneg
from uncertis.core._checks import positive_real as _positive
from uncertis.core._scalar import logistic as _expit
from uncertis.measurement.design.power.spending_cost import (
    SimulatedPower,
    _summarize,
    cluster_treatment_power,
)
from uncertis.stats.distributions import StudentT
from uncertis.stats.inference import t_test_power
from uncertis.uq.modeling import gauss_hermite

__all__ = [
    "ClusterResponsePowerRun",
    "ClusterSummaryMoments",
    "cluster_summary_distribution",
    "cluster_summary_moments",
    "cluster_summary_power",
    "gaussian_limit_power",
    "simulate_cluster_response_power",
]

_KINDS = ("binary", "count")
_TESTS = ("t", "wald")
_MAX_ORDER = 80


@dataclass(frozen=True)
class ClusterSummaryMoments:
    """Marginal mean and variance of a cluster proportion or rate.

    Args:
        kind: ``"binary"`` or ``"count"``.
        linear_predictor: Link-scale value ``eta = b0 + b1 arm``.
        sigma_cluster: Standard deviation ``tau`` of the cluster effect.
        size: Readings per cluster ``m``.
        mean: ``E g(eta + u)``.
        between: ``Var g(eta + u)``, the variance of the cluster value.
        within: ``E v(g(eta + u)) / m``, the mean variance of the summary
            given the cluster.
        variance: ``between + within``, the variance of the summary.

    References:
        [EQ-MEAS-PLAN-100].

    """

    kind: str
    linear_predictor: float
    sigma_cluster: float
    size: int
    mean: float
    between: float
    within: float
    variance: float


@dataclass(frozen=True)
class ClusterResponsePowerRun:
    """The result of a simulated cluster-level power study.

    Args:
        power: The simulated rejection probability with its Monte Carlo
            standard error, Wilson interval and failure counts.
        kind: ``"binary"`` or ``"count"``.
        test: ``"t"`` or ``"wald"``.
        effect: True treatment effect ``b1`` on the link scale.
        marginal_difference: ``E g(b0 + b1 + u) - E g(b0 + u)`` by
            quadrature, the true difference of the arm means of the
            summaries.
        mean_difference: Mean over the data sets of the estimated
            difference of the arm means.
        difference_mcse: Monte Carlo standard error of
            ``mean_difference``.
        summary_means: Mean of all simulated cluster summaries in the
            control and the treated arm.
        summary_variances: Sample variance of all simulated cluster
            summaries in the two arms.
        variance_mcse: Standard error of each ``summary_variances`` entry
            from the sample fourth moment.

    References:
        [EQ-MEAS-PLAN-102].

    """

    power: SimulatedPower
    kind: str
    test: str
    effect: float
    marginal_difference: float
    mean_difference: float
    difference_mcse: float
    summary_means: tuple[float, float]
    summary_variances: tuple[float, float]
    variance_mcse: tuple[float, float]


@_equation("EQ-MEAS-PLAN-100")
def _kind(value: str) -> str:
    """Validate the response kind.

    Args:
        value: Candidate kind.

    Returns:
        The kind.

    Raises:
        ValueError: If it is not ``"binary"`` or ``"count"``.

    References:
        [EQ-MEAS-PLAN-100]. No mathematical equation is evaluated.

    """
    if value not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}")
    return value


@_equation("EQ-MEAS-PLAN-101")
def _test(value: str) -> str:
    """Validate the name of the cluster-level test.

    Args:
        value: Candidate name.

    Returns:
        The name.

    Raises:
        ValueError: If it is not ``"t"`` or ``"wald"``.

    References:
        [EQ-MEAS-PLAN-101]. No mathematical equation is evaluated.

    """
    if value not in _TESTS:
        raise ValueError(f"test must be one of {_TESTS}")
    return value


@_equation("EQ-MOD-GH-001")
def _order(value: int) -> int:
    """Validate the number of quadrature nodes.

    Args:
        value: Candidate order.

    Returns:
        The order.

    Raises:
        ValueError: If it is not an integer between 2 and 80.

    References:
        [EQ-MOD-GH-001]. No mathematical equation is evaluated.

    """
    n = _count(value, "order", 2)
    if n > _MAX_ORDER:
        raise ValueError(f"order must be at most {_MAX_ORDER}")
    return n


@_equation("EQ-MEAS-PLAN-100")
def _inverse_link(kind: str, z: float) -> float:
    """Return the cluster value for a link-scale value.

    Args:
        kind: ``"binary"`` or ``"count"``.
        z: ``eta + u``.

    Returns:
        ``expit(z)`` for binary readings and ``exp(z)`` for counts.

    References:
        [EQ-MEAS-PLAN-100].

    """
    if kind == "binary":
        return _expit(z)
    return math.exp(min(z, 700.0))


@_equation("EQ-MEAS-PLAN-100")
def _reading_variance(kind: str, value: float) -> float:
    """Return the variance of one reading given the cluster value.

    Args:
        kind: ``"binary"`` or ``"count"``.
        value: Cluster proportion or rate.

    Returns:
        ``value (1 - value)`` for binary readings and ``value`` for counts.

    References:
        [EQ-MEAS-PLAN-100].

    """
    if kind == "binary":
        return value * (1.0 - value)
    return value


@lru_cache(maxsize=16)
@_equation("EQ-MOD-GH-001")
def _rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cached probabilists' Gauss-Hermite rule.

    Args:
        order: Number of nodes.

    Returns:
        The nodes and weights of :func:`uncertis.uq.modeling.gauss_hermite`.

    References:
        [EQ-MOD-GH-001].

    """
    z, w = gauss_hermite(order)
    return tuple(z), tuple(w)


@_equation("EQ-MOD-GH-001")
def _nodes(sigma: float, order: int) -> list[tuple[float, float]]:
    """Return the quadrature nodes ``(tau z, w)`` of the cluster effect.

    Args:
        sigma: Standard deviation ``tau``.
        order: Number of nodes.

    Returns:
        The scaled nodes and weights, or one node ``(0, 1)`` when
        ``sigma = 0``.

    References:
        [EQ-MOD-GH-001].

    """
    if sigma == 0.0:
        return [(0.0, 1.0)]
    z, w = _rule(order)
    return [(sigma * zi, wi) for zi, wi in zip(z, w, strict=True)]


@_equation("EQ-MEAS-PLAN-100")
@_scientific_method(
    "uncertis.cluster_summary_moments", operation="measurement.design.cluster_summary"
)
def cluster_summary_moments(
    kind: str,
    linear_predictor: float,
    sigma_cluster: float,
    size: int,
    *,
    order: int = 48,
    method: str = "quadrature",
) -> ClusterSummaryMoments:
    """Return the mean and variance of a cluster proportion or rate.

    With ``g`` the inverse link and ``v`` the variance of one reading
    (``g(1 - g)`` for binary readings, ``g`` for counts), the summary
    ``Y / m`` has mean ``E g(eta + u)`` and variance ``Var g(eta + u) +
    E v(g(eta + u)) / m`` (the law of total variance). The expectations
    over ``u ~ N(0, tau^2)`` are Gauss-Hermite sums; for counts the log-normal
    closed forms ``exp(eta + tau^2 / 2)`` and ``(exp(tau^2) - 1)
    exp(2 eta + tau^2)`` are available with ``method="closed"``.

    Args:
        kind: ``"binary"`` or ``"count"``.
        linear_predictor: ``eta = b0 + b1 arm``.
        sigma_cluster: Standard deviation ``tau`` of the cluster effect,
            non-negative.
        size: Readings per cluster ``m``, at least 1.
        order: Number of quadrature nodes, 2 to 80.
        method: ``"quadrature"`` or ``"closed"`` (counts only).

    Returns:
        The moments.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-100].

    """
    name = _kind(kind)
    eta = require_finite_real(linear_predictor, name="linear_predictor")
    tau = _nonneg(sigma_cluster, "sigma_cluster")
    m = _count(size, "size", 1)
    n = _order(order)
    if method not in ("quadrature", "closed"):
        raise ValueError("method must be 'quadrature' or 'closed'")
    if method == "closed":
        if name != "count":
            raise ValueError("the closed form exists for counts only")
        mean = math.exp(eta + 0.5 * tau * tau)
        between = math.expm1(tau * tau) * math.exp(2.0 * eta + tau * tau)
        within = mean / m
        return ClusterSummaryMoments(
            name, eta, tau, m, mean, between, within, between + within
        )
    nodes = _nodes(tau, n)
    values = [_inverse_link(name, eta + u) for u, _ in nodes]
    weights = [w for _, w in nodes]
    mean = math.fsum(w * g for w, g in zip(weights, values, strict=True))
    between = math.fsum(
        w * (g - mean) ** 2 for w, g in zip(weights, values, strict=True)
    )
    within = (
        math.fsum(
            w * _reading_variance(name, g) for w, g in zip(weights, values, strict=True)
        )
        / m
    )
    return ClusterSummaryMoments(
        name, eta, tau, m, mean, between, within, between + within
    )


@_equation("EQ-MEAS-PLAN-100")
@_scientific_method(
    "uncertis.cluster_summary_distribution",
    operation="measurement.design.cluster_summary",
)
def cluster_summary_distribution(
    kind: str,
    linear_predictor: float,
    sigma_cluster: float,
    size: int,
    *,
    order: int = 48,
    max_total: int | None = None,
) -> tuple[float, ...]:
    """Return the probabilities of the cluster totals ``0, 1, ...``.

    Binary: ``P(Y = k) = C(m, k) E[g^k (1 - g)^(m - k)]``, ``k = 0..m``.
    Count: ``P(Y = k) = E[exp(-m g) (m g)^k / k!]``, ``k = 0..max_total``;
    the count series is cut at ``max_total`` and the missing tail mass is
    ``1 - sum``. The expectations are Gauss-Hermite sums over the cluster
    effect.

    Args:
        kind: ``"binary"`` or ``"count"``.
        linear_predictor: ``eta``.
        sigma_cluster: Standard deviation ``tau``, non-negative.
        size: Readings per cluster ``m``.
        order: Number of quadrature nodes, 2 to 80.
        max_total: Largest count listed (required for counts, ignored for
            binary readings).

    Returns:
        The probabilities.

    Raises:
        ValueError: If an argument is outside its domain or ``max_total``
            is missing for counts.

    References:
        [EQ-MEAS-PLAN-100].

    """
    if max_total is not None:
        integer_at_least(max_total, "max_total", 0)
    name = _kind(kind)
    eta = require_finite_real(linear_predictor, name="linear_predictor")
    tau = _nonneg(sigma_cluster, "sigma_cluster")
    m = _count(size, "size", 1)
    nodes = _nodes(tau, _order(order))
    values = [(_inverse_link(name, eta + u), w) for u, w in nodes]
    if name == "binary":
        out = []
        for k in range(m + 1):
            comb = math.comb(m, k)
            total = math.fsum(w * comb * g**k * (1.0 - g) ** (m - k) for g, w in values)
            out.append(total)
        return tuple(out)
    if max_total is None:
        raise ValueError("max_total is required for counts")
    top = _count(max_total, "max_total", 0)
    out = []
    for k in range(top + 1):
        total = math.fsum(
            w * math.exp(-m * g + k * math.log(m * g) - math.lgamma(k + 1.0))
            for g, w in values
        )
        out.append(total)
    return tuple(out)


@_equation("EQ-MEAS-PLAN-100")
def _arm_moments(
    kind: str,
    baseline: float,
    effect: float,
    tau: float,
    size: int,
    order: int,
) -> tuple[ClusterSummaryMoments, ClusterSummaryMoments]:
    """Return the summary moments of the control and the treated arm.

    Args:
        kind: ``"binary"`` or ``"count"``.
        baseline: Link-scale intercept ``b0``.
        effect: Link-scale effect ``b1``.
        tau: Standard deviation of the cluster effect.
        size: Readings per cluster.
        order: Number of quadrature nodes.

    Returns:
        ``(control, treated)`` moments.

    References:
        [EQ-MEAS-PLAN-100].

    """
    return (
        cluster_summary_moments(kind, baseline, tau, size, order=order),
        cluster_summary_moments(kind, baseline + effect, tau, size, order=order),
    )


@_equation("EQ-MEAS-PLAN-101")
@_scientific_method(
    "uncertis.cluster_summary_power", operation="measurement.design.cluster_power"
)
def cluster_summary_power(
    kind: str,
    baseline: float,
    effect: float,
    sigma_cluster: float,
    size: int,
    clusters_per_arm: int,
    *,
    test: str = "t",
    alpha: float = 0.05,
    order: int = 48,
) -> float:
    """Return the normal-theory power of the cluster-level test.

    The summaries are taken as normal with the exact marginal means and
    variances of :func:`cluster_summary_moments`. With ``delta`` the
    difference of the two arm means and ``V_0``, ``V_1`` the arm variances,
    the Wald test has ``power = Phi(delta / s - z) + Phi(-delta / s - z)``
    with ``s^2 = (V_0 + V_1) / a`` and ``z`` the ``1 - alpha/2`` normal
    quantile, and the pooled t test has the noncentral-t power of
    :func:`uncertis.stats.inference.t_test_power` for ``d = delta / sqrt((V_0 +
    V_1) / 2)`` and ``a`` clusters per arm. This is an approximation: the
    simulation of :func:`simulate_cluster_response_power` is the reference.

    Args:
        kind: ``"binary"`` or ``"count"``.
        baseline: Intercept ``b0`` on the link scale.
        effect: Treatment effect ``b1`` on the link scale.
        sigma_cluster: Standard deviation ``tau`` of the cluster effect.
        size: Readings per cluster.
        clusters_per_arm: Clusters per arm ``a``, at least 2.
        test: ``"t"`` or ``"wald"``.
        alpha: Two-sided level.
        order: Number of quadrature nodes.

    Returns:
        The approximate power.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-101].

    """
    name = _kind(kind)
    which = _test(test)
    b0 = require_finite_real(baseline, name="baseline")
    b1 = require_finite_real(effect, name="effect")
    tau = _nonneg(sigma_cluster, "sigma_cluster")
    m = _count(size, "size", 1)
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    level = require_probability(alpha, name="alpha")
    ctrl, trt = _arm_moments(name, b0, b1, tau, m, _order(order))
    delta = trt.mean - ctrl.mean
    pooled = 0.5 * (ctrl.variance + trt.variance)
    if pooled <= 0.0:
        raise ValueError("the summaries have zero variance")
    if which == "t":
        return t_test_power(
            abs(delta) / math.sqrt(pooled),
            a,
            alpha=level,
            alternative="two-sided",
            design="two-sample",
        )
    se = math.sqrt(2.0 * pooled / a)
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - level / 2.0)
    return normal.cdf(delta / se - z) + normal.cdf(-delta / se - z)


@_equation("EQ-MEAS-PLAN-009")
@_equation("EQ-MEAS-PLAN-103")
@_scientific_method(
    "uncertis.gaussian_limit_power", operation="measurement.design.cluster_power"
)
def gaussian_limit_power(
    kind: str,
    baseline: float,
    effect: float,
    sigma_cluster: float,
    size: int,
    clusters_per_arm: int,
    *,
    alpha: float = 0.05,
) -> float:
    """Return the Gaussian random-intercept power the model tends to.

    For small ``tau`` and large ``m`` the summary of an arm with
    ``g_a = g(b0 + b1 a)`` is nearly normal with the between-cluster
    standard deviation ``g'(eta_a) tau`` (``g_a (1 - g_a) tau`` for binary
    readings, ``g_a tau`` for counts) and the within-cluster variance
    ``v(g_a)`` per reading. The two arms are averaged to the common
    components of :func:`uncertis.measurement.design.cluster_treatment_power`, which is
    evaluated at the difference ``g_1 - g_0``.

    Args:
        kind: ``"binary"`` or ``"count"``.
        baseline: Intercept ``b0``.
        effect: Treatment effect ``b1``.
        sigma_cluster: Standard deviation ``tau``.
        size: Readings per cluster ``m``.
        clusters_per_arm: Clusters per arm, at least 2.
        alpha: Two-sided level.

    Returns:
        The Gaussian power.

    Raises:
        ValueError: If an argument is outside its domain or the within
            variance is zero.

    References:
        [EQ-MEAS-PLAN-103], [EQ-MEAS-PLAN-009].

    """
    name = _kind(kind)
    b0 = require_finite_real(baseline, name="baseline")
    b1 = require_finite_real(effect, name="effect")
    tau = _nonneg(sigma_cluster, "sigma_cluster")
    m = _count(size, "size", 1)
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    level = require_probability(alpha, name="alpha")
    g0 = _inverse_link(name, b0)
    g1 = _inverse_link(name, b1 + b0)
    slope0 = _reading_variance(name, g0) if name == "binary" else g0
    slope1 = _reading_variance(name, g1) if name == "binary" else g1
    between = 0.5 * ((slope0 * tau) ** 2 + (slope1 * tau) ** 2)
    within = 0.5 * (_reading_variance(name, g0) + _reading_variance(name, g1))
    return cluster_treatment_power(
        a,
        m,
        math.sqrt(between),
        math.sqrt(_positive(within, "within variance")),
        g1 - g0,
        alpha=level,
    )


@_equation("EQ-MEAS-PLAN-102")
def _inversion(
    rng: random.Random,
    mode: int,
    pmf_mode: float,
    up: Callable[[int], float],
    down: Callable[[int], float],
    low: int,
    high: int | None,
) -> int:
    """Draw from a unimodal pmf by inversion, visiting the mode first.

    The support is visited in the order mode, mode + 1, mode - 1, mode + 2,
    ...; any fixed order of the support gives an exact draw, and this one
    needs about one standard deviation of steps.

    Args:
        rng: Random generator; one uniform is consumed.
        mode: Start of the walk, a point of high probability.
        pmf_mode: Probability of ``mode``.
        up: ``k -> pmf(k + 1) / pmf(k)``.
        down: ``k -> pmf(k - 1) / pmf(k)``.
        low: Smallest support point.
        high: Largest support point, or ``None`` for no bound.

    Returns:
        The drawn integer.

    References:
        [EQ-MEAS-PLAN-102].

    """
    u = rng.random()
    cum = pmf_mode
    if u < cum:
        return mode
    kh = kl = last = mode
    ph = pl = pmf_mode
    while True:
        moved = False
        if high is None or kh < high:
            ph *= up(kh)
            kh += 1
            cum += ph
            last = kh
            moved = True
            if u < cum:
                return kh
        if kl > low:
            pl *= down(kl)
            kl -= 1
            cum += pl
            last = kl
            moved = True
            if u < cum:
                return kl
        if not moved or (ph + pl) < 1e-18:
            return last


@_equation("EQ-MEAS-PLAN-102")
def _draw_binomial(rng: random.Random, n: int, p: float) -> int:
    """Draw a binomial ``(n, p)`` total by inversion.

    Args:
        rng: Random generator.
        n: Number of readings.
        p: Event probability.

    Returns:
        The total.

    References:
        [EQ-MEAS-PLAN-102].

    """
    if p <= 0.0:
        rng.random()
        return 0
    if p >= 1.0:
        rng.random()
        return n
    mode = min(n, int((n + 1) * p))
    logp = (
        math.lgamma(n + 1.0)
        - math.lgamma(mode + 1.0)
        - math.lgamma(n - mode + 1.0)
        + mode * math.log(p)
        + (n - mode) * math.log1p(-p)
    )
    odds = p / (1.0 - p)

    def up(k: int) -> float:
        """Return ``pmf(k + 1) / pmf(k)``.

        Args:
            k: Current total.

        Returns:
            ``(n - k) p / ((k + 1) (1 - p))``.

        References:
            [EQ-MEAS-PLAN-102].

        """
        return (n - k) / (k + 1.0) * odds

    def down(k: int) -> float:
        """Return ``pmf(k - 1) / pmf(k)``.

        Args:
            k: Current total.

        Returns:
            ``k (1 - p) / ((n - k + 1) p)``.

        References:
            [EQ-MEAS-PLAN-102].

        """
        return k / (n - k + 1.0) / odds

    return _inversion(rng, mode, math.exp(logp), up, down, 0, n)


@_equation("EQ-MEAS-PLAN-102")
def _draw_poisson(rng: random.Random, mean: float) -> int:
    """Draw a Poisson total by inversion.

    Args:
        rng: Random generator.
        mean: Poisson mean.

    Returns:
        The total.

    References:
        [EQ-MEAS-PLAN-102].

    """
    if mean < 1e-300:
        rng.random()
        return 0
    mode = int(mean)
    logp = mode * math.log(mean) - mean - math.lgamma(mode + 1.0)

    def up(k: int) -> float:
        """Return ``pmf(k + 1) / pmf(k)``.

        Args:
            k: Current total.

        Returns:
            ``mean / (k + 1)``.

        References:
            [EQ-MEAS-PLAN-102].

        """
        return mean / (k + 1.0)

    def down(k: int) -> float:
        """Return ``pmf(k - 1) / pmf(k)``.

        Args:
            k: Current total.

        Returns:
            ``k / mean``.

        References:
            [EQ-MEAS-PLAN-102].

        """
        return k / mean

    return _inversion(rng, mode, math.exp(logp), up, down, 0, None)


@_equation("EQ-MEAS-PLAN-102")
def _draw_summary(
    rng: random.Random, kind: str, eta: float, tau: float, m: int
) -> float:
    """Draw one cluster proportion or rate.

    Args:
        rng: Random generator.
        kind: ``"binary"`` or ``"count"``.
        eta: Link-scale mean of the cluster.
        tau: Standard deviation of the cluster effect.
        m: Readings per cluster.

    Returns:
        ``Y / m``.

    References:
        [EQ-MEAS-PLAN-102].

    """
    u = rng.gauss(0.0, tau) if tau > 0.0 else 0.0
    g = _inverse_link(kind, eta + u)
    if kind == "binary":
        return _draw_binomial(rng, m, g) / m
    return _draw_poisson(rng, m * g) / m


@_equation("EQ-MEAS-PLAN-101")
def _mean_var(values: list[float]) -> tuple[float, float]:
    """Return the sample mean and unbiased variance.

    Args:
        values: At least two numbers.

    Returns:
        ``(mean, variance)``.

    References:
        [EQ-MEAS-PLAN-101].

    """
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var


@_equation("EQ-MEAS-PLAN-101")
def _statistic(
    test: str, control: list[float], treated: list[float]
) -> tuple[float, float] | None:
    """Return the difference of the means and its standard error.

    Args:
        test: ``"t"`` (pooled variance) or ``"wald"`` (unpooled).
        control: Control summaries.
        treated: Treated summaries.

    Returns:
        ``(difference, standard error)``, or ``None`` when the standard
        error is zero.

    References:
        [EQ-MEAS-PLAN-101].

    """
    n0, n1 = len(control), len(treated)
    m0, v0 = _mean_var(control)
    m1, v1 = _mean_var(treated)
    if test == "t":
        pooled = ((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2)
        se2 = pooled * (1.0 / n0 + 1.0 / n1)
    else:
        se2 = v0 / n0 + v1 / n1
    if se2 <= 0.0:
        return None
    return m1 - m0, math.sqrt(se2)


@_equation("EQ-MEAS-PLAN-102")
def _fourth_se(values: list[float]) -> tuple[float, float]:
    """Return the sample variance and its standard error.

    Args:
        values: Simulated summaries.

    Returns:
        ``(variance, se)`` with ``se^2 = (m4 - s^4 (N - 3) / (N - 1)) / N``.

    References:
        [EQ-MEAS-PLAN-102].

    """
    n = len(values)
    mean, var = _mean_var(values)
    m4 = math.fsum((v - mean) ** 4 for v in values) / n
    inner = m4 - var * var * (n - 3.0) / (n - 1.0)
    return var, math.sqrt(max(inner, 0.0) / n)


@_equation("EQ-MEAS-PLAN-010")
@_equation("EQ-MEAS-PLAN-102")
@_scientific_method(
    "uncertis.simulate_cluster_response_power",
    operation="measurement.design.cluster_power",
)
def simulate_cluster_response_power(
    kind: str,
    baseline: float,
    effect: float,
    sigma_cluster: float,
    size: int,
    clusters_per_arm: int,
    *,
    test: str = "t",
    alpha: float = 0.05,
    replications: int = 2000,
    seed: int = 0,
    order: int = 48,
) -> ClusterResponsePowerRun:
    """Simulate the power of a cluster-level test of the treatment effect.

    Each data set draws ``a`` control and ``a`` treated clusters with the
    link-scale mean ``b0 + b1 arm + u`` and ``u ~ N(0, tau^2)``, a binomial
    or Poisson cluster total and the summary ``Y / m``, then tests the
    difference of the arm means with the pooled t test (``2a - 2`` degrees of
    freedom, Student-t critical value) or the Wald test (unpooled variances,
    normal critical value). With ``b1 = 0`` the rejection rate is the size.

    Args:
        kind: ``"binary"`` or ``"count"``.
        baseline: Intercept ``b0`` on the link scale.
        effect: Treatment effect ``b1`` on the link scale.
        sigma_cluster: Standard deviation ``tau`` of the cluster effect.
        size: Readings per cluster ``m``.
        clusters_per_arm: Clusters per arm ``a``, at least 2.
        test: ``"t"`` or ``"wald"``.
        alpha: Two-sided level.
        replications: Number of data sets, at least 10.
        seed: Seed of ``random.Random``.
        order: Quadrature nodes of the reported marginal difference.

    Returns:
        The rejection rate with its Monte Carlo error, the estimate of the
        arm difference and the moments of the simulated summaries.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-102], [EQ-MEAS-PLAN-010].

    """
    name = _kind(kind)
    which = _test(test)
    b0 = require_finite_real(baseline, name="baseline")
    b1 = require_finite_real(effect, name="effect")
    tau = _nonneg(sigma_cluster, "sigma_cluster")
    m = _count(size, "size", 1)
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    level = require_probability(alpha, name="alpha")
    reps = _count(replications, "replications", 10)
    ctrl, trt = _arm_moments(name, b0, b1, tau, m, _order(order))
    if which == "t":
        critical = float(StudentT(2 * a - 2).quantile(1.0 - level / 2.0))
    else:
        critical = NormalDist().inv_cdf(1.0 - level / 2.0)
    rng = seeded_generator(seed)
    rejections = failures = 0
    diffs: list[float] = []
    pooled0: list[float] = []
    pooled1: list[float] = []
    for _ in range(reps):
        control = [_draw_summary(rng, name, b0, tau, m) for _ in range(a)]
        treated = [_draw_summary(rng, name, b0 + b1, tau, m) for _ in range(a)]
        pooled0.extend(control)
        pooled1.extend(treated)
        stat = _statistic(which, control, treated)
        diffs.append(math.fsum(treated) / a - math.fsum(control) / a)
        if stat is None:
            failures += 1
        elif abs(stat[0] / stat[1]) > critical:
            rejections += 1
    mean_diff, var_diff = _mean_var(diffs)
    var0, se0 = _fourth_se(pooled0)
    var1, se1 = _fourth_se(pooled1)
    label = f"{name} cluster summaries, {which} test"
    return ClusterResponsePowerRun(
        power=_summarize(label, rejections, failures, reps, seed),
        kind=name,
        test=which,
        effect=b1,
        marginal_difference=trt.mean - ctrl.mean,
        mean_difference=mean_diff,
        difference_mcse=math.sqrt(var_diff / reps),
        summary_means=(
            math.fsum(pooled0) / len(pooled0),
            math.fsum(pooled1) / len(pooled1),
        ),
        summary_variances=(var0, var1),
        variance_mcse=(se0, se1),
    )
