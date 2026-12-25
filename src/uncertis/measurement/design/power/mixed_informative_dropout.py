"""Informative dropout in the power simulation of an unbalanced mixed model.

:mod:`uncertis.measurement.design.power.mixed_unbalanced` simulates the treatment
contrast of a two-arm random-intercept design in which a visit is lost with a
probability that depends only on what was already seen (missing at random). Real
campaigns also lose runs because of the value they would have shown, for instance a
sensor that is taken out of service when it reads high. This module adds that case, a
selection model with missingness not at random (MNAR), and keeps the analysis of the
existing module, the restricted maximum likelihood (REML) fit that assumes MAR
[EQ-MEAS-PLAN-080], [EQ-MEAS-PLAN-081].

**Selection model (derived here).** After visit ``j - 1`` was observed with
response ``y_{j-1}``, the unit is lost before visit ``j`` (and stays lost)
with probability ``expit(a + b y_{j-1} + g y_j + c arm)``, where ``y_j`` is the
response the unit *would* show at visit ``j``. For ``g = 0`` the rule is the
MAR rule of :class:`uncertis.measurement.design.MarDropout`; for ``g != 0`` the
missingness depends on the unobserved current outcome, so a likelihood
analysis that ignores the mechanism is biased in general. The simulation
reports the power of the arm contrast, the mean estimate of the contrast, its
bias against the true value with a Monte Carlo standard error, and the
retained sample size.

**Exact references (derived here).** The probability that visit ``v`` is
observed is the integral over the cluster effect and the visit errors of the
product of the retention probabilities. It is evaluated by Gauss-Hermite
quadrature over the cluster effect and a transfer recursion over the visit
errors, so that the seeded retained size can be compared with an exact mean
and variance [EQ-MEAS-PLAN-080]. With ``g = 0`` the simulation reproduces
:func:`uncertis.measurement.design.simulate_unbalanced_mixed_power` with the same seed
exactly, because the draws are consumed in the same order and the next
response is drawn only when the rule needs it [EQ-MEAS-PLAN-081].

The random-number stream is ``random.Random(seed)``. A fit that raises, does
not converge or has a non-positive standard error counts as a failure and as
a non-rejection, as in the module for MAR dropout.

References:
    [EQ-MEAS-PLAN-072], [EQ-MEAS-PLAN-073], [EQ-MEAS-PLAN-080],
    [EQ-MEAS-PLAN-081].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import non_negative_real as _nonneg
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.core._scalar import logistic as _expit
from uncertis.measurement.design.power.mixed_unbalanced import (
    MarDropout,
    UnbalancedPowerRun,
    _check_design,
    _known_analysis,
    _reml_analysis,
    _row,
)
from uncertis.measurement.design.power.spending_cost import _summarize
from uncertis.uq.modeling import gauss_hermite

__all__ = [
    "InformativeDropout",
    "InformativeDropoutRun",
    "RetainedSize",
    "expected_retained_size",
    "observation_probabilities",
    "simulate_informative_dropout_power",
]

_ANALYSES = ("reml", "known")
_DENOMINATORS = ("asymptotic", "satterthwaite")
_MAX_ORDER = 80


@dataclass(frozen=True)
class InformativeDropout:
    """A monotone dropout that may depend on the current unobserved response.

    The unit is lost before visit ``j`` with probability
    ``expit(intercept + slope y_{j-1} + current_slope y_j + arm_shift arm)``,
    where ``y_{j-1}`` is the last observed response and ``y_j`` the response
    the unit would show at visit ``j`` (derived here). With
    ``current_slope = 0`` this is the missing-at-random rule of
    :class:`uncertis.measurement.design.MarDropout`.

    Args:
        intercept: Logit of the loss probability at zero responses in the
            control arm.
        slope: Change of the logit per unit of the last observed response.
        arm_shift: Change of the logit in the treated arm.
        current_slope: Change of the logit per unit of the unobserved
            current response; zero gives missingness at random.

    References:
        [EQ-MEAS-PLAN-080].

    """

    intercept: float
    slope: float = 0.0
    arm_shift: float = 0.0
    current_slope: float = 0.0

    @_equation("EQ-MEAS-PLAN-080")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is not a finite real number.

        References:
            [EQ-MEAS-PLAN-080]. No mathematical equation is evaluated.

        """
        require_finite_real(self.intercept, name="intercept")
        require_finite_real(self.slope, name="slope")
        require_finite_real(self.arm_shift, name="arm_shift")
        require_finite_real(self.current_slope, name="current_slope")

    @property
    @_equation("EQ-MEAS-PLAN-080")
    def informative(self) -> bool:
        """Return whether the loss depends on the current unobserved response.

        Returns:
            ``True`` when ``current_slope`` is not zero.

        References:
            [EQ-MEAS-PLAN-080]. No mathematical equation is evaluated.

        """
        return self.current_slope != 0.0

    @_equation("EQ-MEAS-PLAN-080")
    @_scientific_method(
        "uncertis.informative_dropout.probability",
        operation="stats.inference.dropout_probability",
    )
    def probability(
        self, last_response: float, current_response: float, arm: int
    ) -> float:
        """Return the probability of being lost before the current visit.

        Args:
            last_response: The last observed response ``y_{j-1}``.
            current_response: The response ``y_j`` the unit would show.
            arm: ``0`` for control, ``1`` for treated.

        Returns:
            ``expit(intercept + slope y_{j-1} + current_slope y_j +
            arm_shift arm)``; the current response enters only when
            ``current_slope`` is not zero.

        References:
            [EQ-MEAS-PLAN-080].

        """
        z = self.intercept + self.slope * last_response
        if self.current_slope != 0.0:
            z += self.current_slope * current_response
        z += self.arm_shift * arm
        return _expit(z)

    @_equation("EQ-MEAS-PLAN-080")
    def as_mar(self) -> MarDropout:
        """Return the equal missing-at-random rule.

        Returns:
            The :class:`uncertis.measurement.design.MarDropout` with the same intercept,
            slope and arm shift.

        Raises:
            ValueError: If ``current_slope`` is not zero.

        References:
            [EQ-MEAS-PLAN-080]. No mathematical equation is evaluated.

        """
        if self.informative:
            raise ValueError("a rule with current_slope != 0 is not missing at random")
        return MarDropout(self.intercept, self.slope, self.arm_shift)


@_equation("EQ-MEAS-PLAN-080")
def _order(value: int) -> int:
    """Return a Gauss-Hermite order between 2 and 80.

    Args:
        value: Candidate order.

    Returns:
        The order.

    Raises:
        ValueError: If it is not an integer in the range.

    References:
        [EQ-MEAS-PLAN-080]. No mathematical equation is evaluated.

    """
    order = _count(value, "order", 2)
    if order > _MAX_ORDER:
        raise ValueError(f"order must be at most {_MAX_ORDER}")
    return order


@_equation("EQ-MEAS-PLAN-080")
@_scientific_method(
    "uncertis.observation_probabilities",
    operation="measurement.design.retention_probability",
)
def observation_probabilities(
    planned_visits: int,
    arm: int,
    rule: InformativeDropout,
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    trend: float = 0.0,
    order: int = 32,
) -> tuple[float, ...]:
    """Return ``P(visit v is observed)`` for ``v = 0, ..., planned_visits - 1``.

    With ``y_v = effect arm + trend v + u + e_v`` (``u`` the cluster effect,
    ``e_v`` independent visit errors) the probability of reaching visit ``v``
    is ``E[prod_{k=1..v} (1 - p_k)]`` with ``p_k`` the loss probability of
    :class:`InformativeDropout` at step ``k`` (derived here). The expectation
    is a Gauss-Hermite rule over ``u`` and, for each ``u``, a transfer
    recursion over the Gauss-Hermite nodes of the visit errors, which is
    exact for polynomial integrands and converges quickly for the smooth
    logistic function.

    Args:
        planned_visits: Planned visits of the cluster, at least one.
        arm: ``0`` or ``1``.
        rule: The dropout rule.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm contrast.
        trend: True slope per planned visit.
        order: Number of Gauss-Hermite nodes per dimension, 2 to 80.

    Returns:
        The probabilities; the first is one.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-080].

    """
    n = _count(planned_visits, "planned_visits", 1)
    if arm not in (0, 1):
        raise ValueError("arm must be 0 or 1")
    if not isinstance(rule, InformativeDropout):
        raise ValueError("rule must be an InformativeDropout")
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    delta = require_finite_real(effect, name="effect")
    slope = require_finite_real(trend, name="trend")
    m = _order(order)
    z, w = gauss_hermite(m)
    if sb > 0.0:
        shifts = [(sb * zu, wu) for zu, wu in zip(z, w, strict=True)]
    else:
        shifts = [(0.0, 1.0)]
    reach = [0.0] * n
    reach[0] = 1.0
    for u, wu in shifts:
        alpha = list(w)
        for v in range(1, n):
            before = delta * arm + slope * (v - 1) + u
            now = delta * arm + slope * v + u
            nxt = []
            for jn in range(m):
                y_now = now + sw * z[jn]
                total = math.fsum(
                    alpha[jo]
                    * (1.0 - rule.probability(before + sw * z[jo], y_now, arm))
                    for jo in range(m)
                )
                nxt.append(w[jn] * total)
            alpha = nxt
            reach[v] += wu * math.fsum(alpha)
    return tuple(reach)


@dataclass(frozen=True)
class RetainedSize:
    """Exact mean and variance of the number of retained observations.

    Args:
        mean: ``E[total retained observations]``.
        variance: Variance of the total, clusters being independent.
        planned: Observations of the complete design.

    References:
        [EQ-MEAS-PLAN-080].

    """

    mean: float
    variance: float
    planned: int


@_equation("EQ-MEAS-PLAN-080")
@_scientific_method(
    "uncertis.expected_retained_size",
    operation="measurement.design.retained_sample_size",
)
def expected_retained_size(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    rule: InformativeDropout,
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    trend: float = 0.0,
    order: int = 32,
) -> RetainedSize:
    """Return the exact mean and variance of the retained sample size.

    The retained count of a cluster is ``K = sum_v 1[visit v observed]`` and
    the loss is monotone, so ``E[K] = sum_v P_v`` and ``E[K^2] = sum_v
    (2 v + 1) P_v`` with ``P_v`` from :func:`observation_probabilities`
    (derived here); clusters are independent, so the variances add.

    Args:
        sizes_control: Planned visits of each control cluster.
        sizes_treated: Planned visits of each treated cluster.
        rule: The dropout rule.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm contrast.
        trend: True slope per planned visit.
        order: Gauss-Hermite nodes per dimension.

    Returns:
        The mean and variance of the total retained size.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-080].

    """
    control, treated = _check_design(sizes_control, sizes_treated)
    cache: dict[tuple[int, int], tuple[float, ...]] = {}
    mean = var = 0.0
    for arm, sizes in ((0, control), (1, treated)):
        for n in sizes:
            if (n, arm) not in cache:
                cache[(n, arm)] = observation_probabilities(
                    n,
                    arm,
                    rule,
                    sigma_between,
                    sigma_within,
                    effect,
                    trend=trend,
                    order=order,
                )
            p = cache[(n, arm)]
            first = math.fsum(p)
            second = math.fsum((2 * v + 1) * pv for v, pv in enumerate(p))
            mean += first
            var += second - first * first
    return RetainedSize(mean, var, sum(control) + sum(treated))


@dataclass(frozen=True)
class InformativeDropoutRun:
    """Result of a simulated power study under informative dropout.

    Args:
        run: The power, mean estimate and retained size, as for the
            missing-at-random simulation.
        bias: ``mean_estimate - effect``, the bias of the arm contrast under
            the analysis that assumes missingness at random.
        bias_mcse: Monte Carlo standard error of ``bias``.
        retained_mcse: Monte Carlo standard error of
            ``run.mean_observations``.
        retained_fraction: ``run.mean_observations / run.planned_observations``.
        rule: The dropout rule simulated, or ``None`` for complete data.

    References:
        [EQ-MEAS-PLAN-081].

    """

    run: UnbalancedPowerRun
    bias: float
    bias_mcse: float
    retained_mcse: float
    retained_fraction: float
    rule: InformativeDropout | None


@_equation("EQ-MEAS-PLAN-080")
def _draw_informative_dataset(
    rng: random.Random,
    control: Sequence[int],
    treated: Sequence[int],
    sb: float,
    sw: float,
    effect: float,
    trend: float,
    rule: InformativeDropout | None,
) -> tuple[list[tuple[int, list[int]]], list[tuple[float, float, float]], list[float]]:
    """Draw one data set with unequal clusters and an informative dropout.

    The draws of a cluster are, for each visit, the response and then the
    uniform deciding the loss before the next visit. When the rule depends
    on the next response, that response is drawn before the uniform and kept
    for the next visit if the unit stays, so a rule with ``current_slope = 0``
    consumes the stream exactly as the missing-at-random simulation.

    Args:
        rng: Random generator.
        control: Planned visits per control cluster.
        treated: Planned visits per treated cluster.
        sb: Between-cluster standard deviation.
        sw: Within-cluster standard deviation.
        effect: Arm contrast.
        trend: Slope per visit.
        rule: The dropout rule, or ``None`` for complete data.

    Returns:
        ``(clusters, rows, y)``: arm and observed visit indices of each
        cluster, and the design rows and responses in cluster order.

    References:
        [EQ-MEAS-PLAN-080].

    """
    clusters: list[tuple[int, list[int]]] = []
    rows: list[tuple[float, float, float]] = []
    y: list[float] = []
    for arm, sizes in ((0, control), (1, treated)):
        for planned in sizes:
            shift = rng.gauss(0.0, sb)
            seen: list[int] = []
            pending: float | None = None
            for visit in range(planned):
                if pending is None:
                    value = effect * arm + trend * visit + shift + rng.gauss(0.0, sw)
                else:
                    value, pending = pending, None
                seen.append(visit)
                rows.append(_row(arm, visit))
                y.append(value)
                if rule is not None and visit < planned - 1:
                    ahead = 0.0
                    if rule.informative:
                        ahead = (
                            effect * arm
                            + trend * (visit + 1)
                            + shift
                            + rng.gauss(0.0, sw)
                        )
                        pending = ahead
                    if rng.random() < rule.probability(value, ahead, arm):
                        break
            clusters.append((arm, seen))
    return clusters, rows, y


@_equation("EQ-MEAS-PLAN-010")
@_equation("EQ-MEAS-PLAN-073")
@_equation("EQ-MEAS-PLAN-081")
@_scientific_method(
    "uncertis.simulate_informative_dropout_power",
    operation="measurement.design.dropout_power",
)
def simulate_informative_dropout_power(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    trend: float = 0.0,
    dropout: InformativeDropout | None = None,
    analysis: str = "reml",
    denominator_df: str = "asymptotic",
    alpha: float = 0.05,
    replications: int = 500,
    seed: int = 0,
) -> InformativeDropoutRun:
    """Simulate power and bias of the arm contrast under informative dropout.

    Each replication draws ``y = effect arm + trend visit + u_cluster + e``,
    deletes visits by the :class:`InformativeDropout` selection model and
    analyses the retained data as if the loss were at random:
    ``analysis="reml"`` by the REML fit with the normal or Satterthwaite t
    reference, ``analysis="known"`` by the GLS z test with the true variance
    components. A failed analysis counts as a non-rejection. With
    ``current_slope = 0`` and the same seed the result equals that of
    :func:`uncertis.measurement.design.simulate_unbalanced_mixed_power` with the
    corresponding :class:`uncertis.measurement.design.MarDropout` (derived here).

    Args:
        sizes_control: Planned visits of each control cluster (at least two
            clusters, each at least one visit).
        sizes_treated: Planned visits of each treated cluster.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm contrast; zero estimates the false-positive rate.
        trend: True slope per planned visit.
        dropout: The :class:`InformativeDropout` rule, or ``None``.
        analysis: ``"reml"`` or ``"known"``.
        denominator_df: ``"asymptotic"`` or ``"satterthwaite"`` (REML only).
        alpha: Two-sided level.
        replications: Number of simulated data sets, at least 10.
        seed: Seed of the generator.

    Returns:
        The power, the bias of the contrast and the retained size, each with
        its Monte Carlo standard error.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-081], [EQ-MEAS-PLAN-073], [EQ-MEAS-PLAN-010].

    """
    control, treated = _check_design(sizes_control, sizes_treated)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    delta = require_finite_real(effect, name="effect")
    slope = require_finite_real(trend, name="trend")
    level = require_probability(alpha, name="alpha")
    reps = _count(replications, "replications", 10)
    if analysis not in _ANALYSES:
        raise ValueError(f"analysis must be one of {_ANALYSES}")
    if denominator_df not in _DENOMINATORS:
        raise ValueError(f"denominator_df must be one of {_DENOMINATORS}")
    if dropout is not None and not isinstance(dropout, InformativeDropout):
        raise ValueError("dropout must be an InformativeDropout or None")
    rng = seeded_generator(seed)
    critical = NormalDist().inv_cdf(1.0 - level / 2.0)
    rejections = failures = 0
    counts: list[int] = []
    estimates: list[float] = []
    for _ in range(reps):
        clusters, rows, y = _draw_informative_dataset(
            rng, control, treated, sb, sw, delta, slope, dropout
        )
        counts.append(len(y))
        if analysis == "known":
            est, se = _known_analysis(clusters, y, sb * sb, sw * sw)
            estimates.append(est)
            if abs(est / se) > critical:
                rejections += 1
            continue
        fitted = _reml_analysis(clusters, rows, y, denominator_df)
        if fitted is None:
            failures += 1
            continue
        estimates.append(fitted[0])
        if fitted[2] < level:
            rejections += 1
    mean = math.fsum(estimates) / len(estimates) if estimates else math.nan
    mcse = _mean_mcse(estimates, mean)
    kept = math.fsum(counts) / reps
    summary = _summarize(
        f"power of the {analysis} arm contrast under informative dropout",
        rejections,
        failures,
        reps,
        seed,
    )
    planned = sum(control) + sum(treated)
    run = UnbalancedPowerRun(summary, analysis, mean, mcse, kept, planned, delta)
    return InformativeDropoutRun(
        run,
        mean - delta,
        mcse,
        _mean_mcse([float(c) for c in counts], kept),
        kept / planned,
        dropout,
    )


@_equation("EQ-MEAS-PLAN-010")
def _mean_mcse(values: Sequence[float], mean: float) -> float:
    """Return the standard error of the mean of ``values``.

    Args:
        values: The sample.
        mean: Its mean.

    Returns:
        ``sqrt(s^2 / n)``, or ``nan`` for fewer than two values.

    References:
        [EQ-MEAS-PLAN-010].

    """
    if len(values) < 2:
        return math.nan
    var = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var / len(values))
