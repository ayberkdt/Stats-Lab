"""Power by simulation for an unbalanced random-intercept design with dropout.

The balanced planning formulas of :mod:`uncertis.measurement.design.power.spending_cost`
assume the same number of runs in every cluster and no loss of data. This module
simulates the power of the treatment contrast of a two-arm longitudinal design in which

- clusters (subjects) have unequal planned numbers of visits;
- visits are lost by a monotone dropout whose probability depends only on
  data that were observed (missing at random, MAR): the logit of dropping out
  before visit ``j + 1`` is ``a + b y_j + c arm`` for the observed response
  ``y_j`` of visit ``j`` [EQ-MEAS-PLAN-072];
- the data are analysed by the existing restricted maximum likelihood fit
  :func:`uncertis.stats.inference.fit_linear_mixed_model` with the fixed effects
  ``(1, arm, visit)`` and the arm coefficient as the contrast (the
  likelihood analysis is valid under MAR, so the estimate stays unbiased,
  which the simulation reports as ``mean_estimate``) [EQ-MEAS-PLAN-073].

Two references are exact. With the variance components known, the
generalized least squares (GLS) estimate of the contrast has the closed-form
variance ``c' (sum_i X_i' V_i^-1 X_i)^-1 c`` with ``V_i = sigma_w^2 I +
sigma_b^2 1 1'``, and the two-sided z test has an exact power for any
unbalanced complete design [EQ-MEAS-PLAN-072] (derived here from the
Sherman-Morrison inverse of ``V_i``; the tests check it against the dense
inverse of the full covariance matrix). ``analysis="known"`` simulates that
test, so that the simulation machinery can be checked against it, and for a
balanced design the REML analysis is compared with the exact power of the
cluster-mean t test, :func:`uncertis.measurement.design.cluster_treatment_power`.

Choices where the references are silent (derived here): the visit covariate
is the planned visit index ``0, 1, ...``; the first visit is always observed;
a fit that raises, does not converge or has a non-positive standard error is
counted as a failure and as a non-rejection, as in
:class:`uncertis.measurement.design.SimulatedPower`; the random-number stream is
``random.Random(seed)``.

References:
    [EQ-MEAS-PLAN-009], [EQ-MEAS-PLAN-010], [EQ-MEAS-PLAN-072],
    [EQ-MEAS-PLAN-073], [EQ-LMM-001], [EQ-LMM-004].

"""

from __future__ import annotations

import math
import random
import warnings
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
from uncertis.measurement.design.power.spending_cost import SimulatedPower, _summarize
from uncertis.numerics.linalg import Matrix, inverse_spd
from uncertis.stats.inference import (
    MixedModelConvergenceWarning,
    fit_linear_mixed_model,
    random_effect,
)

__all__ = [
    "MarDropout",
    "UnbalancedPowerRun",
    "simulate_unbalanced_mixed_power",
    "unbalanced_contrast_variance",
    "unbalanced_known_variance_power",
]

_ANALYSES = ("reml", "known")
_DENOMINATORS = ("asymptotic", "satterthwaite")
_COLUMNS = 3


@dataclass(frozen=True)
class MarDropout:
    """A monotone dropout that depends on the last observed response.

    After visit ``j`` has been observed with response ``y_j`` the unit
    leaves the study before visit ``j + 1`` with probability
    ``expit(intercept + slope y_j + arm_shift arm)``. Only observed data
    enter, so the missingness is at random.

    Args:
        intercept: Logit of the dropout probability at ``y_j = 0`` in the
            control arm.
        slope: Change of the logit per unit of the last observed response.
        arm_shift: Change of the logit in the treated arm.

    References:
        [EQ-MEAS-PLAN-072].

    """

    intercept: float
    slope: float = 0.0
    arm_shift: float = 0.0

    @_equation("EQ-MEAS-PLAN-072")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is not a finite real number.

        References:
            [EQ-MEAS-PLAN-072]. No mathematical equation is evaluated.

        """
        require_finite_real(self.intercept, name="intercept")
        require_finite_real(self.slope, name="slope")
        require_finite_real(self.arm_shift, name="arm_shift")

    @_equation("EQ-MEAS-PLAN-072")
    def probability(self, last_response: float, arm: int) -> float:
        """Return the probability of leaving before the next visit.

        Args:
            last_response: The last observed response ``y_j``.
            arm: ``0`` for control, ``1`` for treated.

        Returns:
            ``1 / (1 + exp(-(intercept + slope y_j + arm_shift arm)))``.

        References:
            [EQ-MEAS-PLAN-072].

        """
        z = self.intercept + self.slope * last_response + self.arm_shift * arm
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)


@dataclass(frozen=True)
class UnbalancedPowerRun:
    """The result of a simulated unbalanced-design power study.

    Args:
        power: The simulated rejection probability with its Monte Carlo
            standard error, Wilson interval and failure counts.
        analysis: ``"reml"`` or ``"known"``.
        mean_estimate: Mean of the estimated arm contrast over the
            replications whose analysis succeeded.
        estimate_mcse: Monte Carlo standard error of ``mean_estimate``.
        mean_observations: Mean number of retained observations per data
            set.
        planned_observations: Number of observations of the complete design.
        effect: True arm contrast.

    References:
        [EQ-MEAS-PLAN-072], [EQ-MEAS-PLAN-073].

    """

    power: SimulatedPower
    analysis: str
    mean_estimate: float
    estimate_mcse: float
    mean_observations: float
    planned_observations: int
    effect: float


@_equation("EQ-MEAS-PLAN-072")
def _sizes(values: Sequence[int], name: str) -> tuple[int, ...]:
    """Return the planned visit counts of one arm.

    Args:
        values: Visits per cluster.
        name: Argument name for the error message.

    Returns:
        The counts as a tuple.

    Raises:
        ValueError: If there are fewer than two clusters or a count is not
            an integer of at least one.

    References:
        [EQ-MEAS-PLAN-072]. No mathematical equation is evaluated.

    """
    out = tuple(_count(v, name, 1) for v in values)
    if len(out) < 2:
        raise ValueError(f"{name} must list at least two clusters")
    return out


@_equation("EQ-MEAS-PLAN-072")
def _check_design(
    control: Sequence[int], treated: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return both arms' counts, checked to leave a fittable design.

    Args:
        control: Visits per control cluster.
        treated: Visits per treated cluster.

    Returns:
        The two tuples.

    Raises:
        ValueError: If an arm is too small or no cluster has two visits
            (the visit effect would not be estimable).

    References:
        [EQ-MEAS-PLAN-072]. No mathematical equation is evaluated.

    """
    a = _sizes(control, "sizes_control")
    b = _sizes(treated, "sizes_treated")
    if max(a + b) < 2:
        raise ValueError("at least one cluster needs two visits")
    return a, b


@_equation("EQ-MEAS-PLAN-073")
def _row(arm: int, visit: int) -> tuple[float, float, float]:
    """Return the fixed-effect row ``(1, arm, visit)``.

    Args:
        arm: ``0`` or ``1``.
        visit: Planned visit index.

    Returns:
        The row.

    References:
        [EQ-MEAS-PLAN-073]. No mathematical equation is evaluated.

    """
    return (1.0, float(arm), float(visit))


@_equation("EQ-MEAS-PLAN-072")
def _information(
    clusters: Sequence[tuple[int, Sequence[int]]],
    sb2: float,
    sw2: float,
) -> Matrix:
    """Return ``sum_i X_i' V_i^-1 X_i`` for clusters of visit indices.

    Args:
        clusters: ``(arm, visits)`` per cluster; ``visits`` are the observed
            planned visit indices.
        sb2: Between-cluster variance.
        sw2: Within-cluster variance, positive.

    Returns:
        The ``3 x 3`` information matrix, using ``V^-1 = (I - c 1 1') /
        sigma_w^2`` with ``c = sigma_b^2 / (sigma_w^2 + n sigma_b^2)``.

    References:
        [EQ-MEAS-PLAN-072].

    """
    total = [[0.0] * _COLUMNS for _ in range(_COLUMNS)]
    for arm, visits in clusters:
        rows = [_row(arm, v) for v in visits]
        c = sb2 / (sw2 + len(rows) * sb2)
        colsum = [math.fsum(r[k] for r in rows) for k in range(_COLUMNS)]
        for i in range(_COLUMNS):
            for j in range(_COLUMNS):
                cross = math.fsum(r[i] * r[j] for r in rows)
                total[i][j] += (cross - c * colsum[i] * colsum[j]) / sw2
    return tuple(tuple(row) for row in total)


@_equation("EQ-MEAS-PLAN-072")
@_scientific_method(
    "uncertis.unbalanced_contrast_variance",
    operation="measurement.design.arm_contrast_variance",
)
def unbalanced_contrast_variance(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    sigma_between: float,
    sigma_within: float,
) -> float:
    """Return the GLS variance of the arm contrast of a complete design.

    The model is ``y = b0 + b1 arm + b2 visit + u_cluster + e`` with known
    variance components; the variance of ``b1`` is the ``(arm, arm)`` entry
    of ``(sum_i X_i' V_i^-1 X_i)^-1``.

    Args:
        sizes_control: Planned visits of each control cluster (at least two
            clusters).
        sizes_treated: Planned visits of each treated cluster (at least two
            clusters).
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.

    Returns:
        ``Var(b1_hat)``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-072].

    """
    control, treated = _check_design(sizes_control, sizes_treated)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = _positive(sigma_within, "sigma_within")
    clusters = [(0, range(n)) for n in control] + [(1, range(n)) for n in treated]
    info = _information(clusters, sb * sb, sw * sw)
    return float(inverse_spd(info)[1][1])


@_equation("EQ-MEAS-PLAN-072")
@_scientific_method(
    "uncertis.unbalanced_known_variance_power",
    operation="measurement.design.mixed_model_power",
)
def unbalanced_known_variance_power(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    alpha: float = 0.05,
) -> float:
    """Return the exact power of the known-variance z test of the contrast.

    ``power = Phi(delta / s - z) + Phi(-delta / s - z)`` with ``s`` the
    standard error of :func:`unbalanced_contrast_variance` and ``z`` the
    ``1 - alpha/2`` normal quantile; the design is complete (no dropout).

    Args:
        sizes_control: Planned visits of each control cluster.
        sizes_treated: Planned visits of each treated cluster.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm contrast ``delta``.
        alpha: Two-sided level.

    Returns:
        The power.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-072].

    """
    delta = require_finite_real(effect, name="effect")
    level = require_probability(alpha, name="alpha")
    se = math.sqrt(
        unbalanced_contrast_variance(
            sizes_control, sizes_treated, sigma_between, sigma_within
        )
    )
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - level / 2.0)
    return normal.cdf(delta / se - z) + normal.cdf(-delta / se - z)


@_equation("EQ-MEAS-PLAN-072")
def _draw_dataset(
    rng: random.Random,
    control: Sequence[int],
    treated: Sequence[int],
    sb: float,
    sw: float,
    effect: float,
    trend: float,
    dropout: MarDropout | None,
) -> tuple[list[tuple[int, list[int]]], list[tuple[float, float, float]], list[float]]:
    """Draw one data set with unequal clusters and a MAR dropout.

    Args:
        rng: Random generator.
        control: Planned visits per control cluster.
        treated: Planned visits per treated cluster.
        sb: Between-cluster standard deviation.
        sw: Within-cluster standard deviation.
        effect: Arm contrast.
        trend: Slope per visit.
        dropout: The dropout rule, or ``None`` for complete data.

    Returns:
        ``(clusters, rows, y)``: the arm and observed visit indices of each
        cluster, and the design rows and responses of all observations in
        cluster order.

    References:
        [EQ-MEAS-PLAN-072].

    """
    clusters: list[tuple[int, list[int]]] = []
    rows: list[tuple[float, float, float]] = []
    y: list[float] = []
    for arm, sizes in ((0, control), (1, treated)):
        for planned in sizes:
            shift = rng.gauss(0.0, sb)
            seen: list[int] = []
            for visit in range(planned):
                value = effect * arm + trend * visit + shift + rng.gauss(0.0, sw)
                seen.append(visit)
                rows.append(_row(arm, visit))
                y.append(value)
                if dropout is not None and visit < planned - 1:
                    if rng.random() < dropout.probability(value, arm):
                        break
            clusters.append((arm, seen))
    return clusters, rows, y


@_equation("EQ-MEAS-PLAN-072")
def _known_analysis(
    clusters: Sequence[tuple[int, Sequence[int]]],
    y: Sequence[float],
    sb2: float,
    sw2: float,
) -> tuple[float, float]:
    """Return the GLS arm contrast and its standard error, variances known.

    Args:
        clusters: ``(arm, observed visits)`` per cluster.
        y: Responses in cluster order.
        sb2: Between-cluster variance.
        sw2: Within-cluster variance.

    Returns:
        ``(estimate, standard_error)``.

    References:
        [EQ-MEAS-PLAN-072].

    """
    info = _information(clusters, sb2, sw2)
    rhs = [0.0] * _COLUMNS
    start = 0
    for arm, visits in clusters:
        n = len(visits)
        rows = [_row(arm, v) for v in visits]
        resp = y[start : start + n]
        start += n
        c = sb2 / (sw2 + n * sb2)
        colsum = [math.fsum(r[k] for r in rows) for k in range(_COLUMNS)]
        total = math.fsum(resp)
        for k in range(_COLUMNS):
            cross = math.fsum(r[k] * v for r, v in zip(rows, resp, strict=True))
            rhs[k] += (cross - c * colsum[k] * total) / sw2
    cov = inverse_spd(info)
    beta1 = math.fsum(cov[1][k] * rhs[k] for k in range(_COLUMNS))
    return beta1, math.sqrt(cov[1][1])


@_equation("EQ-LMM-004")
@_equation("EQ-MEAS-PLAN-073")
def _reml_analysis(
    clusters: Sequence[tuple[int, Sequence[int]]],
    rows: Sequence[tuple[float, float, float]],
    y: Sequence[float],
    denominator_df: str,
) -> tuple[float, float, float] | None:
    """Return the REML arm contrast, standard error and p-value.

    Args:
        clusters: ``(arm, observed visits)`` per cluster.
        rows: Design rows in cluster order.
        y: Responses in cluster order.
        denominator_df: ``"asymptotic"`` or ``"satterthwaite"``.

    Returns:
        ``(estimate, standard_error, p_value)``, or ``None`` when the fit
        fails (an error, no convergence or a non-positive standard error).

    References:
        [EQ-MEAS-PLAN-073], [EQ-LMM-004].

    """
    groups = [i for i, (_, visits) in enumerate(clusters) for _v in visits]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MixedModelConvergenceWarning)
            fit = fit_linear_mixed_model(
                rows,
                y,
                random_effect(groups),
                denominator_df=denominator_df,
            )
    except (ValueError, ArithmeticError, MixedModelConvergenceWarning):
        return None
    se = fit.standard_errors[1]
    p = fit.p_values[1]
    if not (fit.converged and se > 0.0 and math.isfinite(se) and math.isfinite(p)):
        return None
    return fit.coefficients[1], se, p


@_equation("EQ-MEAS-PLAN-010")
@_equation("EQ-MEAS-PLAN-072")
@_equation("EQ-MEAS-PLAN-073")
@_scientific_method(
    "uncertis.simulate_unbalanced_mixed_power",
    operation="measurement.design.arm_contrast_power",
)
def simulate_unbalanced_mixed_power(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    sigma_between: float,
    sigma_within: float,
    effect: float,
    *,
    trend: float = 0.0,
    dropout: MarDropout | None = None,
    analysis: str = "reml",
    denominator_df: str = "asymptotic",
    alpha: float = 0.05,
    replications: int = 500,
    seed: int = 0,
) -> UnbalancedPowerRun:
    """Simulate the power of the arm contrast of an unbalanced design.

    Each replication draws ``y = effect arm + trend visit + u_cluster + e``
    for clusters with the planned numbers of visits, deletes visits by the
    MAR dropout, and tests the arm coefficient two-sided at level
    ``alpha``: ``analysis="reml"`` by the REML fit with the t (Satterthwaite)
    or normal reference, ``analysis="known"`` by the GLS z test with the true
    variance components (whose exact complete-data power is
    :func:`unbalanced_known_variance_power`). A failed analysis counts as a
    non-rejection.

    Args:
        sizes_control: Planned visits of each control cluster (at least two
            clusters, each at least one visit).
        sizes_treated: Planned visits of each treated cluster.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True arm contrast; zero estimates the false-positive rate.
        trend: True slope per planned visit.
        dropout: The :class:`MarDropout` rule, or ``None`` for no dropout.
        analysis: ``"reml"`` or ``"known"``.
        denominator_df: ``"asymptotic"`` or ``"satterthwaite"`` (REML only).
        alpha: Two-sided level.
        replications: Number of simulated data sets, at least 10.
        seed: Seed of the generator.

    Returns:
        The power with its Monte Carlo error, the mean estimate of the
        contrast and the retained sample size.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-072], [EQ-MEAS-PLAN-073], [EQ-MEAS-PLAN-010].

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
    if dropout is not None and not isinstance(dropout, MarDropout):
        raise ValueError("dropout must be a MarDropout or None")
    rng = seeded_generator(seed)
    critical = NormalDist().inv_cdf(1.0 - level / 2.0)
    rejections = failures = kept = 0
    estimates: list[float] = []
    for _ in range(reps):
        clusters, rows, y = _draw_dataset(
            rng, control, treated, sb, sw, delta, slope, dropout
        )
        kept += len(y)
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
    if len(estimates) > 1:
        var = math.fsum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
        mcse = math.sqrt(var / len(estimates))
    else:
        mcse = math.nan
    summary = _summarize(
        f"power of the {analysis} arm contrast in an unbalanced design",
        rejections,
        failures,
        reps,
        seed,
    )
    return UnbalancedPowerRun(
        summary,
        analysis,
        mean,
        mcse,
        kept / reps,
        sum(control) + sum(treated),
        delta,
    )
