"""Intervals for gauge and consensus variances, nested gauge layout, Phase II charts.

Four groups of tools for the measurement-system studies of work package 06.

Consensus values.
    The between-laboratory variance ``tau^2`` of the random-effects consensus
    gets a Q-profile confidence interval [EQ-MEAS-ILC-007]: the generalized
    Cochran statistic ``Q(tau^2)`` falls with ``tau^2`` and, with known
    stated uncertainties, is a chi-square variable with ``n - 1`` degrees of
    freedom at the true value. The hierarchical Bayes consensus
    [EQ-MEAS-ILC-008] puts a declared prior on ``tau``, integrates the mean
    out analytically and the standard deviation numerically on a grid.

Gauge variance components.
    Modified large-sample (Graybill-Wang type) intervals for non-negative
    linear combinations of expected mean squares [EQ-MEAS-MSA-011] and a
    parametric bootstrap of the balanced crossed study [EQ-MEAS-MSA-012].

Nested layout.
    Parts nested in operators, with ANOVA components [EQ-MEAS-MSA-013].

Check standards.
    Phase I limits of an individuals chart, fixed and applied in Phase II,
    and EWMA and CUSUM monitors started from the same baseline
    [EQ-MEAS-MSA-014].

Every interval names its method. Unsupported inputs raise ``ValueError``.

References:
    [REF-GRAYBILL-WANG-1980], [REF-BURDICK-BORROR-MONTGOMERY-2005],
    [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-PAULE-MANDEL-1982],
    [REF-GELMAN-2006], [REF-ROBERTS-1959], [REF-PAGE-1954],
    [REF-SHEWHART-1931].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._scalar import sorted_quantile as _percentile
from uncertis.measurement.quality_control.monitors import CusumMonitor, EwmaMonitor
from uncertis.measurement.quality_control.msa import (
    CrossedGaugeStudy,
    crossed_gauge_study,
)
from uncertis.measurement.quality_control.unbalanced_studies import (
    RuleSignal,
    ShewhartChart,
    individuals_chart,
    western_electric_signals,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "CheckStandardLimits",
    "ComponentInterval",
    "CrossedBootstrap",
    "CrossedMlsIntervals",
    "HierarchicalConsensus",
    "MonitorTrace",
    "NestedGaugeStudy",
    "PhaseTwoResult",
    "TauSquaredInterval",
    "check_standard_monitor",
    "crossed_mls_intervals",
    "crossed_parametric_bootstrap",
    "hierarchical_consensus",
    "mls_interval",
    "nested_gauge_study",
    "phase_one_check_standard",
    "phase_two_shewhart",
    "tau2_q_profile_interval",
]

_NORMAL = NormalDist()


@_equation("EQ-MEAS-MSA-011")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-011]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


# ---------------------------------------------------------- consensus: tau^2


@_equation("EQ-MEAS-ILC-007")
def _stated_results(
    x: Sequence[float], u: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Validate results and stated uncertainties of an independent consensus.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.

    Returns:
        ``x`` and the squared uncertainties as lists of floats.

    Raises:
        ValueError: If the lengths differ, fewer than two results are given
            or an uncertainty is not positive.

    References:
        [EQ-MEAS-ILC-007]. No mathematical equation is evaluated.

    """
    if len(x) != len(u):
        raise ValueError("one standard uncertainty per result is required")
    if len(x) < 2:
        raise ValueError("a consensus needs at least two results")
    xs = [require_finite_real(v, name="x") for v in x]
    us = [require_finite_real(v, name="u") for v in u]
    if any(not v > 0.0 for v in us):
        raise ValueError("stated standard uncertainties must be positive")
    return xs, [v * v for v in us]


@_equation("EQ-MEAS-ILC-007")
def _generalized_q(x: Sequence[float], u2: Sequence[float], tau2: float) -> float:
    """Return the generalized Cochran statistic at ``tau^2``.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        tau2: Between-laboratory variance, non-negative.

    Returns:
        ``sum w_i (x_i - mu_w)^2`` with ``w_i = 1 / (u_i^2 + tau^2)``.

    References:
        [EQ-MEAS-ILC-007].

    """
    w = [1.0 / (v + tau2) for v in u2]
    total = math.fsum(w)
    mu = math.fsum(a * b for a, b in zip(w, x, strict=True)) / total
    return math.fsum(a * (b - mu) ** 2 for a, b in zip(w, x, strict=True))


@dataclass(frozen=True)
class TauSquaredInterval:
    """Q-profile confidence interval for the between-laboratory variance.

    Attributes:
        method: ``"Q-profile"``.
        level: Coverage probability.
        tau2_lower: Lower end for ``tau^2`` (zero when ``Q(0)`` does not
            exceed the upper chi-square quantile).
        tau2_upper: Upper end for ``tau^2`` (zero when ``Q(0)`` does not
            exceed the lower chi-square quantile).
        tau_lower: ``sqrt(tau2_lower)``.
        tau_upper: ``sqrt(tau2_upper)``.
        q_at_zero: ``Q(0)``, the Cochran statistic of the weighted mean.
        dof: ``n - 1``.
        chi2_upper_quantile: Chi-square quantile that ``Q`` equals at the
            lower end.
        chi2_lower_quantile: Chi-square quantile that ``Q`` equals at the
            upper end.
        notes: Warnings that belong next to the interval.

    References:
        [EQ-MEAS-ILC-007].

    """

    method: str
    level: float
    tau2_lower: float
    tau2_upper: float
    tau_lower: float
    tau_upper: float
    q_at_zero: float
    dof: int
    chi2_upper_quantile: float
    chi2_lower_quantile: float
    notes: tuple[str, ...] = ()


@_equation("EQ-MEAS-ILC-007")
def _q_root(x: Sequence[float], u2: Sequence[float], target: float, q0: float) -> float:
    """Solve ``Q(tau^2) = target`` for ``tau^2`` where ``Q(0) > target``.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        target: Positive level of the statistic.
        q0: ``Q(0)``, larger than ``target``.

    Returns:
        The unique positive root, ``Q`` being strictly decreasing.

    Raises:
        ValueError: If no bracket is found.

    References:
        [EQ-MEAS-ILC-007].

    """
    hi = max(u2)
    for _ in range(2000):
        if _generalized_q(x, u2, hi) < target:
            break
        hi *= 2.0
    else:
        raise ValueError("no root of the Q-profile equation was bracketed")
    if q0 <= target:
        raise ValueError("Q(0) must exceed the target")
    root = brent_root(
        lambda t: _generalized_q(x, u2, t) - target,
        0.0,
        hi,
        tolerance=1e-14 * hi,
    )
    return float(root.root)


@_equation("EQ-MEAS-ILC-007")
@_source("REF-PAULE-MANDEL-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.tau2_q_profile_interval",
    operation="stats.inference.between_variance_interval",
)
def tau2_q_profile_interval(
    x: Sequence[float], u: Sequence[float], *, level: float = 0.95
) -> TauSquaredInterval:
    """Return the Q-profile confidence interval of ``tau^2``.

    For independent laboratory effects with known stated uncertainties,
    ``Q(tau^2) = sum (x_i - mu(tau^2))^2 / (u_i^2 + tau^2)`` with the
    generalized-least-squares mean is chi-square with ``n - 1`` degrees of
    freedom at the true ``tau^2``. It decreases with ``tau^2``, so the limits
    solve ``Q(tau^2) = chi^2_((1 + level)/2)`` for the lower and
    ``Q(tau^2) = chi^2_((1 - level)/2)`` for the upper end. A limit that
    would be negative is set to zero and noted.

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        level: Coverage probability in ``(0, 1)``.

    Returns:
        The interval with its method name and the quantities it used.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-ILC-007].

    References:
        [REF-PAULE-MANDEL-1982] (generalized Q equation; abstract only).

    """
    p = _level(level)
    xs, u2 = _stated_results(x, u)
    n = len(xs)
    dist = ChiSquare(n - 1)
    upper_q = float(dist.quantile(0.5 + p / 2.0))
    lower_q = float(dist.quantile(0.5 - p / 2.0))
    q0 = _generalized_q(xs, u2, 0.0)
    notes: list[str] = []
    if n == 2:
        notes.append("two results: tau^2 is essentially unidentified")
    if q0 <= upper_q:
        lower = 0.0
        notes.append("lower end at zero: Q(0) does not exceed the upper quantile")
    else:
        lower = _q_root(xs, u2, upper_q, q0)
    if q0 <= lower_q:
        upper = 0.0
        notes.append("upper end at zero: Q(0) does not exceed the lower quantile")
    else:
        upper = _q_root(xs, u2, lower_q, q0)
    return TauSquaredInterval(
        method="Q-profile",
        level=p,
        tau2_lower=lower,
        tau2_upper=upper,
        tau_lower=math.sqrt(lower),
        tau_upper=math.sqrt(upper),
        q_at_zero=q0,
        dof=n - 1,
        chi2_upper_quantile=upper_q,
        chi2_lower_quantile=lower_q,
        notes=tuple(notes),
    )


# -------------------------------------------- consensus: hierarchical Bayes

_PRIORS = ("half-cauchy", "half-normal", "uniform")


@dataclass(frozen=True)
class HierarchicalConsensus:
    """Posterior summaries of the hierarchical Bayes consensus.

    Attributes:
        prior: Prior on ``tau``: ``"half-cauchy"``, ``"half-normal"`` or
            ``"uniform"`` on ``[0, tau_max]``; the prior on ``mu`` is flat.
        prior_scale: Scale of the half-Cauchy or half-normal prior (``None``
            for the uniform prior).
        tau_max: Upper end of the grid for ``tau``.
        grid: Number of grid cells.
        level: Coverage probability of the equal-tailed intervals.
        mu_mean: Posterior mean of the consensus value.
        mu_sd: Posterior standard deviation of the consensus value.
        mu_median: Posterior median of the consensus value.
        mu_lower: Lower end of the equal-tailed interval of ``mu``.
        mu_upper: Upper end of the equal-tailed interval of ``mu``.
        tau_mean: Posterior mean of ``tau``.
        tau_sd: Posterior standard deviation of ``tau``.
        tau_median: Posterior median of ``tau``.
        tau_lower: Lower end of the equal-tailed interval of ``tau``.
        tau_upper: Upper end of the equal-tailed interval of ``tau``.
        tau_mode: Grid cell centre with the highest posterior mass.
        tail_ratio: Posterior mass of the last cell relative to the largest
            cell; small when the grid reaches far enough.
        notes: Warnings that belong next to the result.

    References:
        [EQ-MEAS-ILC-008].

    """

    prior: str
    prior_scale: float | None
    tau_max: float
    grid: int
    level: float
    mu_mean: float
    mu_sd: float
    mu_median: float
    mu_lower: float
    mu_upper: float
    tau_mean: float
    tau_sd: float
    tau_median: float
    tau_lower: float
    tau_upper: float
    tau_mode: float
    tail_ratio: float
    notes: tuple[str, ...] = ()


@_equation("EQ-MEAS-ILC-008")
def _grid_quantile(masses: Sequence[float], width: float, probability: float) -> float:
    """Return a quantile of a distribution given by cell masses.

    The distribution function is linear inside each cell.

    Args:
        masses: Probability mass of consecutive cells starting at zero.
        width: Cell width.
        probability: Probability in ``(0, 1)``.

    Returns:
        The quantile.

    References:
        [EQ-MEAS-ILC-008]. No mathematical equation is evaluated beyond
        linear interpolation.

    """
    cum = 0.0
    for j, m in enumerate(masses):
        if cum + m >= probability:
            frac = (probability - cum) / m if m > 0.0 else 0.0
            return (j + frac) * width
        cum += m
    return len(masses) * width


@_equation("EQ-MEAS-ILC-008")
@_source("REF-GELMAN-2006", where=None, relation="background")
@_source(
    "REF-POSSOLO-2015",
    where="Example E21, pp. 68-69",
    review="locator_checked",
    relation="background",
    note=(
        "Supports a Bayesian laboratory random-effects model. The priors, "
        "posterior grid and integration are implementation choices."
    ),
)
@_scientific_method(
    "uncertis.hierarchical_consensus",
    operation="measurement.interlaboratory.consensus_posterior",
)
def hierarchical_consensus(
    x: Sequence[float],
    u: Sequence[float],
    *,
    prior: Literal["half-cauchy", "half-normal", "uniform"],
    prior_scale: float | None = None,
    tau_max: float | None = None,
    grid: int = 2000,
    level: float = 0.95,
) -> HierarchicalConsensus:
    """Return the posterior of the consensus value and of ``tau``.

    The model is ``x_i ~ N(mu, u_i^2 + tau^2)`` with a flat prior on ``mu``
    and the declared prior on ``tau``. Given ``tau`` the posterior of ``mu``
    is normal with the generalized-least-squares mean and variance
    ``1 / sum w_i``; the marginal posterior of ``tau`` is integrated by the
    midpoint rule on ``grid`` cells of ``[0, tau_max]``, and ``mu`` is the
    resulting mixture of normals.

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        prior: Prior on ``tau``.
        prior_scale: Scale ``s`` of the half-Cauchy or half-normal prior;
            required for those priors and not allowed for ``"uniform"``.
        tau_max: Upper end of the grid. Required for ``"uniform"`` (the
            support of the prior); optional otherwise (default four times the
            range plus the largest ``u``).
        grid: Number of cells, at least 100.
        level: Coverage probability of the equal-tailed intervals.

    Returns:
        The :class:`HierarchicalConsensus` summaries.

    Raises:
        ValueError: If the inputs or the prior are invalid, or if the
            posterior of ``tau`` still has mass at ``tau_max`` for a
            half-Cauchy or half-normal prior (increase ``tau_max``).

    Equation:
        [EQ-MEAS-ILC-008].

    References:
        [REF-GELMAN-2006] (priors for variance parameters in hierarchical
        models; the half-Cauchy family), [REF-POSSOLO-2015].

    """
    p = _level(level)
    xs, u2 = _stated_results(x, u)
    n = len(xs)
    if prior not in _PRIORS:
        raise ValueError(f"prior must be one of {_PRIORS}")
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 100:
        raise ValueError("grid must be an integer of at least 100")
    scale: float | None
    if prior == "uniform":
        if prior_scale is not None:
            raise ValueError("the uniform prior takes no prior_scale")
        if tau_max is None:
            raise ValueError("the uniform prior needs tau_max, its support")
        scale = None
    else:
        if prior_scale is None:
            raise ValueError("prior_scale is required for this prior")
        scale = require_finite_real(prior_scale, name="prior_scale")
        if not scale > 0.0:
            raise ValueError("prior_scale must be positive")
    if tau_max is None:
        top = 4.0 * (max(xs) - min(xs) + max(math.sqrt(v) for v in u2))
    else:
        top = require_finite_real(tau_max, name="tau_max")
    if not top > 0.0:
        raise ValueError("tau_max must be positive")

    sc = 1.0 if scale is None else scale
    h = top / grid
    taus = [(j + 0.5) * h for j in range(grid)]
    logs: list[float] = []
    mus: list[float] = []
    precs: list[float] = []
    for tau in taus:
        s = [v + tau * tau for v in u2]
        w = [1.0 / v for v in s]
        total = math.fsum(w)
        mu = math.fsum(a * b for a, b in zip(w, xs, strict=True)) / total
        q = math.fsum(a * (b - mu) ** 2 for a, b in zip(w, xs, strict=True))
        if prior == "half-cauchy":
            log_prior = -math.log1p((tau / sc) ** 2)
        elif prior == "half-normal":
            log_prior = -0.5 * (tau / sc) ** 2
        else:
            log_prior = 0.0
        logs.append(
            log_prior
            - 0.5 * math.fsum(math.log(v) for v in s)
            - 0.5 * math.log(total)
            - 0.5 * q
        )
        mus.append(mu)
        precs.append(total)
    top_log = max(logs)
    raw = [math.exp(v - top_log) for v in logs]
    norm = math.fsum(raw)
    mass = [v / norm for v in raw]
    tail_ratio = mass[-1] / max(mass)
    if prior != "uniform" and tail_ratio > 1e-3:
        raise ValueError(
            "the posterior of tau has mass at tau_max; increase tau_max "
            f"(tail ratio {tail_ratio:.3g})"
        )

    tau_mean = math.fsum(m * t for m, t in zip(mass, taus, strict=True))
    tau_var = math.fsum(
        m * (t - tau_mean) ** 2 for m, t in zip(mass, taus, strict=True)
    )
    mode = taus[max(range(grid), key=lambda j: mass[j])]
    mu_mean = math.fsum(m * v for m, v in zip(mass, mus, strict=True))
    mu_var = math.fsum(
        m * (1.0 / pr + (v - mu_mean) ** 2)
        for m, v, pr in zip(mass, mus, precs, strict=True)
    )
    mu_sd = math.sqrt(mu_var)
    roots = [math.sqrt(pr) for pr in precs]

    def mu_cdf(value: float) -> float:
        """Return the posterior distribution function of ``mu``.

        Args:
            value: Argument.

        Returns:
            The mixture ``sum_j mass_j Phi((value - mu_j) sqrt(W_j))``.

        References:
            [EQ-MEAS-ILC-008].

        """
        return math.fsum(
            m * _NORMAL.cdf((value - v) * r)
            for m, v, r in zip(mass, mus, roots, strict=True)
        )

    def mu_quantile(prob: float) -> float:
        """Return a posterior quantile of ``mu``.

        Args:
            prob: Probability in ``(0, 1)``.

        Returns:
            The root of ``mu_cdf(m) = prob``.

        References:
            [EQ-MEAS-ILC-008].

        """
        half = 10.0 * mu_sd
        lo, hi = mu_mean - half, mu_mean + half
        for _ in range(200):
            if mu_cdf(lo) < prob < mu_cdf(hi):
                break
            half *= 2.0
            lo, hi = mu_mean - half, mu_mean + half
        else:
            raise ValueError("no bracket for the posterior quantile of mu")
        return float(
            brent_root(lambda m: mu_cdf(m) - prob, lo, hi, tolerance=1e-13 * mu_sd).root
        )

    a = 0.5 - p / 2.0
    notes = []
    if n == 2:
        notes.append("two results: tau is essentially unidentified; the prior matters")
    if prior == "uniform":
        notes.append("the uniform prior on tau is cut at tau_max by assumption")
    return HierarchicalConsensus(
        prior=prior,
        prior_scale=scale,
        tau_max=top,
        grid=grid,
        level=p,
        mu_mean=mu_mean,
        mu_sd=mu_sd,
        mu_median=mu_quantile(0.5),
        mu_lower=mu_quantile(a),
        mu_upper=mu_quantile(1.0 - a),
        tau_mean=tau_mean,
        tau_sd=math.sqrt(tau_var),
        tau_median=_grid_quantile(mass, h, 0.5),
        tau_lower=_grid_quantile(mass, h, a),
        tau_upper=_grid_quantile(mass, h, 1.0 - a),
        tau_mode=mode,
        tail_ratio=tail_ratio,
        notes=tuple(notes),
    )


# ------------------------------------------------ gauge components: MLS


@dataclass(frozen=True)
class ComponentInterval:
    """An interval for a variance component or a gauge ratio.

    Attributes:
        name: Name of the quantity.
        estimate: Point estimate.
        lower: Lower end.
        upper: Upper end.
        level: Coverage probability.
        method: Name of the construction, always stated.
        notes: Warnings that belong next to the interval.

    References:
        [EQ-MEAS-MSA-011], [EQ-MEAS-MSA-012].

    """

    name: str
    estimate: float
    lower: float
    upper: float
    level: float
    method: str
    notes: tuple[str, ...] = ()


@_equation("EQ-MEAS-MSA-011")
@_source("REF-GRAYBILL-WANG-1980", where=None, relation="background")
@_scientific_method(
    "uncertis.mls_interval",
    operation="measurement.quality_control.mean_square_combination_interval",
)
def mls_interval(
    mean_squares: Sequence[float],
    dof: Sequence[float],
    coefficients: Sequence[float],
    *,
    level: float = 0.95,
    name: str = "linear combination",
) -> ComponentInterval:
    """Return the modified large-sample interval of a non-negative combination.

    For independent mean squares ``MS_i`` with ``nu_i`` degrees of freedom
    and expectations ``E_i``, the interval for ``theta = sum c_i E_i`` with
    all ``c_i >= 0`` is
    ``theta_hat - sqrt(sum (c_i G_i MS_i)^2)`` to
    ``theta_hat + sqrt(sum (c_i H_i MS_i)^2)`` with
    ``G_i = 1 - nu_i / chi^2_(nu_i, 1 - a/2)`` and
    ``H_i = nu_i / chi^2_(nu_i, a/2) - 1`` (``a = 1 - level``). With one term
    it is the exact chi-square interval. The lower end is cut at zero.

    Args:
        mean_squares: Observed mean squares, non-negative.
        dof: Degrees of freedom, positive.
        coefficients: Coefficients ``c_i``, all non-negative and not all zero.
        level: Coverage probability in ``(0, 1)``.
        name: Name of the quantity in the result.

    Returns:
        The interval labelled ``"MLS (Graybill-Wang)"``.

    Raises:
        ValueError: If the lengths differ, a coefficient is negative (the
            construction needs non-negative combinations), or a mean square
            or a degree of freedom is invalid.

    Equation:
        [EQ-MEAS-MSA-011].

    References:
        [REF-GRAYBILL-WANG-1980] (abstract only).

    """
    p = _level(level)
    if not len(mean_squares) == len(dof) == len(coefficients):
        raise ValueError("mean_squares, dof and coefficients must have equal length")
    if len(mean_squares) == 0:
        raise ValueError("at least one mean square is required")
    ms = [require_finite_real(v, name="mean square") for v in mean_squares]
    nu = [require_finite_real(v, name="dof") for v in dof]
    c = [require_finite_real(v, name="coefficient") for v in coefficients]
    if any(v < 0.0 for v in ms):
        raise ValueError("mean squares must be non-negative")
    if any(not v > 0.0 for v in nu):
        raise ValueError("degrees of freedom must be positive")
    if any(v < 0.0 for v in c):
        raise ValueError(
            "the modified large-sample interval needs non-negative coefficients"
        )
    if not any(v > 0.0 for v in c):
        raise ValueError("at least one coefficient must be positive")
    estimate = math.fsum(a * b for a, b in zip(c, ms, strict=True))
    low_terms = []
    up_terms = []
    for m, v, k in zip(ms, nu, c, strict=True):
        dist = ChiSquare(v)
        g = 1.0 - v / float(dist.quantile(0.5 + p / 2.0))
        hh = v / float(dist.quantile(0.5 - p / 2.0)) - 1.0
        low_terms.append((k * g * m) ** 2)
        up_terms.append((k * hh * m) ** 2)
    lower = max(0.0, estimate - math.sqrt(math.fsum(low_terms)))
    upper = estimate + math.sqrt(math.fsum(up_terms))
    return ComponentInterval(name, estimate, lower, upper, p, "MLS (Graybill-Wang)")


@dataclass(frozen=True)
class CrossedMlsIntervals:
    """Modified large-sample intervals for a balanced crossed gauge study.

    Attributes:
        study: The ANOVA fit the intervals belong to.
        level: Coverage probability.
        repeatability: Exact chi-square interval of ``sigma_e^2``.
        grr_variance: Interval of ``sigma_e^2 + sigma_O^2 + sigma_PO^2``
            with the unconstrained (possibly negative) moment estimates; it
            differs from ``study.grr_variance``, which truncates negative
            components, whenever one is negative.
        total_variance: Interval of the sum of the four components.
        notes: Which quantities have no interval here and why.

    References:
        [EQ-MEAS-MSA-011].

    """

    study: CrossedGaugeStudy
    level: float
    repeatability: ComponentInterval
    grr_variance: ComponentInterval
    total_variance: ComponentInterval
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-011")
@_source("REF-BURDICK-BORROR-MONTGOMERY-2005", where=None, relation="background")
@_source("REF-GRAYBILL-WANG-1980", where=None, relation="background")
@_scientific_method(
    "uncertis.crossed_mls_intervals",
    operation="measurement.gauge.variance_component_intervals",
)
def crossed_mls_intervals(
    y: Sequence[Sequence[Sequence[float]]], *, level: float = 0.95
) -> CrossedMlsIntervals:
    """Return modified large-sample intervals for the crossed gauge study.

    With ``p`` parts, ``o`` operators and ``r`` replicates the combinations
    in terms of the mean squares are
    ``sigma_e^2 = MS_E``;
    ``GRR = sigma_e^2 + sigma_O^2 + sigma_PO^2
    = (r-1)/r MS_E + (p-1)/(p r) MS_PO + 1/(p r) MS_O``;
    ``total = MS_P/(o r) + MS_O/(p r) + (o p - o - p)/(o p r) MS_PO
    + (r-1)/r MS_E``. All coefficients are non-negative, so the
    Graybill-Wang interval applies. Single components ``sigma_O^2``, ``sigma_PO^2`` and
    ``sigma_P^2`` are differences of mean squares and have no modified large-sample
    interval here; use
    :func:`uncertis.measurement.quality_control.msa_pivotal.crossed_pivotal_intervals`
    or :func:`crossed_parametric_bootstrap`.

    Args:
        y: ``y[i][j][k]`` for part, operator and replicate; balanced.
        level: Coverage probability.

    Returns:
        The three intervals with the fit.

    Raises:
        ValueError: If the array is invalid (see
            :func:`uncertis.measurement.crossed_gauge_study`).

    Equation:
        [EQ-MEAS-MSA-011].

    References:
        [REF-GRAYBILL-WANG-1980], [REF-BURDICK-BORROR-MONTGOMERY-2005]
        (both abstract only).

    """
    study = crossed_gauge_study(y)
    p, o, r = study.parts, study.operators, study.replicates
    ms, df = study.mean_squares, study.degrees_of_freedom
    rep = mls_interval([ms["E"]], [df["E"]], [1.0], level=level, name="repeatability")
    grr = mls_interval(
        [ms["E"], ms["PO"], ms["O"]],
        [df["E"], df["PO"], df["O"]],
        [(r - 1) / r, (p - 1) / (p * r), 1.0 / (p * r)],
        level=level,
        name="grr_variance (unconstrained components)",
    )
    total = mls_interval(
        [ms["E"], ms["PO"], ms["O"], ms["P"]],
        [df["E"], df["PO"], df["O"], df["P"]],
        [(r - 1) / r, (o * p - o - p) / (o * p * r), 1.0 / (p * r), 1.0 / (o * r)],
        level=level,
        name="total_variance",
    )
    notes = (
        "operator, interaction and part components are differences of mean "
        "squares and have no modified large-sample interval here",
        "ratios (percent contribution, percent study variation, ndc) have "
        "no modified large-sample interval here",
    )
    return CrossedMlsIntervals(study, rep.level, rep, grr, total, notes)


# ------------------------------------- gauge components: parametric bootstrap


@dataclass(frozen=True)
class CrossedBootstrap:
    """Parametric bootstrap intervals for a balanced crossed gauge study.

    Attributes:
        study: The ANOVA fit the bootstrap started from.
        level: Coverage probability.
        replicates: Number of bootstrap replicates.
        intervals: Percentile intervals keyed by quantity: ``"repeatability"``,
            ``"interaction"``, ``"operator"``, ``"part"``, ``"grr_variance"``,
            ``"percent_contribution"``, ``"percent_study_variation"`` and
            ``"ndc"``.
        notes: Warnings that belong next to the intervals.

    References:
        [EQ-MEAS-MSA-012].

    """

    study: CrossedGaugeStudy
    level: float
    replicates: int
    intervals: dict[str, ComponentInterval]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-012")
@_source("REF-BURDICK-BORROR-MONTGOMERY-2005", where=None, relation="background")
@_source("REF-EFRON-TIBSHIRANI-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.crossed_parametric_bootstrap",
    operation="measurement.quality_control.crossed_gauge_intervals",
)
def crossed_parametric_bootstrap(
    y: Sequence[Sequence[Sequence[float]]],
    *,
    level: float = 0.95,
    replicates: int = 999,
    seed: int | RandomStream | None = 0,
    ndc_multiplier: float = 1.41,
) -> CrossedBootstrap:
    """Return parametric bootstrap intervals for the crossed gauge study.

    The model is fitted by ANOVA, negative components are set to zero for the
    simulation (the raw values are kept in the point estimates), the expected
    mean squares follow and each replicate draws the four mean squares as
    independent ``EMS_i chi^2_(nu_i) / nu_i`` variables. In the balanced
    normal model these are the sufficient statistics, so a replicate has the
    same distribution as a full simulated data set analysed by ANOVA. The
    components and gauge ratios of the replicate are computed as in
    :func:`crossed_gauge_study` and the percentile interval is returned.

    Args:
        y: ``y[i][j][k]`` for part, operator and replicate; balanced.
        level: Coverage probability.
        replicates: Number of bootstrap replicates, at least 100.
        seed: Seed or random stream.
        ndc_multiplier: Multiplier of the distinct-category count.

    Returns:
        The percentile intervals, each labelled
        ``"parametric bootstrap (percentile)"``.

    Raises:
        ValueError: If the array or an option is invalid.

    Equation:
        [EQ-MEAS-MSA-012].

    References:
        [REF-EFRON-TIBSHIRANI-1993], [REF-BURDICK-BORROR-MONTGOMERY-2005]
        (abstract only).

    """
    p_level = _level(level)
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise ValueError("replicates must be an integer")
    if replicates < 100:
        raise ValueError("at least 100 replicates are required")
    mult = require_finite_real(ndc_multiplier, name="ndc_multiplier")
    if not mult > 0.0:
        raise ValueError("ndc_multiplier must be positive")
    study = crossed_gauge_study(y)
    p, o, r = study.parts, study.operators, study.replicates
    df = study.degrees_of_freedom
    comp = study.components
    s_e = comp["repeatability"]
    s_po = max(comp["interaction"], 0.0)
    s_o = max(comp["operator"], 0.0)
    s_p = max(comp["part"], 0.0)
    ems = {
        "E": s_e,
        "PO": s_e + r * s_po,
        "O": s_e + r * s_po + p * r * s_o,
        "P": s_e + r * s_po + o * r * s_p,
    }
    rng: random.Random = resolve_stream(seed).generator()
    names = (
        "repeatability",
        "interaction",
        "operator",
        "part",
        "grr_variance",
        "percent_contribution",
        "percent_study_variation",
        "ndc",
    )
    draws: dict[str, list[float]] = {k: [] for k in names}
    for _ in range(replicates):
        ms = {k: ems[k] * rng.gammavariate(df[k] / 2.0, 2.0) / df[k] for k in ems}
        e = ms["E"]
        po = (ms["PO"] - ms["E"]) / r
        op = (ms["O"] - ms["PO"]) / (p * r)
        pt = (ms["P"] - ms["PO"]) / (o * r)
        grr = e + max(op, 0.0) + max(po, 0.0)
        part = max(pt, 0.0)
        draws["repeatability"].append(e)
        draws["interaction"].append(po)
        draws["operator"].append(op)
        draws["part"].append(pt)
        draws["grr_variance"].append(grr)
        draws["percent_contribution"].append(100.0 * grr / (grr + part))
        draws["percent_study_variation"].append(100.0 * math.sqrt(grr / (grr + part)))
        draws["ndc"].append(mult * math.sqrt(part / grr))
    point = {
        "repeatability": comp["repeatability"],
        "interaction": comp["interaction"],
        "operator": comp["operator"],
        "part": comp["part"],
        "grr_variance": study.grr_variance,
        "percent_contribution": study.percent_contribution,
        "percent_study_variation": study.percent_study_variation,
        "ndc": study.distinct_categories(mult),
    }
    a = 0.5 - p_level / 2.0
    label = "parametric bootstrap (percentile)"
    out = {}
    for k in names:
        vals = sorted(draws[k])
        out[k] = ComponentInterval(
            k,
            point[k],
            _percentile(vals, a),
            _percentile(vals, 1.0 - a),
            p_level,
            label,
        )
    notes = [
        "negative components were set to zero in the fitted model used for "
        "the simulation; percentile intervals of variance components are "
        "not guaranteed to reach the nominal level"
    ]
    if study.negative_components:
        notes.append(f"raw negative estimates: {', '.join(study.negative_components)}")
    return CrossedBootstrap(study, p_level, replicates, out, tuple(notes))


# ------------------------------------------------------- nested gauge layout


@dataclass(frozen=True)
class NestedGaugeStudy:
    """ANOVA of a balanced layout with parts nested in operators.

    Model ``y_ijk = mu + O_i + P(O)_ij + e_ijk`` with ``o`` operators, ``b``
    different parts per operator and ``r`` replicates of each part.

    Attributes:
        operators: Number of operators ``o``.
        parts_per_operator: Parts ``b`` measured by each operator.
        replicates: Replicates ``r`` per part.
        sums_of_squares: ``SS`` for ``"O"``, ``"P(O)"`` and ``"E"``.
        degrees_of_freedom: Degrees of freedom of the same terms.
        mean_squares: Mean squares of the same terms.
        components: Unconstrained moment estimates ``"repeatability"``,
            ``"part"`` (parts within operators) and ``"operator"``.
        negative_components: Names of negative components.
        total_variance: Sum of the components with negatives set to zero.

    References:
        [EQ-MEAS-MSA-013].

    """

    operators: int
    parts_per_operator: int
    replicates: int
    sums_of_squares: dict[str, float]
    degrees_of_freedom: dict[str, int]
    mean_squares: dict[str, float]
    components: dict[str, float]
    negative_components: tuple[str, ...]
    total_variance: float

    @_equation("EQ-MEAS-MSA-013")
    def expected_mean_squares(
        self, repeatability: float, part: float, operator: float
    ) -> dict[str, float]:
        """Return the expected mean squares for given variance components.

        Args:
            repeatability: ``sigma_e^2``.
            part: ``sigma_P(O)^2``.
            operator: ``sigma_O^2``.

        Returns:
            ``E(MS_E) = sigma_e^2``, ``E(MS_P(O)) = sigma_e^2 + r sigma_P(O)^2``
            and ``E(MS_O) = sigma_e^2 + r sigma_P(O)^2 + b r sigma_O^2``.

        References:
            [EQ-MEAS-MSA-013].

        """
        r, b = self.replicates, self.parts_per_operator
        return {
            "E": repeatability,
            "P(O)": repeatability + r * part,
            "O": repeatability + r * part + b * r * operator,
        }


@_equation("EQ-MEAS-MSA-013")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_gauge_study",
    operation="measurement.quality_control.nested_variance_components",
)
def nested_gauge_study(y: Sequence[Sequence[Sequence[float]]]) -> NestedGaugeStudy:
    """Fit the balanced nested gauge layout by ANOVA.

    Operators are the first index, the parts each operator measured (not
    shared with other operators) the second and replicates the third. The
    moment estimators are ``sigma_e^2 = MS_E``,
    ``sigma_P(O)^2 = (MS_P(O) - MS_E) / r`` and
    ``sigma_O^2 = (MS_O - MS_P(O)) / (b r)``; negative values are reported
    as computed. Because the parts differ between operators, the operator
    effect is separated from the part variation only through the nesting.

    Args:
        y: ``y[i][j][k]`` for operator ``i``, part ``j`` of that operator and
            replicate ``k``; balanced, at least two of each.

    Returns:
        The ANOVA table and the unconstrained components.

    Raises:
        ValueError: If the array is ragged, too small or not finite.

    Equation:
        [EQ-MEAS-MSA-013].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    o = len(y)
    if o < 2:
        raise ValueError("a nested study needs at least two operators")
    b = len(y[0])
    if b < 2:
        raise ValueError("a nested study needs at least two parts per operator")
    r = len(y[0][0])
    if r < 2:
        raise ValueError("a nested study needs at least two replicates per part")
    for op in y:
        if len(op) != b or any(len(cell) != r for cell in op):
            raise ValueError("the study must be balanced")
    data = [
        [[require_finite_real(v, name="reading") for v in cell] for cell in op]
        for op in y
    ]
    cell = [[math.fsum(c) / r for c in op] for op in data]
    op_mean = [math.fsum(row) / b for row in cell]
    grand = math.fsum(op_mean) / o
    ss_o = b * r * math.fsum((m - grand) ** 2 for m in op_mean)
    ss_p = r * math.fsum(
        (cell[i][j] - op_mean[i]) ** 2 for i in range(o) for j in range(b)
    )
    ss_e = math.fsum(
        (v - cell[i][j]) ** 2 for i in range(o) for j in range(b) for v in data[i][j]
    )
    df = {"O": o - 1, "P(O)": o * (b - 1), "E": o * b * (r - 1)}
    ss = {"O": ss_o, "P(O)": ss_p, "E": ss_e}
    ms = {k: ss[k] / df[k] for k in ss}
    components = {
        "repeatability": ms["E"],
        "part": (ms["P(O)"] - ms["E"]) / r,
        "operator": (ms["O"] - ms["P(O)"]) / (b * r),
    }
    negative = tuple(k for k, v in components.items() if v < 0.0)
    total = math.fsum(max(v, 0.0) for v in components.values())
    return NestedGaugeStudy(o, b, r, ss, df, ms, components, negative, total)


# ------------------------------------------------ check standards: phases


@dataclass(frozen=True)
class CheckStandardLimits:
    """Individuals-chart limits estimated in Phase I and then held fixed.

    Attributes:
        n_phase1: Number of Phase I values.
        span: Span of the moving range.
        sigma_multiplier: Half-width of the limits in standard deviations.
        center: Phase I mean.
        sigma_hat: ``MRbar / d2(span)``.
        lcl: Lower limit ``center - k sigma_hat``.
        ucl: Upper limit ``center + k sigma_hat``.
        mr_center: Mean moving range of Phase I.
        mr_ucl: Upper limit of the moving range.
        phase1_chart: The Phase I chart the limits came from.

    References:
        [EQ-MEAS-MSA-014].

    """

    n_phase1: int
    span: int
    sigma_multiplier: float
    center: float
    sigma_hat: float
    lcl: float
    ucl: float
    mr_center: float
    mr_ucl: float
    phase1_chart: ShewhartChart


@_equation("EQ-MEAS-MSA-014")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_scientific_method(
    "uncertis.phase_one_check_standard",
    operation="measurement.check_standard.limit_estimation",
)
def phase_one_check_standard(
    values: Sequence[float],
    *,
    span: int = 2,
    sigma_multiplier: float = 3.0,
    allow_signals: bool = False,
) -> CheckStandardLimits:
    """Estimate the limits of a check-standard chart in Phase I.

    The chart is the individuals and moving-range chart of
    :func:`uncertis.measurement.individuals_chart`. Phase I points beyond the
    limits should be investigated and removed before the limits are used, so
    a Phase I with signals is refused unless ``allow_signals`` is set. The
    uncertainty of the estimated center and ``sigma_hat`` and serial
    correlation of the values are not corrected for.

    Args:
        values: Check-standard readings in time order, at least ``span + 1``.
        span: Span of the moving range, at least 2.
        sigma_multiplier: Half-width of the limits in standard deviations.
        allow_signals: Accept a Phase I chart that has signals.

    Returns:
        The fixed limits.

    Raises:
        ValueError: If the values are invalid, or Phase I has signals and
            ``allow_signals`` is false.

    Equation:
        [EQ-MEAS-MSA-014].

    References:
        [REF-SHEWHART-1931].

    """
    chart = individuals_chart(
        values, span=span, sigma_multiplier=sigma_multiplier, run_rules=False
    )
    if (chart.location.signals or chart.dispersion.signals) and not allow_signals:
        raise ValueError(
            "Phase I has points beyond the limits (values "
            f"{list(chart.location.signals)}, moving ranges "
            f"{list(chart.dispersion.signals)}); investigate and remove them "
            "or pass allow_signals=True"
        )
    return CheckStandardLimits(
        n_phase1=chart.n_subgroups,
        span=span,
        sigma_multiplier=chart.sigma_multiplier,
        center=chart.location.center,
        sigma_hat=chart.sigma_hat,
        lcl=chart.location.lcl,
        ucl=chart.location.ucl,
        mr_center=chart.dispersion.center,
        mr_ucl=chart.dispersion.ucl,
        phase1_chart=chart,
    )


@dataclass(frozen=True)
class PhaseTwoResult:
    """Phase II signals against limits fixed in Phase I.

    Attributes:
        limits: The Phase I limits that were applied, not re-estimated.
        values: Phase II readings.
        beyond_limits: Indices of values strictly outside the limits.
        moving_range_signals: Indices (into the moving ranges of the Phase II
            values, which start at ``span - 1``) above the upper limit.
        rule_signals: Run-rule signals when requested.
        first_signal: Smallest index at which a point or rule signals, or
            ``None``.

    References:
        [EQ-MEAS-MSA-014].

    """

    limits: CheckStandardLimits
    values: tuple[float, ...]
    beyond_limits: tuple[int, ...]
    moving_range_signals: tuple[int, ...]
    rule_signals: tuple[RuleSignal, ...]
    first_signal: int | None


@_equation("EQ-MEAS-MSA-014")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_source("REF-WESTERN-ELECTRIC-1956", where=None, relation="background")
@_scientific_method(
    "uncertis.phase_two_shewhart",
    operation="measurement.quality_control.check_standard_signals",
)
def phase_two_shewhart(
    limits: CheckStandardLimits,
    values: Sequence[float],
    *,
    run_rules: bool = False,
    run_length: int = 8,
) -> PhaseTwoResult:
    """Apply Phase I Shewhart limits to new check-standard readings.

    The limits and the center are those of ``limits`` and never change with
    the new data. Moving ranges are formed within the Phase II values.

    Args:
        limits: Result of :func:`phase_one_check_standard`.
        values: Phase II readings in time order.
        run_rules: Also apply the run rules about the Phase I center.
        run_length: Run length of rule 4.

    Returns:
        The signals.

    Raises:
        ValueError: If no values are given or a value is not finite.

    Equation:
        [EQ-MEAS-MSA-014].

    References:
        [REF-SHEWHART-1931], [REF-WESTERN-ELECTRIC-1956].

    """
    x = [require_finite_real(v, name="value") for v in values]
    if not x:
        raise ValueError("at least one Phase II value is required")
    beyond = tuple(i for i, v in enumerate(x) if v > limits.ucl or v < limits.lcl)
    w = limits.span
    moving = [max(x[i : i + w]) - min(x[i : i + w]) for i in range(len(x) - w + 1)]
    mr_sig = tuple(i for i, v in enumerate(moving) if v > limits.mr_ucl)
    rules = (
        western_electric_signals(
            x, limits.center, limits.sigma_hat, run_length=run_length
        )
        if run_rules
        else ()
    )
    candidates = list(beyond) + [s.index for s in rules]
    first = min(candidates) if candidates else None
    return PhaseTwoResult(limits, tuple(x), beyond, mr_sig, rules, first)


@dataclass(frozen=True)
class MonitorTrace:
    """EWMA or CUSUM statistics on check standards from a Phase I baseline.

    Attributes:
        chart: ``"ewma"`` or ``"cusum"``.
        center: Phase I mean used as the target.
        scale: Phase I ``sigma_hat`` used to standardize.
        smoothing: EWMA smoothing constant (``None`` for CUSUM).
        width: EWMA limit multiplier ``L`` (``None`` for CUSUM).
        k: CUSUM reference value (``None`` for EWMA).
        h: CUSUM decision threshold (``None`` for EWMA).
        statistic: ``y_t`` (EWMA) or ``C+_t`` (CUSUM), standardized units.
        lower_statistic: ``C-_t`` for CUSUM, empty for EWMA.
        limit: Standardized signal limit: the asymptotic EWMA limit
            ``L sqrt(lambda / (2 - lambda))`` or ``h``.
        signals: Indices at which the monitor signals.
        first_signal: First such index or ``None``.

    References:
        [EQ-MEAS-MSA-014], [EQ-MEAS-QC-011].

    """

    chart: str
    center: float
    scale: float
    smoothing: float | None
    width: float | None
    k: float | None
    h: float | None
    statistic: tuple[float, ...]
    lower_statistic: tuple[float, ...]
    limit: float
    signals: tuple[int, ...]
    first_signal: int | None


@_equation("EQ-MEAS-MSA-014")
@_equation("EQ-MEAS-QC-011")
@_source(
    "REF-PAGE-1954",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Oxford's full text and the JSTOR scan were inaccessible. The CUSUM "
        "branch was identified in the code, but a source location for the "
        "recursion was not confirmed."
    ),
)
@_source("REF-ROBERTS-1959", where=None, relation="background")
@_scientific_method(
    "uncertis.check_standard_monitor", operation="measurement.check_standard.monitoring"
)
def check_standard_monitor(
    limits: CheckStandardLimits,
    values: Sequence[float],
    *,
    chart: Literal["ewma", "cusum"],
    smoothing: float | None = None,
    width: float | None = None,
    k: float | None = None,
    h: float | None = None,
) -> MonitorTrace:
    """Run an EWMA or CUSUM on check-standard readings from a Phase I baseline.

    The readings are standardized with the Phase I mean and ``sigma_hat``
    and passed to :class:`uncertis.measurement.EwmaMonitor` or
    :class:`uncertis.measurement.CusumMonitor`, which start at zero. The
    EWMA limit is the asymptotic one, so the first few points are judged
    against a limit that is slightly too wide.

    Args:
        limits: Phase I limits.
        values: Phase II readings in time order.
        chart: ``"ewma"`` or ``"cusum"``.
        smoothing: EWMA smoothing constant in ``(0, 1]`` (EWMA only).
        width: EWMA limit multiplier ``L`` (EWMA only).
        k: CUSUM reference value (CUSUM only).
        h: CUSUM decision threshold (CUSUM only).

    Returns:
        The trace of the statistics and the signal indices.

    Raises:
        ValueError: If a parameter of the chosen chart is missing, a
            parameter of the other chart is given, or a value is invalid.

    Equation:
        [EQ-MEAS-MSA-014], [EQ-MEAS-QC-011].

    References:
        [REF-ROBERTS-1959], [REF-PAGE-1954].

    """
    x = [require_finite_real(v, name="value") for v in values]
    if not x:
        raise ValueError("at least one Phase II value is required")
    signals: list[int] = []
    stat: list[float] = []
    lower: list[float] = []
    if chart == "ewma":
        if smoothing is None or width is None:
            raise ValueError("an EWMA needs smoothing and width")
        if k is not None or h is not None:
            raise ValueError("k and h belong to the CUSUM")
        ew = EwmaMonitor(smoothing, width, target=limits.center, scale=limits.sigma_hat)
        for i, v in enumerate(x):
            if ew.update(v):
                signals.append(i)
            stat.append(ew.value)
        limit = ew.limit
    elif chart == "cusum":
        if k is None or h is None:
            raise ValueError("a CUSUM needs k and h")
        if smoothing is not None or width is not None:
            raise ValueError("smoothing and width belong to the EWMA")
        cu = CusumMonitor(
            k, h, target=limits.center, scale=limits.sigma_hat, two_sided=True
        )
        for i, v in enumerate(x):
            if cu.update(v):
                signals.append(i)
            stat.append(cu.upper)
            lower.append(cu.lower)
        limit = cu.h
    else:
        raise ValueError("chart must be 'ewma' or 'cusum'")
    return MonitorTrace(
        chart=chart,
        center=limits.center,
        scale=limits.sigma_hat,
        smoothing=smoothing,
        width=width,
        k=k,
        h=h,
        statistic=tuple(stat),
        lower_statistic=tuple(lower),
        limit=limit,
        signals=tuple(signals),
        first_signal=signals[0] if signals else None,
    )
