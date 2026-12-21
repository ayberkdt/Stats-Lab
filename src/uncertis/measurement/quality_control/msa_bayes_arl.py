"""Bayesian gauge intervals, unit-level resampling and estimated-baseline run lengths.

Three groups of tools for the measurement-system studies of work package 06.

Bayesian variance components.
    A Gibbs sampler for the balanced one-way and two-way crossed random
    models of the gauge study, with a conjugate inverse-gamma prior on every
    variance and a flat or normal prior on the mean [EQ-MEAS-MSA-024]. The
    latent effects stay in the state, so every full conditional is a normal
    or an inverse-gamma law; :func:`full_conditional_laws` states them and
    :func:`log_joint_density` is the density they are normalised from.

Unit-level resampling.
    A bootstrap of the gauge ratios that moves whole parts (all operators
    and replicates of a part) as the units [EQ-MEAS-MSA-025]. Resampling the
    readings inside the cells is available as the naive comparison; it
    leaves the part-to-part variability out and is anti-conservative.

Run lengths with an estimated baseline.
    The average run length of a Shewhart and of an EWMA chart whose centre
    and standard deviation come from ``m`` reference samples
    [EQ-MEAS-MSA-026]: the run length given the estimates is computed in
    closed form (Shewhart) or by a Nystrom solution of the integral equation
    (EWMA) and averaged over the sampling law of the estimates by numerical
    integration.

Every formula in this module is derived here; none is taken from a printed
source. Unsupported inputs raise ``ValueError``.

References:
    [REF-GELMAN-2006], [REF-EFRON-TIBSHIRANI-1993],
    [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-ROBERTS-1959],
    [REF-BROOK-EVANS-1972].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._scalar import sorted_quantile as _quantile
from uncertis.measurement.quality_control.msa import (
    CrossedGaugeStudy,
    crossed_gauge_study,
)
from uncertis.measurement.quality_control.msa_intervals import (
    ComponentInterval,
    CrossedBootstrap,
)
from uncertis.measurement.quality_control.unbalanced_studies import _gauss_legendre
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "BayesianVarianceComponents",
    "GibbsConditionalLaw",
    "EstimatedBaselineArl",
    "GaugeLayout",
    "GibbsState",
    "InverseGammaPrior",
    "crossed_cluster_bootstrap",
    "crossed_layout",
    "ewma_arl_estimated",
    "ewma_conditional_arl",
    "full_conditional_laws",
    "gibbs_variance_components",
    "log_joint_density",
    "one_way_layout",
    "shewhart_arl_estimated",
    "shewhart_conditional_arl",
]

_SQRT2 = math.sqrt(2.0)


@_equation("EQ-MEAS-MSA-024")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-MSA-024")
def _count(value: int, *, name: str, minimum: int) -> int:
    """Validate an integer option.

    Args:
        value: Candidate value.
        name: Option name for the message.
        minimum: Smallest accepted value.

    Returns:
        ``value``.

    Raises:
        ValueError: If ``value`` is not an integer of at least ``minimum``.

    References:
        [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


# ------------------------------------------------ Bayesian variance components


@dataclass(frozen=True)
class InverseGammaPrior:
    """Inverse-gamma prior ``IG(shape, scale)`` of a variance.

    The density is ``scale^shape / Gamma(shape) x^(-shape-1) exp(-scale / x)``.

    Attributes:
        shape: Shape ``alpha > 0``.
        scale: Scale ``beta > 0``, in squared units of the readings.

    References:
        [EQ-MEAS-MSA-024], [REF-GELMAN-2006].

    """

    shape: float
    scale: float

    @_equation("EQ-MEAS-MSA-024")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is not positive and finite.

        References:
            [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.shape, name="shape")
        b = require_finite_real(self.scale, name="scale")
        if not a > 0.0 or not b > 0.0:
            raise ValueError("inverse-gamma shape and scale must be positive")

    @_equation("EQ-MEAS-MSA-024")
    def log_pdf(self, x: float) -> float:
        """Return the log density at a positive variance.

        Args:
            x: Variance, positive.

        Returns:
            ``alpha log beta - lgamma(alpha) - (alpha + 1) log x - beta / x``.

        References:
            [EQ-MEAS-MSA-024].

        """
        return (
            self.shape * math.log(self.scale)
            - math.lgamma(self.shape)
            - (self.shape + 1.0) * math.log(x)
            - self.scale / x
        )


@dataclass(frozen=True)
class GaugeLayout:
    """Observations and factor structure of a random-effects gauge model.

    Attributes:
        kind: ``"one_way"`` or ``"crossed"``.
        y: Observations in the order of the input array.
        factors: Names of the random factors; the residual is ``"error"``.
        index: For every factor, the level of each observation.
        levels: Number of levels of every factor.
        shape: Array shape of the input: ``(groups, per_group)`` or
            ``(parts, operators, replicates)``.

    References:
        [EQ-MEAS-MSA-024].

    """

    kind: str
    y: tuple[float, ...]
    factors: tuple[str, ...]
    index: dict[str, tuple[int, ...]]
    levels: dict[str, int]
    shape: tuple[int, ...]


@_equation("EQ-MEAS-MSA-024")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
def one_way_layout(y: Sequence[Sequence[float]]) -> GaugeLayout:
    """Build the layout of the balanced one-way random model.

    Args:
        y: ``y[i][k]``, group ``i`` and reading ``k``; at least two groups of
            at least two readings, all of the same size.

    Returns:
        The layout with the single factor ``"group"``.

    Raises:
        ValueError: If the array is unbalanced, too small or not finite.

    Equation:
        [EQ-MEAS-MSA-024].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    a = len(y)
    if a < 2:
        raise ValueError("need at least two groups")
    n = len(y[0])
    if n < 2 or any(len(row) != n for row in y):
        raise ValueError("every group needs the same number of readings, at least 2")
    flat: list[float] = []
    index: list[int] = []
    for i, row in enumerate(y):
        for v in row:
            flat.append(require_finite_real(v, name="reading"))
            index.append(i)
    return GaugeLayout(
        "one_way",
        tuple(flat),
        ("group",),
        {"group": tuple(index)},
        {"group": a},
        (a, n),
    )


@_equation("EQ-MEAS-MSA-024")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.crossed_layout", operation="measurement.msa.crossed_gauge_layout"
)
def crossed_layout(y: Sequence[Sequence[Sequence[float]]]) -> GaugeLayout:
    """Build the layout of the balanced two-way crossed random model.

    Args:
        y: ``y[i][j][k]`` for part ``i``, operator ``j`` and replicate ``k``;
            balanced, at least two of each.

    Returns:
        The layout with the factors ``"part"``, ``"operator"`` and
        ``"interaction"``.

    Raises:
        ValueError: If the array is unbalanced, too small or not finite.

    Equation:
        [EQ-MEAS-MSA-024].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    p = len(y)
    if p < 2:
        raise ValueError("need at least two parts")
    o = len(y[0])
    if o < 2 or any(len(row) != o for row in y):
        raise ValueError("every part needs the same number of operators, at least 2")
    r = len(y[0][0])
    if r < 2 or any(len(cell) != r for row in y for cell in row):
        raise ValueError("every cell needs the same number of readings, at least 2")
    flat: list[float] = []
    ip: list[int] = []
    io: list[int] = []
    ii: list[int] = []
    for i in range(p):
        for j in range(o):
            for v in y[i][j]:
                flat.append(require_finite_real(v, name="reading"))
                ip.append(i)
                io.append(j)
                ii.append(i * o + j)
    return GaugeLayout(
        "crossed",
        tuple(flat),
        ("part", "operator", "interaction"),
        {"part": tuple(ip), "operator": tuple(io), "interaction": tuple(ii)},
        {"part": p, "operator": o, "interaction": p * o},
        (p, o, r),
    )


@dataclass(frozen=True)
class GibbsState:
    """A point of the augmented parameter space of the random model.

    Attributes:
        mu: General mean.
        effects: Random effects of every factor, one value per level.
        variances: Variances of the factors and ``"error"`` for the residual.

    References:
        [EQ-MEAS-MSA-024].

    """

    mu: float
    effects: dict[str, tuple[float, ...]]
    variances: dict[str, float]


@dataclass(frozen=True)
class GibbsConditionalLaw:
    """A full conditional law of the Gibbs sampler.

    Attributes:
        family: ``"normal"`` or ``"inverse_gamma"``.
        first: Mean (normal) or shape (inverse gamma).
        second: Variance (normal) or scale (inverse gamma).

    References:
        [EQ-MEAS-MSA-024].

    """

    family: Literal["normal", "inverse_gamma"]
    first: float
    second: float


@_equation("EQ-MEAS-MSA-024")
def _prior_map(
    layout: GaugeLayout, priors: InverseGammaPrior | dict[str, InverseGammaPrior] | None
) -> dict[str, InverseGammaPrior]:
    """Expand the prior argument to one prior for every variance.

    Args:
        layout: Model layout.
        priors: One prior for all variances, a mapping for some or all, or
            ``None`` for ``IG(1, 0.01)``.

    Returns:
        A prior for each factor and for ``"error"``.

    Raises:
        ValueError: If a key is unknown or a variance has no prior.

    References:
        [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

    """
    names = (*layout.factors, "error")
    if priors is None:
        priors = InverseGammaPrior(1.0, 0.01)
    if isinstance(priors, InverseGammaPrior):
        return {k: priors for k in names}
    unknown = set(priors) - set(names)
    if unknown:
        raise ValueError(f"unknown prior keys: {sorted(unknown)}")
    out = {k: priors[k] for k in names if k in priors}
    if len(out) != len(names):
        raise ValueError("a prior is needed for every variance")
    return out


@_equation("EQ-MEAS-MSA-024")
def _mu_prior(mu_prior: tuple[float, float] | None) -> tuple[float, float]:
    """Validate the normal prior of the mean.

    Args:
        mu_prior: ``(mean, variance)`` or ``None`` for a flat prior.

    Returns:
        ``(mean, precision)`` with precision zero for the flat prior.

    Raises:
        ValueError: If the variance is not positive.

    References:
        [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

    """
    if mu_prior is None:
        return 0.0, 0.0
    m0 = require_finite_real(mu_prior[0], name="mu_prior mean")
    v0 = require_finite_real(mu_prior[1], name="mu_prior variance")
    if not v0 > 0.0:
        raise ValueError("mu_prior variance must be positive")
    return m0, 1.0 / v0


@_equation("EQ-MEAS-MSA-024")
def _normal_law(
    total: float, count: int, var_e: float, var_f: float
) -> tuple[float, float]:
    """Return the conditional mean and variance of one random effect.

    Args:
        total: Sum of the partial residuals of the observations at the level.
        count: Number of observations at the level.
        var_e: Residual variance.
        var_f: Variance of the factor.

    Returns:
        ``(mean, variance)`` with precision ``count / var_e + 1 / var_f`` and
        mean ``(total / var_e) / precision``.

    References:
        [EQ-MEAS-MSA-024].

    """
    prec = count / var_e + 1.0 / var_f
    return (total / var_e) / prec, 1.0 / prec


@_equation("EQ-MEAS-MSA-024")
def _mean_law(
    total: float, count: int, var_e: float, m0: float, prec0: float
) -> tuple[float, float]:
    """Return the conditional mean and variance of the general mean.

    Args:
        total: Sum of the observations minus all random effects.
        count: Number of observations.
        var_e: Residual variance.
        m0: Prior mean.
        prec0: Prior precision, zero for a flat prior.

    Returns:
        ``(mean, variance)`` with precision ``count / var_e + prec0`` and
        mean ``(total / var_e + m0 prec0) / precision``.

    References:
        [EQ-MEAS-MSA-024].

    """
    prec = count / var_e + prec0
    return (total / var_e + m0 * prec0) / prec, 1.0 / prec


@_equation("EQ-MEAS-MSA-024")
def _state_fit(layout: GaugeLayout, state: GibbsState) -> list[float]:
    """Return the fitted value of every observation.

    Args:
        layout: Model layout.
        state: Parameter point.

    Returns:
        ``mu`` plus the effects of the levels the observation belongs to.

    Raises:
        ValueError: If an effect vector has the wrong length.

    References:
        [EQ-MEAS-MSA-024].

    """
    for f in layout.factors:
        if len(state.effects[f]) != layout.levels[f]:
            raise ValueError(f"effects of {f!r} need {layout.levels[f]} values")
    return [
        state.mu
        + math.fsum(state.effects[f][layout.index[f][o]] for f in layout.factors)
        for o in range(len(layout.y))
    ]


@_equation("EQ-MEAS-MSA-024")
@_source("REF-GELMAN-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.log_joint_density",
    operation="measurement.quality_control.posterior_log_density",
)
def log_joint_density(
    layout: GaugeLayout,
    state: GibbsState,
    *,
    priors: InverseGammaPrior | dict[str, InverseGammaPrior] | None = None,
    mu_prior: tuple[float, float] | None = None,
) -> float:
    """Return the unnormalised log joint density of data and parameters.

    The sum is ``sum_o log N(y_o; fit_o, sigma_e^2)`` plus
    ``log N(effect; 0, sigma_f^2)`` for every effect, plus the inverse-gamma
    log density of every variance and, for a proper prior, the normal log
    density of ``mu``. Every full conditional of the Gibbs sampler is this
    function seen as a function of one block.

    Args:
        layout: Model layout.
        state: Parameter point with positive variances.
        priors: Inverse-gamma prior(s) of the variances.
        mu_prior: ``(mean, variance)`` of a normal prior of ``mu`` or
            ``None`` for a flat prior.

    Returns:
        The log density.

    Raises:
        ValueError: If a variance is not positive or a prior is incomplete.

    Equation:
        [EQ-MEAS-MSA-024].

    References:
        [REF-GELMAN-2006].

    """
    pri = _prior_map(layout, priors)
    m0, prec0 = _mu_prior(mu_prior)
    fit = _state_fit(layout, state)
    names = (*layout.factors, "error")
    for k in names:
        if not state.variances[k] > 0.0:
            raise ValueError("variances must be positive")
    var_e = state.variances["error"]
    total = -0.5 * math.fsum(
        (v - f) ** 2 / var_e + math.log(2.0 * math.pi * var_e)
        for v, f in zip(layout.y, fit, strict=True)
    )
    for f in layout.factors:
        var_f = state.variances[f]
        total += -0.5 * math.fsum(
            e * e / var_f + math.log(2.0 * math.pi * var_f) for e in state.effects[f]
        )
    for k in names:
        total += pri[k].log_pdf(state.variances[k])
    if prec0 > 0.0:
        total += -0.5 * prec0 * (state.mu - m0) ** 2
    return total


@_equation("EQ-MEAS-MSA-024")
@_source("REF-GELMAN-2006", where=None, relation="background")
def full_conditional_laws(
    layout: GaugeLayout,
    state: GibbsState,
    *,
    priors: InverseGammaPrior | dict[str, InverseGammaPrior] | None = None,
    mu_prior: tuple[float, float] | None = None,
) -> dict[str, GibbsConditionalLaw]:
    """State every full conditional law at a parameter point.

    Keys: ``"mu"``; ``"effect:<factor>:<level>"`` for each random effect
    (normal); ``"<factor>"`` and ``"error"`` for the variances (inverse
    gamma). The effect of a level has precision
    ``n_l / sigma_e^2 + 1 / sigma_f^2``; a variance has shape
    ``alpha + L / 2`` and scale ``beta + sum(effect^2) / 2`` (the residual:
    ``alpha + N / 2`` and ``beta + sum(residual^2) / 2``).

    Args:
        layout: Model layout.
        state: Parameter point; each law conditions on the other blocks.
        priors: Inverse-gamma prior(s) of the variances.
        mu_prior: ``(mean, variance)`` of a normal prior of ``mu`` or
            ``None`` for a flat prior.

    Returns:
        The laws keyed as described.

    Raises:
        ValueError: If a variance is not positive or a prior is incomplete.

    Equation:
        [EQ-MEAS-MSA-024].

    References:
        [REF-GELMAN-2006].

    """
    pri = _prior_map(layout, priors)
    m0, prec0 = _mu_prior(mu_prior)
    fit = _state_fit(layout, state)
    var = state.variances
    for k in (*layout.factors, "error"):
        if not var[k] > 0.0:
            raise ValueError("variances must be positive")
    n_obs = len(layout.y)
    resid = [v - f for v, f in zip(layout.y, fit, strict=True)]
    laws: dict[str, GibbsConditionalLaw] = {}
    mean, variance = _mean_law(
        math.fsum(resid) + n_obs * state.mu, n_obs, var["error"], m0, prec0
    )
    laws["mu"] = GibbsConditionalLaw("normal", mean, variance)
    for f in layout.factors:
        sums = [0.0] * layout.levels[f]
        counts = [0] * layout.levels[f]
        for o, lev in enumerate(layout.index[f]):
            sums[lev] += resid[o]
            counts[lev] += 1
        for lev in range(layout.levels[f]):
            eff = state.effects[f][lev]
            mean, variance = _normal_law(
                sums[lev] + counts[lev] * eff, counts[lev], var["error"], var[f]
            )
            laws[f"effect:{f}:{lev}"] = GibbsConditionalLaw("normal", mean, variance)
        laws[f] = GibbsConditionalLaw(
            "inverse_gamma",
            pri[f].shape + layout.levels[f] / 2.0,
            pri[f].scale + 0.5 * math.fsum(e * e for e in state.effects[f]),
        )
    laws["error"] = GibbsConditionalLaw(
        "inverse_gamma",
        pri["error"].shape + n_obs / 2.0,
        pri["error"].scale + 0.5 * math.fsum(e * e for e in resid),
    )
    return laws


@dataclass(frozen=True)
class BayesianVarianceComponents:
    """Credible intervals of the variance components from the Gibbs sampler.

    Attributes:
        layout: ``"one_way"`` or ``"crossed"``.
        level: Credible mass of the equal-tailed intervals.
        draws: Number of retained draws.
        burn_in: Number of discarded sweeps.
        intervals: Equal-tailed intervals keyed by quantity; the estimate is
            the posterior mean. One way: ``"between"``, ``"within"``,
            ``"total"``, ``"icc"``. Crossed: ``"repeatability"``,
            ``"interaction"``, ``"operator"``, ``"part"``, ``"grr_variance"``,
            ``"percent_contribution"``, ``"percent_study_variation"`` and
            ``"ndc"``.
        chains: Retained draws of every quantity and of ``"mu"``.
        notes: Warnings that belong next to the intervals.

    References:
        [EQ-MEAS-MSA-024].

    """

    layout: str
    level: float
    draws: int
    burn_in: int
    intervals: dict[str, ComponentInterval]
    chains: dict[str, tuple[float, ...]]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-024")
@_source("REF-GELMAN-2006", where=None, relation="background")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.gibbs_variance_components",
    operation="measurement.quality_control.variance_components",
)
def gibbs_variance_components(
    layout: GaugeLayout,
    *,
    priors: InverseGammaPrior | dict[str, InverseGammaPrior] | None = None,
    mu_prior: tuple[float, float] | None = None,
    level: float = 0.95,
    draws: int = 2000,
    burn_in: int = 500,
    seed: int | RandomStream | None = 0,
    ndc_multiplier: float = 1.41,
) -> BayesianVarianceComponents:
    """Sample the posterior of the variance components by Gibbs sampling.

    One sweep draws, in order, the mean, the random effects of every factor
    and the variances of the factors and of the residual, each from its full
    conditional law (see :func:`full_conditional_laws`). The chain starts at
    the grand mean, zero effects and equal positive variances. The intervals
    are equal-tailed. The gauge ratios of the crossed model use the sampled
    variances directly (``GRR = repeatability + operator + interaction``),
    so no truncation is needed and the ratios are posterior functionals.

    Args:
        layout: Layout from :func:`one_way_layout` or :func:`crossed_layout`.
        priors: Inverse-gamma prior(s); the default ``IG(1, 0.01)`` has the
            squared units of the readings and should be set by the caller.
        mu_prior: ``(mean, variance)`` of a normal prior of ``mu`` or
            ``None`` for a flat prior.
        level: Credible mass.
        draws: Retained sweeps, at least 100.
        burn_in: Discarded sweeps, at least 0.
        seed: Seed or random stream.
        ndc_multiplier: Multiplier of the distinct-category count.

    Returns:
        The intervals, each labelled ``"Gibbs credible interval
        (equal-tailed)"``, and the chains.

    Raises:
        ValueError: If an option is invalid or the data are constant.

    Equation:
        [EQ-MEAS-MSA-024].

    References:
        [REF-GELMAN-2006], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    p_level = _level(level)
    n_draws = _count(draws, name="draws", minimum=100)
    n_burn = _count(burn_in, name="burn_in", minimum=0)
    mult = require_finite_real(ndc_multiplier, name="ndc_multiplier")
    if not mult > 0.0:
        raise ValueError("ndc_multiplier must be positive")
    pri = _prior_map(layout, priors)
    m0, prec0 = _mu_prior(mu_prior)
    rng: random.Random = resolve_stream(seed).generator()
    y = layout.y
    n_obs = len(y)
    grand = math.fsum(y) / n_obs
    spread = math.fsum((v - grand) ** 2 for v in y) / (n_obs - 1)
    if not spread > 0.0:
        raise ValueError("the readings are constant")
    names = (*layout.factors, "error")
    var = {k: spread / len(names) for k in names}
    mu = grand
    eff = {f: [0.0] * layout.levels[f] for f in layout.factors}
    fit = [mu] * n_obs
    members: dict[str, list[list[int]]] = {}
    for f in layout.factors:
        groups: list[list[int]] = [[] for _ in range(layout.levels[f])]
        for o, lev in enumerate(layout.index[f]):
            groups[lev].append(o)
        members[f] = groups
    keep: dict[str, list[float]] = {k: [] for k in ("mu", *names)}
    for sweep in range(n_burn + n_draws):
        var_e = var["error"]
        total = sum(y) - sum(fit) + n_obs * mu
        mean, variance = _mean_law(total, n_obs, var_e, m0, prec0)
        new = rng.gauss(mean, math.sqrt(variance))
        delta = new - mu
        mu = new
        fit = [v + delta for v in fit]
        for f in layout.factors:
            for lev, obs in enumerate(members[f]):
                partial = sum(y[o] - fit[o] for o in obs) + len(obs) * eff[f][lev]
                mean, variance = _normal_law(partial, len(obs), var_e, var[f])
                new = rng.gauss(mean, math.sqrt(variance))
                delta = new - eff[f][lev]
                eff[f][lev] = new
                for o in obs:
                    fit[o] += delta
            shape = pri[f].shape + layout.levels[f] / 2.0
            scale = pri[f].scale + 0.5 * sum(e * e for e in eff[f])
            var[f] = scale / rng.gammavariate(shape, 1.0)
        shape = pri["error"].shape + n_obs / 2.0
        scale = pri["error"].scale + 0.5 * sum(
            (v - f) ** 2 for v, f in zip(y, fit, strict=True)
        )
        var["error"] = scale / rng.gammavariate(shape, 1.0)
        if sweep >= n_burn:
            keep["mu"].append(mu)
            for k in names:
                keep[k].append(var[k])
    chains: dict[str, list[float]] = {"mu": keep["mu"]}
    if layout.kind == "one_way":
        chains["between"] = keep["group"]
        chains["within"] = keep["error"]
        chains["total"] = [
            b + w for b, w in zip(keep["group"], keep["error"], strict=True)
        ]
        chains["icc"] = [
            b / (b + w) for b, w in zip(keep["group"], keep["error"], strict=True)
        ]
    else:
        e = keep["error"]
        op = keep["operator"]
        po = keep["interaction"]
        pt = keep["part"]
        grr = [a + b + c for a, b, c in zip(e, op, po, strict=True)]
        chains["repeatability"] = e
        chains["interaction"] = po
        chains["operator"] = op
        chains["part"] = pt
        chains["grr_variance"] = grr
        chains["percent_contribution"] = [
            100.0 * g / (g + q) for g, q in zip(grr, pt, strict=True)
        ]
        chains["percent_study_variation"] = [
            100.0 * math.sqrt(g / (g + q)) for g, q in zip(grr, pt, strict=True)
        ]
        chains["ndc"] = [mult * math.sqrt(q / g) for g, q in zip(grr, pt, strict=True)]
    a = 0.5 - p_level / 2.0
    label = "Gibbs credible interval (equal-tailed)"
    out: dict[str, ComponentInterval] = {}
    for k, vals in chains.items():
        if k == "mu":
            continue
        s = sorted(vals)
        out[k] = ComponentInterval(
            k,
            math.fsum(vals) / len(vals),
            _quantile(s, a),
            _quantile(s, 1.0 - a),
            p_level,
            label,
        )
    notes = (
        "equal-tailed credible intervals of the declared prior; their "
        "frequentist coverage depends on the prior and on the number of "
        "levels of each factor",
        "the draws are autocorrelated; the number of retained sweeps is not "
        "an effective sample size",
    )
    return BayesianVarianceComponents(
        layout.kind,
        p_level,
        n_draws,
        n_burn,
        out,
        {k: tuple(v) for k, v in chains.items()},
        notes,
    )


# ------------------------------------------------------ unit-level resampling


@_equation("EQ-MEAS-MSA-001")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
def _crossed_components(
    y: Sequence[Sequence[Sequence[float]]], rows: Sequence[int], o: int, r: int
) -> tuple[float, float, float, float]:
    """Return the four ANOVA variance components of a resampled part list.

    Args:
        y: ``y[i][j][k]`` of the study.
        rows: Parts to use, in order; a part may appear more than once.
        o: Number of operators.
        r: Number of replicates.

    Returns:
        Repeatability, interaction, operator and part components of the
        method-of-moments estimator of [EQ-MEAS-MSA-001], untruncated.

    References:
        [EQ-MEAS-MSA-001], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    p = len(rows)
    cell = [[math.fsum(y[i][j]) / r for j in range(o)] for i in rows]
    part = [math.fsum(row) / o for row in cell]
    oper = [math.fsum(cell[a][j] for a in range(p)) / p for j in range(o)]
    grand = math.fsum(part) / p
    ss_p = o * r * math.fsum((m - grand) ** 2 for m in part)
    ss_o = p * r * math.fsum((m - grand) ** 2 for m in oper)
    ss_po = r * math.fsum(
        (cell[a][j] - part[a] - oper[j] + grand) ** 2
        for a in range(p)
        for j in range(o)
    )
    ss_e = math.fsum(
        (v - cell[a][j]) ** 2
        for a, i in enumerate(rows)
        for j in range(o)
        for v in y[i][j]
    )
    ms_p = ss_p / (p - 1)
    ms_o = ss_o / (o - 1)
    ms_po = ss_po / ((p - 1) * (o - 1))
    ms_e = ss_e / (p * o * (r - 1))
    return (
        ms_e,
        (ms_po - ms_e) / r,
        (ms_o - ms_po) / (p * r),
        (ms_p - ms_po) / (o * r),
    )


@_equation("EQ-MEAS-MSA-002")
@_equation("EQ-MEAS-MSA-025")
@_source("REF-EFRON-TIBSHIRANI-1993", where=None, relation="background")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.crossed_cluster_bootstrap",
    operation="measurement.msa.gauge_components_bootstrap",
)
def crossed_cluster_bootstrap(
    y: Sequence[Sequence[Sequence[float]]],
    *,
    resample: Literal["parts", "readings"] = "parts",
    level: float = 0.95,
    replicates: int = 999,
    seed: int | RandomStream | None = 0,
    ndc_multiplier: float = 1.41,
) -> CrossedBootstrap:
    """Bootstrap the gauge ratios by resampling parts as units.

    With ``resample="parts"`` each replicate draws ``p`` parts with
    replacement and carries every operator and replicate of a drawn part
    along, so the dependence of the readings within a part is kept. The
    operators stay the study's operators: the interval describes the
    sampling variability of the parts and treats the operators as fixed
    (derived here). With ``resample="readings"`` the replicates inside every
    part-operator cell are redrawn with replacement and the parts stay
    fixed; this treats single readings as the units, leaves the part-to-part
    variability out of the bootstrap distribution and gives intervals that
    are too narrow. It is offered as the comparison, not as a method.
    Components, ``GRR``, percent contribution, percent study variation and
    ndc of a replicate follow [EQ-MEAS-MSA-002]; the interval is the
    percentile interval. A replicate whose gauge variance is zero is skipped
    and counted in the notes.

    Args:
        y: ``y[i][j][k]`` for part, operator and replicate; balanced.
        resample: ``"parts"`` (the unit) or ``"readings"`` (the comparison).
        level: Coverage probability.
        replicates: Number of bootstrap replicates, at least 100.
        seed: Seed or random stream.
        ndc_multiplier: Multiplier of the distinct-category count.

    Returns:
        The percentile intervals, labelled ``"cluster bootstrap by parts
        (percentile)"`` or ``"naive bootstrap of readings (percentile)"``.

    Raises:
        ValueError: If the array or an option is invalid.

    Equation:
        [EQ-MEAS-MSA-025].

    References:
        [REF-EFRON-TIBSHIRANI-1993], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    p_level = _level(level)
    n_rep = _count(replicates, name="replicates", minimum=100)
    if resample not in ("parts", "readings"):
        raise ValueError("resample must be 'parts' or 'readings'")
    mult = require_finite_real(ndc_multiplier, name="ndc_multiplier")
    if not mult > 0.0:
        raise ValueError("ndc_multiplier must be positive")
    study: CrossedGaugeStudy = crossed_gauge_study(y)
    p, o, r = study.parts, study.operators, study.replicates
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
    base = list(range(p))
    skipped = 0
    for _ in range(n_rep):
        if resample == "parts":
            rows = [rng.randrange(p) for _ in range(p)]
            e, po, op, pt = _crossed_components(y, rows, o, r)
        else:
            alt = [
                [[rng.choice(y[i][j]) for _ in range(r)] for j in range(o)]
                for i in range(p)
            ]
            e, po, op, pt = _crossed_components(alt, base, o, r)
        grr = e + max(op, 0.0) + max(po, 0.0)
        part = max(pt, 0.0)
        if not grr > 0.0:
            skipped += 1
            continue
        draws["repeatability"].append(e)
        draws["interaction"].append(po)
        draws["operator"].append(op)
        draws["part"].append(pt)
        draws["grr_variance"].append(grr)
        draws["percent_contribution"].append(100.0 * grr / (grr + part))
        draws["percent_study_variation"].append(100.0 * math.sqrt(grr / (grr + part)))
        draws["ndc"].append(mult * math.sqrt(part / grr))
    if len(draws["ndc"]) < 100:
        raise ValueError("too few usable bootstrap replicates")
    comp = study.components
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
    label = (
        "cluster bootstrap by parts (percentile)"
        if resample == "parts"
        else "naive bootstrap of readings (percentile)"
    )
    out = {}
    for k in names:
        vals = sorted(draws[k])
        out[k] = ComponentInterval(
            k, point[k], _quantile(vals, a), _quantile(vals, 1.0 - a), p_level, label
        )
    notes = [
        "percentile intervals of variance components are not guaranteed to "
        "reach the nominal level; the estimators are smooth functions of "
        "part-level averages, so the coverage approaches the nominal level "
        "as the number of parts grows"
    ]
    if resample == "parts":
        notes.append(
            "the operators are treated as fixed; operator sampling "
            "variability is not in the interval"
        )
    else:
        notes.append(
            "readings are resampled inside cells; part-to-part variability "
            "is not resampled and the intervals are anti-conservative"
        )
    if skipped:
        notes.append(f"{skipped} replicates with zero gauge variance were skipped")
    if study.negative_components:
        notes.append(f"raw negative estimates: {', '.join(study.negative_components)}")
    return CrossedBootstrap(study, p_level, n_rep, out, tuple(notes))


# ----------------------------------------- run lengths with estimated baseline


@_equation("EQ-MEAS-MSA-026")
def _tail(x: float) -> float:
    """Return the standard normal upper tail ``1 - Phi(x)``.

    Args:
        x: Argument.

    Returns:
        ``erfc(x / sqrt 2) / 2``.

    References:
        [EQ-MEAS-MSA-026]. Evaluates ``Q(x) = erfc(x / sqrt 2) / 2``.

    """
    return 0.5 * math.erfc(x / _SQRT2)


@_equation("EQ-MEAS-MSA-026")
@_source("REF-ROBERTS-1959", where=None, relation="background")
@_scientific_method(
    "uncertis.shewhart_conditional_arl",
    operation="measurement.quality_control.conditional_arl",
)
def shewhart_conditional_arl(
    mean_error: float, scale_ratio: float, *, n: int, width: float, shift: float = 0.0
) -> float:
    """Return the run length of a Shewhart chart given its estimated baseline.

    The chart plots subgroup means of size ``n`` against the limits
    ``xbarbar +- L sigma_hat / sqrt n``. With ``xbarbar = mu0 + sigma z``
    (``mean_error`` is ``z``), ``sigma_hat = sigma w`` (``scale_ratio`` is
    ``w``) and a process mean ``mu0 + sigma delta``, the statistic
    ``xi = sqrt n (xbar - xbarbar) / sigma`` is ``N(a, 1)`` with
    ``a = sqrt n (delta - z)`` and the signal probability is
    ``p = Q(L w - a) + Q(L w + a)``; the run length is geometric with mean
    ``1 / p``.

    Args:
        mean_error: ``z = (xbarbar - mu0) / sigma``, the error of the
            estimated centre in units of the true standard deviation.
        scale_ratio: ``w = sigma_hat / sigma``, positive.
        n: Subgroup size of the monitored means.
        width: Limit multiplier ``L > 0``.
        shift: Process mean shift ``delta`` in units of ``sigma``.

    Returns:
        ``1 / p``.

    Raises:
        ValueError: If an input is out of range.

    Equation:
        [EQ-MEAS-MSA-026].

    References:
        [REF-ROBERTS-1959].

    """
    z = require_finite_real(mean_error, name="mean_error")
    w = require_finite_real(scale_ratio, name="scale_ratio")
    big_l = require_finite_real(width, name="width")
    d = require_finite_real(shift, name="shift")
    size = _count(n, name="n", minimum=1)
    if not w > 0.0 or not big_l > 0.0:
        raise ValueError("scale_ratio and width must be positive")
    a = math.sqrt(size) * (d - z)
    return 1.0 / (_tail(big_l * w - a) + _tail(big_l * w + a))


@_equation("EQ-MEAS-MSA-026")
def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a small dense system by Gaussian elimination with pivoting.

    Args:
        matrix: Square matrix, overwritten.
        rhs: Right-hand side, overwritten.

    Returns:
        The solution vector.

    Raises:
        ValueError: If the matrix is singular.

    References:
        [EQ-MEAS-MSA-026]. Solves ``A x = b``.

    """
    n = len(rhs)
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(matrix[i][c]))
        if abs(matrix[piv][c]) < 1e-300:
            raise ValueError("singular system")
        if piv != c:
            matrix[c], matrix[piv] = matrix[piv], matrix[c]
            rhs[c], rhs[piv] = rhs[piv], rhs[c]
        row = matrix[c]
        inv = 1.0 / row[c]
        for i in range(c + 1, n):
            f = matrix[i][c] * inv
            if f != 0.0:
                ri = matrix[i]
                for j in range(c, n):
                    ri[j] -= f * row[j]
                rhs[i] -= f * rhs[c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i] - math.fsum(matrix[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / matrix[i][i]
    return x


@_equation("EQ-MEAS-MSA-026")
@_source("REF-BROOK-EVANS-1972", where=None, relation="background")
@_source("REF-ROBERTS-1959", where=None, relation="background")
@_scientific_method(
    "uncertis.ewma_conditional_arl",
    operation="measurement.quality_control.conditional_arl",
)
def ewma_conditional_arl(
    mean_error: float,
    scale_ratio: float,
    *,
    n: int,
    smoothing: float,
    width: float,
    shift: float = 0.0,
    nodes: int = 24,
) -> float:
    """Return the run length of an EWMA chart given its estimated baseline.

    The EWMA of the subgroup means starts at the estimated centre and has the
    limits ``xbarbar +- L sigma_hat sqrt(lambda / (2 - lambda)) / sqrt n``.
    In the units ``xi = sqrt n (xbar - xbarbar) / sigma`` (see
    :func:`shewhart_conditional_arl`) the statistic is
    ``s_t = lambda xi_t + (1 - lambda) s_(t-1)`` with ``xi_t ~ N(a, 1)`` and
    the band is ``(-H, H)`` with ``H = L w sqrt(lambda / (2 - lambda))``. The
    run length from ``s`` solves the integral equation
    ``R(s) = 1 + int_(-H)^H R(v) lambda^-1 phi((v - (1 - lambda) s) / lambda - a) dv``,
    which is solved by the Nystrom method on a Gauss-Legendre rule.

    Args:
        mean_error: ``z = (xbarbar - mu0) / sigma``.
        scale_ratio: ``w = sigma_hat / sigma``, positive.
        n: Subgroup size.
        smoothing: ``lambda`` in ``(0, 1]``.
        width: Limit multiplier ``L > 0``.
        shift: Process mean shift in units of ``sigma``.
        nodes: Gauss-Legendre nodes, at least 8.

    Returns:
        ``R(0)``.

    Raises:
        ValueError: If an input is out of range.

    Equation:
        [EQ-MEAS-MSA-026].

    References:
        [REF-ROBERTS-1959], [REF-BROOK-EVANS-1972].

    """
    z = require_finite_real(mean_error, name="mean_error")
    w = require_finite_real(scale_ratio, name="scale_ratio")
    big_l = require_finite_real(width, name="width")
    d = require_finite_real(shift, name="shift")
    lam = require_finite_real(smoothing, name="smoothing")
    size = _count(n, name="n", minimum=1)
    count = _count(nodes, name="nodes", minimum=8)
    if not w > 0.0 or not big_l > 0.0 or not 0.0 < lam <= 1.0:
        raise ValueError("need scale_ratio > 0, width > 0 and 0 < smoothing <= 1")
    a = math.sqrt(size) * (d - z)
    half = big_l * w * math.sqrt(lam / (2.0 - lam))
    xs, ws = _gauss_legendre(count)
    v = [half * x for x in xs]
    om = [half * q for q in ws]
    norm = 1.0 / (lam * math.sqrt(2.0 * math.pi))

    def kernel(s: float, t: float) -> float:
        """Return the transition density from ``s`` to ``t``.

        Args:
            s: Current statistic.
            t: Next statistic.

        Returns:
            ``lambda^-1 phi((t - (1 - lambda) s) / lambda - a)``.

        References:
            [EQ-MEAS-MSA-026].

        """
        u = (t - (1.0 - lam) * s) / lam - a
        return norm * math.exp(-0.5 * u * u)

    system = [
        [(1.0 if i == j else 0.0) - om[j] * kernel(v[i], v[j]) for j in range(count)]
        for i in range(count)
    ]
    sol = _solve(system, [1.0] * count)
    return 1.0 + math.fsum(om[j] * kernel(0.0, v[j]) * sol[j] for j in range(count))


@dataclass(frozen=True)
class EstimatedBaselineArl:
    """Average run length of a chart whose baseline is estimated.

    Attributes:
        chart: ``"shewhart"`` or ``"ewma"``.
        value: Average of the run length given the estimates over their
            sampling law.
        known_parameter_arl: Run length of the same chart with the true
            centre and standard deviation.
        reference_samples: Number ``m`` of reference samples.
        subgroup_size: Subgroup size ``n``.
        variance_df: Degrees of freedom of the variance estimate.
        width: Limit multiplier ``L``.
        smoothing: ``lambda`` for the EWMA chart, ``1.0`` for Shewhart.
        shift: Process shift in units of ``sigma``.
        finite_expectation: Whether the tail condition for a finite average
            holds; when ``False`` the value depends on the truncation of the
            integral and is not an average run length.
        relative_change: Relative difference between the last two
            quadrature refinements.
        notes: Statements that belong next to the value.

    References:
        [EQ-MEAS-MSA-026].

    """

    chart: str
    value: float
    known_parameter_arl: float
    reference_samples: int
    subgroup_size: int
    variance_df: int
    width: float
    smoothing: float
    shift: float
    finite_expectation: bool
    relative_change: float
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-026")
def _finite_condition(m: int, df: int, width: float, kappa: float) -> bool:
    """Return whether the average run length is finite (tail condition).

    The run length given the estimates grows like
    ``exp((L w + kappa u / sqrt m)^2 / 2)`` in the tail, where ``u`` is the
    standardised centre error and ``w`` the scale ratio; the integrand is
    integrable when the quadratic form of that exponent minus the log
    densities ``u^2 / 2`` and ``df w^2 / 2`` is negative definite.

    Args:
        m: Number of reference samples.
        df: Degrees of freedom of the variance estimate.
        width: Limit multiplier ``L``.
        kappa: ``1`` (Shewhart) or ``sqrt((2 - lambda) / lambda)`` (EWMA).

    Returns:
        ``True`` when ``df > L^2``, ``m > kappa^2`` and
        ``(df - L^2)(1 - kappa^2 / m) > L^2 kappa^2 / m``.

    References:
        [EQ-MEAS-MSA-026]. Derived here by the Laplace tail argument.

    """
    c = kappa * kappa / m
    if df <= width * width or c >= 1.0:
        return False
    return (df - width * width) * (1.0 - c) > width * width * c


@_equation("EQ-MEAS-MSA-026")
def _average_arl(
    conditional: Callable[[float, float], float],
    *,
    m: int,
    n: int,
    df: int,
    symmetric: bool,
    panels: tuple[int, int],
    order: int,
) -> tuple[float, float]:
    """Average a conditional run length over the law of the estimates.

    The centre error is ``z = u / sqrt(m n)`` with ``u ~ N(0, 1)`` and the
    scale ratio is ``w = sqrt(chi^2_df / df)``. The double integral
    ``int int g(u, w) phi(u) f(w) du dw`` is computed by a composite
    Gauss-Legendre rule over ``|u| <= 9`` and the central
    ``1 - 2e-13`` of the law of ``w``, at two panel counts.

    Args:
        conditional: Callable ``g(z, w)`` returning the run length.
        m: Number of reference samples.
        n: Subgroup size.
        df: Degrees of freedom of the variance estimate.
        symmetric: Whether ``g(-z, w) = g(z, w)`` (integrate half of ``u``).
        panels: Panel counts of the coarse and the fine rule.
        order: Nodes per panel.

    Returns:
        The fine-rule value and the relative change from the coarse rule.

    References:
        [EQ-MEAS-MSA-026]. Integrates ``E[g(z, w)]`` numerically.

    """
    law = ChiSquare(float(df))
    w_lo = math.sqrt(law.quantile(1e-13) / df)
    w_hi = math.sqrt(law.quantile(1.0 - 1e-13) / df)
    log_c = math.log(2.0) + (df / 2.0) * math.log(df / 2.0) - math.lgamma(df / 2.0)
    xs, ws = _gauss_legendre(order)
    scale = 1.0 / math.sqrt(m * n)

    def rule(k: int) -> float:
        """Return the composite rule with ``k`` panels per dimension.

        Args:
            k: Panels per dimension.

        Returns:
            The approximate expectation.

        References:
            [EQ-MEAS-MSA-026]. Evaluates the double integral.

        """
        u_lo = 0.0 if symmetric else -9.0
        u_pts: list[tuple[float, float]] = []
        h = (9.0 - u_lo) / k
        for i in range(k):
            mid = u_lo + (i + 0.5) * h
            for x, q in zip(xs, ws, strict=True):
                u = mid + 0.5 * h * x
                u_pts.append(
                    (u, 0.5 * h * q * math.exp(-0.5 * u * u) / math.sqrt(2 * math.pi))
                )
        hw = (w_hi - w_lo) / k
        w_pts: list[tuple[float, float]] = []
        for i in range(k):
            mid = w_lo + (i + 0.5) * hw
            for x, q in zip(xs, ws, strict=True):
                w = mid + 0.5 * hw * x
                dens = math.exp(log_c + (df - 1.0) * math.log(w) - 0.5 * df * w * w)
                w_pts.append((w, 0.5 * hw * q * dens))
        total = 0.0
        for u, wu in u_pts:
            for w, ww in w_pts:
                total += wu * ww * conditional(u * scale, w)
        return 2.0 * total if symmetric else total

    coarse = rule(panels[0])
    fine = rule(panels[1])
    return fine, abs(fine - coarse) / abs(fine)


@_equation("EQ-MEAS-MSA-026")
def _baseline_inputs(
    m: int, n: int, df: int | None, width: float, shift: float
) -> tuple[int, int, int, float, float]:
    """Validate the common inputs of the estimated-baseline run lengths.

    Args:
        m: Reference samples.
        n: Subgroup size.
        df: Degrees of freedom of the variance estimate or ``None``.
        width: Limit multiplier.
        shift: Process shift.

    Returns:
        ``(m, n, df, width, shift)`` with the default ``df`` filled in:
        ``m (n - 1)`` for ``n > 1`` and ``m - 1`` for ``n = 1``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-MSA-026]. No mathematical equation is evaluated beyond the
        default degrees of freedom.

    """
    mm = _count(m, name="m", minimum=2)
    nn = _count(n, name="n", minimum=1)
    nu = (
        (mm * (nn - 1) if nn > 1 else mm - 1)
        if df is None
        else _count(df, name="df", minimum=1)
    )
    big_l = require_finite_real(width, name="width")
    d = require_finite_real(shift, name="shift")
    if not big_l > 0.0:
        raise ValueError("width must be positive")
    return mm, nn, nu, big_l, d


@_equation("EQ-MEAS-MSA-026")
@_source("REF-ROBERTS-1959", where=None, relation="background")
@_scientific_method(
    "uncertis.shewhart_arl_estimated",
    operation="stats.control_chart.average_run_length",
)
def shewhart_arl_estimated(
    m: int,
    *,
    n: int = 1,
    width: float = 3.0,
    shift: float = 0.0,
    df: int | None = None,
    panels: tuple[int, int] = (3, 6),
    order: int = 12,
) -> EstimatedBaselineArl:
    """Return the average run length of a Shewhart chart with estimated limits.

    The centre is the mean of ``m n`` reference readings, so its error has
    standard deviation ``sigma / sqrt(m n)``, and ``sigma_hat^2 = sigma^2
    chi^2_df / df`` independent of it (``df = m (n - 1)`` from pooled
    within-subgroup variances, or ``m - 1`` for ``n = 1``). The result is the
    mean over these laws of ``1 / p`` from
    :func:`shewhart_conditional_arl`.

    Args:
        m: Number of reference samples (subgroups), at least 2.
        n: Subgroup size of the reference and of the monitored means.
        width: Limit multiplier ``L``.
        shift: Process shift in units of ``sigma``.
        df: Degrees of freedom of the variance estimate; default as above.
        panels: Panel counts of the coarse and fine integration rules.
        order: Gauss-Legendre nodes per panel.

    Returns:
        The average run length and the known-parameter run length.

    Raises:
        ValueError: If an input is out of range.

    Equation:
        [EQ-MEAS-MSA-026].

    References:
        [REF-ROBERTS-1959].

    """
    mm, nn, nu, big_l, d = _baseline_inputs(m, n, df, width, shift)

    def cond(z: float, w: float) -> float:
        """Return the conditional run length.

        Args:
            z: Centre error in units of ``sigma``.
            w: Scale ratio.

        Returns:
            ``1 / p``.

        References:
            [EQ-MEAS-MSA-026].

        """
        return shewhart_conditional_arl(z, w, n=nn, width=big_l, shift=d)

    value, change = _average_arl(
        cond, m=mm, n=nn, df=nu, symmetric=d == 0.0, panels=panels, order=order
    )
    known = shewhart_conditional_arl(0.0, 1.0, n=nn, width=big_l, shift=d)
    ok = _finite_condition(mm, nu, big_l, 1.0)
    return EstimatedBaselineArl(
        "shewhart",
        value,
        known,
        mm,
        nn,
        nu,
        big_l,
        1.0,
        d,
        ok,
        change,
        _arl_notes(ok),
    )


@_equation("EQ-MEAS-MSA-014")
@_equation("EQ-MEAS-MSA-026")
@_source("REF-BROOK-EVANS-1972", where=None, relation="background")
@_source("REF-ROBERTS-1959", where=None, relation="background")
@_scientific_method(
    "uncertis.ewma_arl_estimated",
    operation="measurement.quality_control.average_run_length",
)
def ewma_arl_estimated(
    m: int,
    *,
    smoothing: float,
    width: float,
    n: int = 1,
    shift: float = 0.0,
    df: int | None = None,
    nodes: int = 24,
    panels: tuple[int, int] = (2, 4),
    order: int = 10,
) -> EstimatedBaselineArl:
    """Return the average run length of an EWMA chart with estimated limits.

    Same sampling law of the estimates as :func:`shewhart_arl_estimated`; the
    run length given the estimates is :func:`ewma_conditional_arl`. The
    asymptotic limits are used, as in [EQ-MEAS-MSA-014].

    Args:
        m: Number of reference samples (subgroups), at least 2.
        smoothing: ``lambda`` in ``(0, 1]``.
        width: Limit multiplier ``L``.
        n: Subgroup size.
        shift: Process shift in units of ``sigma``.
        df: Degrees of freedom of the variance estimate.
        nodes: Nystrom nodes of the inner integral equation.
        panels: Panel counts of the coarse and fine integration rules.
        order: Gauss-Legendre nodes per panel of the outer rule.

    Returns:
        The average run length and the known-parameter run length.

    Raises:
        ValueError: If an input is out of range.

    Equation:
        [EQ-MEAS-MSA-026].

    References:
        [REF-ROBERTS-1959], [REF-BROOK-EVANS-1972].

    """
    mm, nn, nu, big_l, d = _baseline_inputs(m, n, df, width, shift)
    lam = require_finite_real(smoothing, name="smoothing")
    if not 0.0 < lam <= 1.0:
        raise ValueError("smoothing must lie in (0, 1]")

    def cond(z: float, w: float) -> float:
        """Return the conditional run length.

        Args:
            z: Centre error in units of ``sigma``.
            w: Scale ratio.

        Returns:
            ``R(0)`` of the integral equation.

        References:
            [EQ-MEAS-MSA-026].

        """
        return ewma_conditional_arl(
            z, w, n=nn, smoothing=lam, width=big_l, shift=d, nodes=nodes
        )

    value, change = _average_arl(
        cond, m=mm, n=nn, df=nu, symmetric=d == 0.0, panels=panels, order=order
    )
    known = ewma_conditional_arl(
        0.0, 1.0, n=nn, smoothing=lam, width=big_l, shift=d, nodes=nodes
    )
    ok = _finite_condition(mm, nu, big_l, math.sqrt((2.0 - lam) / lam))
    return EstimatedBaselineArl(
        "ewma", value, known, mm, nn, nu, big_l, lam, d, ok, change, _arl_notes(ok)
    )


@_equation("EQ-MEAS-MSA-026")
def _arl_notes(finite: bool) -> tuple[str, ...]:
    """Return the notes that accompany an estimated-baseline run length.

    Args:
        finite: Whether the tail condition for a finite average holds.

    Returns:
        The notes.

    References:
        [EQ-MEAS-MSA-026]. No mathematical equation is evaluated.

    """
    notes = [
        "independent normal readings; the reference samples are in control; "
        "the average is over the sampling law of the estimated centre and "
        "standard deviation, so it is the mean of the run length of a "
        "randomly estimated chart",
    ]
    if not finite:
        notes.append(
            "the tail condition for a finite average run length fails; the "
            "value depends on the truncation of the integral and is not an "
            "average run length"
        )
    return tuple(notes)
