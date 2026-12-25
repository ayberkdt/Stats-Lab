"""Simulation-based calibration for vector parameters and prior sensitivity.

Two further checks on a Bayesian result (work package 11), both on conjugate
normal models whose exact answers are known:

- simulation-based calibration of a posterior for a vector parameter: the
  rank of each prior-draw component among the posterior draws of that component, and the
  rank of a scalar test quantity (for example the joint log density of parameter and
  data) among the same quantity evaluated at the posterior draws; every rank sequence
  gets the chi-square uniformity test of
  :func:`uncertis.measurement.inference.profile_likelihood_sbc.sbc_from_ranks`, and the
  family of tests is corrected by Bonferroni with the family size stated in the result.
  Per-component ranks see only the marginals; a posterior with the correct marginals and
  the wrong correlation is caught by the joint log density [EQ-MEAS-FUS-018];
- prior sensitivity by power scaling of the prior: the posterior of
  ``p(theta)^a p(y | theta)`` for a normal prior and normal data is normal in
  closed form, so the posterior mean and standard deviation and their
  derivatives with respect to the power ``a`` are exact; the same quantities
  are estimated from draws of the ``a = 1`` posterior by importance weights
  ``p(theta)^(a - 1)`` and by the covariance identity
  ``d E_a[f] / d a = Cov_a(f, log p(theta))`` with Monte Carlo standard
  errors [EQ-MEAS-FUS-019].

Not provided: SBC for non-conjugate samplers with autocorrelated draws
(thinning rules are in :mod:`uncertis.measurement.inference.sbc_thinning`); a
power-scaling diagnostic for the likelihood or for a vector parameter is in
:mod:`uncertis.measurement.inference.posterior_sensitivity`.

References:
    [EQ-MEAS-FUS-017], [EQ-MEAS-FUS-018], [EQ-MEAS-FUS-019],
    [REF-TALTS-ETAL-2018], [REF-GELMAN-ETAL-2013].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.core._checks import known_number
from uncertis.measurement.inference.profile_likelihood_sbc import (
    SbcResult,
    sbc_from_ranks,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    matvec,
)

__all__ = [
    "PowerScaledNormal",
    "PowerScalingEstimate",
    "VectorSbcResult",
    "conjugate_mvn_sbc",
    "power_scaled_normal_posterior",
    "power_scaling_importance",
    "vector_sbc",
]


# ------------------------------------------------------------- vector SBC


@dataclass(frozen=True)
class VectorSbcResult:
    """Rank tests of a vector-parameter simulation-based calibration run.

    Args:
        components: One :class:`SbcResult` per parameter component, each
            flagged at the Bonferroni level ``alpha / family_size``.
        quantity: The result for the scalar test quantity, or ``None``.
        family_size: Number of tests ``m`` in the family (components plus
            the quantity when present).
        alpha: Family-wise significance level.
        p_values: Unadjusted chi-square p-values, components first, then the
            quantity.
        adjusted_p_values: ``min(1, m p)`` (Bonferroni).
        flagged: Whether any adjusted p-value is below ``alpha``.
        flagged_tests: Indices into ``p_values`` of the flagged tests.

    References:
        [EQ-MEAS-FUS-018], [REF-TALTS-ETAL-2018].

    """

    components: tuple[SbcResult, ...]
    quantity: SbcResult | None
    family_size: int
    alpha: float
    p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    flagged: bool
    flagged_tests: tuple[int, ...]


@_equation("EQ-MEAS-FUS-017")
def _rank(
    reference: float, sample: Sequence[float], rng: random.Random
) -> tuple[int, bool]:
    """Return ``#{sample < reference}`` with ties placed at random.

    Args:
        reference: The prior-draw value.
        sample: Posterior-draw values.
        rng: Generator for the tie rule.

    Returns:
        The rank and whether a tie occurred.

    Raises:
        ValueError: If a number is missing.

    References:
        [EQ-MEAS-FUS-017]. No mathematical equation is evaluated.

    """
    for value in (reference, *sample):
        known_number(value, "a prior or posterior draw")
    below = sum(1 for v in sample if v < reference)
    equal = sum(1 for v in sample if v == reference)
    if equal:
        return below + rng.randint(0, equal), True
    return below, False


@_equation("EQ-MEAS-FUS-018")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 4.1, Theorem 1; Section 5.1, multiple quantities of interest",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the scalar projection rank null for a vector parameter and "
        "discusses using the largest thinning factor across projections. "
        "Family-wise tests are local."
    ),
)
@_scientific_method(
    "uncertis.vector_sbc", operation="stats.calibration.simulation_based_calibration"
)
def vector_sbc(
    prior_draw: Callable[[random.Random], Sequence[float]],
    simulate: Callable[[Sequence[float], random.Random], Any],
    posterior_draws: Callable[[Any, random.Random, int], Sequence[Sequence[float]]],
    *,
    replications: int,
    draws: int,
    bins: int,
    seed: int | RandomStream,
    test_quantity: Callable[[Sequence[float], Any], float] | None = None,
    alpha: float = 0.01,
) -> VectorSbcResult:
    """Run simulation-based calibration for a vector parameter.

    Each replication draws ``theta`` from the prior, simulates data, and
    draws ``draws`` posterior vectors. The rank of component ``j`` is
    ``#{s : theta_s[j] < theta[j]}``; the rank of the test quantity is
    ``#{s : q(theta_s, y) < q(theta, y)}`` with ``q`` evaluated on the same
    data (a constant that depends on ``y`` only may be dropped from ``q``).
    Every rank sequence is uniform on ``0 .. draws`` if the posterior is
    exact. The ``m = d + 1`` (or ``d``) chi-square tests form one family
    corrected by Bonferroni: a test is flagged when ``m p < alpha``.

    Args:
        prior_draw: ``rng -> theta`` (a sequence of ``d`` floats).
        simulate: ``(theta, rng) -> data``.
        posterior_draws: ``(data, rng, count) -> count`` vectors of length
            ``d``.
        replications: Number of cycles.
        draws: Posterior draws per cycle; ``draws + 1`` must be a multiple
            of ``bins``.
        bins: Number of rank bins, at least 2.
        seed: Root seed or stream.
        test_quantity: Optional ``(theta, data) -> float``, for example the
            joint log density.
        alpha: Family-wise significance level in ``(0, 1)``.

    Returns:
        The per-component results, the quantity result and the corrected
        p-values.

    Raises:
        ValueError: If the sizes are invalid, the dimension changes, or the
            sampler returns the wrong number of draws.

    Equation:
        [EQ-MEAS-FUS-018].

    References:
        [REF-TALTS-ETAL-2018]. A passed family is necessary, not sufficient,
        for a correct posterior; the marginal ranks cannot see a wrong
        correlation, the quantity rank sees it only through that quantity.

    """
    for name, value in (
        ("replications", replications),
        ("draws", draws),
        ("bins", bins),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if bins < 2 or (draws + 1) % bins != 0:
        raise ValueError("bins must be at least 2 and divide draws + 1")
    a = require_probability(alpha, name="alpha")
    rng = resolve_stream(seed).child("sbc-vector").generator()
    comp_ranks: list[list[int]] = []
    quantity_ranks: list[int] = []
    ties = 0
    for _ in range(replications):
        theta = [float(v) for v in prior_draw(rng)]
        d = len(theta)
        if d < 1:
            raise ValueError("the parameter must have at least one component")
        if not comp_ranks:
            comp_ranks = [[] for _ in range(d)]
        elif d != len(comp_ranks):
            raise ValueError("the parameter dimension must not change")
        data = simulate(theta, rng)
        sample = [[float(v) for v in row] for row in posterior_draws(data, rng, draws)]
        if len(sample) != draws or any(len(row) != d for row in sample):
            raise ValueError("the posterior sampler must return `draws` vectors")
        for j in range(d):
            rank, tied = _rank(theta[j], [row[j] for row in sample], rng)
            comp_ranks[j].append(rank)
            ties += tied
        if test_quantity is not None:
            ref = float(test_quantity(theta, data))
            rank, _ = _rank(
                ref, [float(test_quantity(row, data)) for row in sample], rng
            )
            quantity_ranks.append(rank)
    family = len(comp_ranks) + (1 if test_quantity is not None else 0)
    each = a / family
    components = tuple(
        sbc_from_ranks(r, draws=draws, bins=bins, alpha=each, ties=ties)
        for r in comp_ranks
    )
    quantity = (
        sbc_from_ranks(quantity_ranks, draws=draws, bins=bins, alpha=each)
        if test_quantity is not None
        else None
    )
    tests = (*components, *(() if quantity is None else (quantity,)))
    p_values = tuple(t.p_value for t in tests)
    adjusted = tuple(min(1.0, family * p) for p in p_values)
    flagged_tests = tuple(i for i, p in enumerate(adjusted) if p < a)
    return VectorSbcResult(
        components=components,
        quantity=quantity,
        family_size=family,
        alpha=a,
        p_values=p_values,
        adjusted_p_values=adjusted,
        flagged=bool(flagged_tests),
        flagged_tests=flagged_tests,
    )


@_equation("EQ-MEAS-FUS-018")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 3.5, Eq. (3.12)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the multivariate Gaussian posterior with known likelihood "
        "covariance. The calibration harness and family-wise comparison are "
        "local."
    ),
)
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 4.1, Theorem 1 and Algorithm 1",
    review="equation_read",
    relation="background",
    note=(
        "Applies the rank argument to each scalar projection of a joint "
        "posterior. The multivariate normal example and multiple-testing rule "
        "are local."
    ),
)
@_scientific_method(
    "uncertis.conjugate_mvn_sbc",
    operation="stats.inference.simulation_based_calibration",
)
def conjugate_mvn_sbc(
    *,
    prior_mean: Sequence[float],
    prior_cov: Sequence[Sequence[float]],
    noise_cov: Sequence[Sequence[float]],
    observations: int,
    replications: int,
    draws: int,
    bins: int,
    seed: int | RandomStream,
    posterior_scale: float = 1.0,
    posterior_shift: Sequence[float] | None = None,
    posterior_diagonal: bool = False,
    alpha: float = 0.01,
) -> VectorSbcResult:
    """Run vector SBC for the conjugate multivariate normal model.

    ``theta ~ N(m0, T0)`` and ``y_i | theta ~ N(theta, S)`` for
    ``n = observations`` readings, summarized by their mean
    ``ybar | theta ~ N(theta, S / n)``. The exact posterior is ``N(m, V)``
    with ``V = (T0^-1 + n S^-1)^-1`` and
    ``m = V (T0^-1 m0 + n S^-1 ybar)``. The sampler draws from it with the
    covariance factor multiplied by ``posterior_scale`` (standard deviations
    scaled), the mean moved by ``posterior_shift`` posterior standard
    deviations per component, and, if ``posterior_diagonal``, the posterior
    correlations removed (correct marginals, wrong joint law). The test
    quantity is the joint log density of parameter and data,
    ``-(theta - m0)' T0^-1 (theta - m0) / 2 - n (theta - ybar)' S^-1
    (theta - ybar) / 2`` (terms free of ``theta`` dropped).

    Args:
        prior_mean: Prior mean ``m0`` (length ``d``).
        prior_cov: Prior covariance ``T0``, positive definite.
        noise_cov: Reading covariance ``S``, positive definite.
        observations: Readings per replication.
        replications: Number of cycles.
        draws: Posterior draws per cycle.
        bins: Number of rank bins.
        seed: Root seed or stream.
        posterior_scale: Factor on the posterior standard deviations,
            positive; ``1`` is correct.
        posterior_shift: Shift of the posterior mean in posterior standard
            deviations per component; ``None`` is zero.
        posterior_diagonal: Drop the posterior correlations.
        alpha: Family-wise significance level.

    Returns:
        The vector SBC result with the joint log density as the quantity.

    Raises:
        ValueError: If a matrix is not positive definite or conformable, or
            the sizes are invalid.

    Equation:
        [EQ-MEAS-FUS-018].

    References:
        [REF-TALTS-ETAL-2018], [REF-GELMAN-ETAL-2013].

    """
    m0 = as_vector(prior_mean, name="prior_mean")
    d = len(m0)
    t0 = as_matrix(prior_cov, name="prior_cov", square=True)
    s = as_matrix(noise_cov, name="noise_cov", square=True)
    if len(t0) != d or len(s) != d:
        raise ValueError("the matrices must match the length of prior_mean")
    scale = require_finite_real(posterior_scale, name="posterior_scale")
    if scale <= 0.0:
        raise ValueError("posterior_scale must be positive")
    if isinstance(observations, bool) or not isinstance(observations, int):
        raise ValueError("observations must be a positive integer")
    if observations < 1:
        raise ValueError("observations must be a positive integer")
    n = observations
    shift_in = [0.0] * d if posterior_shift is None else list(posterior_shift)
    if len(shift_in) != d:
        raise ValueError("posterior_shift must have one entry per component")
    shift = [require_finite_real(v, name="posterior_shift") for v in shift_in]
    t0_inv = inverse_spd(t0)
    s_inv = inverse_spd(s)
    prec = tuple(
        tuple(t0_inv[i][j] + n * s_inv[i][j] for j in range(d)) for i in range(d)
    )
    cov = inverse_spd(prec)
    post_sd = [math.sqrt(cov[i][i]) for i in range(d)]
    if posterior_diagonal:
        factor: Matrix = tuple(
            tuple(post_sd[i] if i == j else 0.0 for j in range(d)) for i in range(d)
        )
    else:
        factor = cholesky(cov)
    noise_factor = cholesky(tuple(tuple(v / n for v in row) for row in s))
    t0_inv_m0 = matvec(t0_inv, m0)

    prior_factor = cholesky(t0)

    def prior(rng: random.Random) -> Vector:
        """Draw the parameter vector with the cached prior factor.

        References:
            [EQ-MEAS-FUS-018]. No mathematical equation is evaluated.

        """
        return _gauss_vector(m0, prior_factor, rng)

    def simulate(theta: Sequence[float], rng: random.Random) -> Vector:
        """Return the mean of ``n`` readings given ``theta``.

        References:
            [EQ-MEAS-FUS-018]. No mathematical equation is evaluated.

        """
        return _gauss_vector(tuple(theta), noise_factor, rng)

    def posterior(ybar: Vector, rng: random.Random, count: int) -> list[Vector]:
        """Draw from the (possibly distorted) conjugate posterior.

        References:
            [EQ-MEAS-FUS-018]. No mathematical equation is evaluated.

        """
        rhs = tuple(t0_inv_m0[i] + n * v for i, v in enumerate(matvec(s_inv, ybar)))
        centre = tuple(
            c + shift[i] * post_sd[i] for i, c in enumerate(matvec(cov, rhs))
        )
        scaled = tuple(tuple(scale * v for v in row) for row in factor)
        return [_gauss_vector(centre, scaled, rng) for _ in range(count)]

    def log_joint(theta: Sequence[float], ybar: Vector) -> float:
        """Return the joint log density up to a term free of ``theta``.

        References:
            [EQ-MEAS-FUS-018]: ``-(theta - m0)' T0^-1 (theta - m0) / 2 -
            n (theta - ybar)' S^-1 (theta - ybar) / 2``.

        """
        a_vec = [t - m for t, m in zip(theta, m0, strict=True)]
        b_vec = [t - y for t, y in zip(theta, ybar, strict=True)]
        qa = math.fsum(
            u * v for u, v in zip(a_vec, matvec(t0_inv, tuple(a_vec)), strict=True)
        )
        qb = math.fsum(
            u * v for u, v in zip(b_vec, matvec(s_inv, tuple(b_vec)), strict=True)
        )
        return -0.5 * qa - 0.5 * n * qb

    return vector_sbc(
        prior,
        simulate,
        posterior,
        replications=replications,
        draws=draws,
        bins=bins,
        seed=seed,
        test_quantity=log_joint,
        alpha=alpha,
    )


@_equation("EQ-MEAS-FUS-018")
def _gauss_vector(centre: Vector, factor: Matrix, rng: random.Random) -> Vector:
    """Return ``centre + factor z`` with ``z`` standard normal.

    Args:
        centre: Mean vector.
        factor: Matrix ``L`` whose product ``L L'`` is the covariance.
        rng: Random generator.

    Returns:
        One draw.

    References:
        [EQ-MEAS-FUS-018]. No mathematical equation is evaluated.

    """
    z = tuple(rng.gauss(0.0, 1.0) for _ in centre)
    shift = matvec(factor, z)
    return tuple(c + v for c, v in zip(centre, shift, strict=True))


# --------------------------------------------------- power-scaling sensitivity


@dataclass(frozen=True)
class PowerScaledNormal:
    """Closed-form posterior of a power-scaled normal prior.

    Args:
        power: The power ``a`` on the prior.
        mean: Posterior mean at ``a``.
        sd: Posterior standard deviation at ``a``.
        dmean: ``d mean / d a`` at ``a``.
        dsd: ``d sd / d a`` at ``a``.

    References:
        [EQ-MEAS-FUS-019].

    """

    power: float
    mean: float
    sd: float
    dmean: float
    dsd: float


@_equation("EQ-MEAS-FUS-019")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 3.5, Eq. (3.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the base Gaussian precision-weighted update. The library "
        "separately obtains the prior-power variant by rescaling prior "
        "precision."
    ),
)
@_scientific_method(
    "uncertis.power_scaled_normal_posterior",
    operation="stats.sensitivity.power_scaled_posterior",
)
def power_scaled_normal_posterior(
    *,
    prior_mean: float,
    prior_sd: float,
    noise_sd: float,
    observations: int,
    data_mean: float,
    power: float = 1.0,
) -> PowerScaledNormal:
    """Return the posterior of ``p(theta)^a p(y | theta)`` in closed form.

    For ``theta ~ N(m0, t0^2)`` and ``n`` readings of noise ``s`` with mean
    ``ybar``, the power-scaled prior is ``N(m0, t0^2 / a)`` and the
    posterior is normal with precision ``P(a) = a / t0^2 + n / s^2`` and
    mean ``mu(a) = (a m0 / t0^2 + n ybar / s^2) / P(a)``; then
    ``d mu / d a = (m0 - mu) / (t0^2 P)`` and
    ``d sd / d a = -sd^3 / (2 t0^2)``.

    Args:
        prior_mean: Prior mean ``m0``.
        prior_sd: Prior standard deviation ``t0``, positive.
        noise_sd: Reading standard deviation ``s``, positive.
        observations: Number of readings, positive.
        data_mean: Mean of the readings.
        power: The power ``a``, positive.

    Returns:
        The mean, standard deviation and their derivatives at ``a``.

    Raises:
        ValueError: If a scale, the power or the count is not positive.

    Equation:
        [EQ-MEAS-FUS-019].

    References:
        [REF-GELMAN-ETAL-2013]. The power-scaling derivation is derived
        here; no diagnostic source is cited.

    """
    m0 = require_finite_real(prior_mean, name="prior_mean")
    t0 = require_finite_real(prior_sd, name="prior_sd")
    s = require_finite_real(noise_sd, name="noise_sd")
    ybar = require_finite_real(data_mean, name="data_mean")
    a = require_finite_real(power, name="power")
    if not (t0 > 0.0 and s > 0.0 and a > 0.0):
        raise ValueError("scales and the power must be positive")
    if isinstance(observations, bool) or not isinstance(observations, int):
        raise ValueError("observations must be a positive integer")
    if observations < 1:
        raise ValueError("observations must be a positive integer")
    n = observations
    prec = a / (t0 * t0) + n / (s * s)
    mean = (a * m0 / (t0 * t0) + n * ybar / (s * s)) / prec
    sd = math.sqrt(1.0 / prec)
    return PowerScaledNormal(
        power=a,
        mean=mean,
        sd=sd,
        dmean=(m0 - mean) / (t0 * t0 * prec),
        dsd=-(sd**3) / (2.0 * t0 * t0),
    )


@dataclass(frozen=True)
class PowerScalingEstimate:
    """Importance-sampling estimate of the power-scaled posterior moments.

    Args:
        power: Target power ``a``.
        draws: Number of baseline (``a = 1``) posterior draws.
        mean: Importance-sampling mean at ``a``.
        mean_mcse: Monte Carlo standard error of ``mean``.
        sd: Importance-sampling standard deviation at ``a``.
        sd_mcse: Monte Carlo standard error of ``sd``.
        ess: Effective sample size ``1 / sum w^2`` of the weights.
        dmean: Estimated ``d mean / d a`` at ``a = 1``.
        dmean_mcse: Monte Carlo standard error of ``dmean``.
        dsd: Estimated ``d sd / d a`` at ``a = 1``.
        dsd_mcse: Monte Carlo standard error of ``dsd``.

    References:
        [EQ-MEAS-FUS-019].

    """

    power: float
    draws: int
    mean: float
    mean_mcse: float
    sd: float
    sd_mcse: float
    ess: float
    dmean: float
    dmean_mcse: float
    dsd: float
    dsd_mcse: float


@_equation("EQ-MEAS-FUS-019")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 10.4, Importance sampling",
    review="locator_checked",
    relation="background",
    note=(
        "Gives normalized density-ratio weights for changing the target law. "
        "The prior-power ratio and returned sensitivity summaries are local."
    ),
)
@_scientific_method(
    "uncertis.power_scaling_importance",
    operation="stats.inference.power_scaled_moments",
)
def power_scaling_importance(
    draws: Sequence[float],
    log_prior: Callable[[float], float],
    *,
    power: float,
) -> PowerScalingEstimate:
    """Estimate power-scaled posterior moments from baseline posterior draws.

    With independent draws ``theta_s`` of the ``a = 1`` posterior, the
    self-normalized weights ``w_s proportional to p(theta_s)^(a - 1)`` give
    the mean and standard deviation at power ``a`` (delta-method standard
    errors ``sqrt(sum w_s^2 (f_s - est)^2)``). At ``a = 1`` the derivatives
    follow from ``d E_a[f] / d a = Cov(f, log p(theta))``: with
    ``l_s = log p(theta_s)``, ``d mean = mean((theta_s - m)(l_s - lbar))``
    and ``d var = mean((theta_s - m)^2 (l_s - lbar))``, then
    ``d sd = d var / (2 sd)``; the standard errors are the sample standard
    deviations of those per-draw terms over ``sqrt(S)``.

    Args:
        draws: Independent baseline posterior draws, at least 10.
        log_prior: ``theta -> log p(theta)`` up to an additive constant.
        power: Target power ``a``, positive.

    Returns:
        The estimates with their standard errors and the effective sample
        size.

    Raises:
        ValueError: If fewer than 10 draws are given or the power is not
            positive.

    Equation:
        [EQ-MEAS-FUS-019].

    References:
        [REF-GELMAN-ETAL-2013]. Derived here; draws that are autocorrelated
        make the standard errors too small.

    """
    a = require_finite_real(power, name="power")
    if a <= 0.0:
        raise ValueError("power must be positive")
    theta = [float(v) for v in draws]
    count = len(theta)
    if count < 10:
        raise ValueError("at least 10 draws are required")
    logs = [float(log_prior(v)) for v in theta]
    # Importance estimate at the target power.
    top = max((a - 1.0) * v for v in logs)
    raw = [math.exp((a - 1.0) * v - top) for v in logs]
    total = math.fsum(raw)
    w = [v / total for v in raw]
    mean = math.fsum(wi * t for wi, t in zip(w, theta, strict=True))
    var = math.fsum(wi * (t - mean) ** 2 for wi, t in zip(w, theta, strict=True))
    sd = math.sqrt(var)
    mean_se = math.sqrt(
        math.fsum(wi * wi * (t - mean) ** 2 for wi, t in zip(w, theta, strict=True))
    )
    var_se = math.sqrt(
        math.fsum(
            wi * wi * ((t - mean) ** 2 - var) ** 2
            for wi, t in zip(w, theta, strict=True)
        )
    )
    ess = 1.0 / math.fsum(wi * wi for wi in w)
    # Derivatives at a = 1 from the covariance identity.
    m1 = math.fsum(theta) / count
    l1 = math.fsum(logs) / count
    v1 = math.fsum((t - m1) ** 2 for t in theta) / count
    sd1 = math.sqrt(v1)
    b = [(t - m1) * (v - l1) for t, v in zip(theta, logs, strict=True)]
    c = [(t - m1) ** 2 * (v - l1) for t, v in zip(theta, logs, strict=True)]
    dmean = math.fsum(b) / count
    dvar = math.fsum(c) / count
    return PowerScalingEstimate(
        power=a,
        draws=count,
        mean=mean,
        mean_mcse=mean_se,
        sd=sd,
        sd_mcse=var_se / (2.0 * sd),
        ess=ess,
        dmean=dmean,
        dmean_mcse=_sd(b, dmean) / math.sqrt(count),
        dsd=dvar / (2.0 * sd1),
        dsd_mcse=_sd(c, dvar) / (2.0 * sd1 * math.sqrt(count)),
    )


@_equation("EQ-MEAS-FUS-019")
def _sd(values: Sequence[float], centre: float) -> float:
    """Return the sample standard deviation of ``values`` about ``centre``.

    Args:
        values: At least two numbers.
        centre: Their mean.

    Returns:
        ``sqrt(sum (v - centre)^2 / (len - 1))``.

    References:
        [EQ-MEAS-FUS-019]. Sample standard deviation of per-draw terms.

    """
    return math.sqrt(math.fsum((v - centre) ** 2 for v in values) / (len(values) - 1))
