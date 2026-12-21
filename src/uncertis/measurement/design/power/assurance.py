"""Assurance for posterior-probability, width and decision-loss success criteria.

Assurance is the prior expectation of the probability of success
[REF-OHAGAN-STEVENS-CAMPBELL-2005]. The frequentist rejection of a z test is
one success criterion; this module adds three more for the mean of normal
readings with known standard deviation ``sigma``, where the *design prior*
``theta ~ N(m_d, s_d^2)`` (what the planner believes when sizing the study)
may differ from the *analysis prior* ``theta ~ N(m_a, s_a^2)`` (what the
analysis will use; ``s_a = inf`` is the flat prior):

- the posterior probability ``P(theta > theta_0 | data)`` exceeds ``gamma``
  [EQ-MEAS-PLAN-018];
- the width of the equal-tailed credible interval, or of the confidence
  interval for an unknown variance, is below ``w`` [EQ-MEAS-PLAN-019];
- the posterior expected loss of the Bayes action of a two-action linear
  loss is below a threshold [EQ-MEAS-PLAN-020].

Under the design prior the posterior mean is normal, so the first and the
third criterion reduce to normal probabilities; each is also available by
simulation with a Monte Carlo standard error, as an independent check. A
sample-size search returns the smallest ``n`` reaching a target assurance
and reports whether the assurance curve was monotone [EQ-MEAS-PLAN-021].
Nothing here claims that Bayesian assurance equals power.

References:
    [REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.stats.distributions._special import regularized_gamma_p
from uncertis.stats.inference import student_t_quantile

__all__ = [
    "AssuranceSampleSize",
    "CriterionMonteCarlo",
    "NormalMeanPriors",
    "assurance_sample_size",
    "decision_loss_assurance",
    "decision_loss_sample_size",
    "monte_carlo_decision_loss_assurance",
    "monte_carlo_posterior_probability_assurance",
    "monte_carlo_unknown_variance_width_assurance",
    "posterior_probability_assurance",
    "posterior_probability_sample_size",
    "unknown_variance_width_assurance",
    "unknown_variance_width_sample_size",
    "width_assurance",
    "width_sample_size",
]

_NORMAL = NormalDist()
_MAX_REPLICATIONS = 2_000_000
_MAX_SCAN = 1_000_000
_LOSS_RANGE = 30.0


@_equation("EQ-MEAS-PLAN-018")
def _positive(value: object, name: str) -> float:
    """Return ``value`` as a positive finite float.

    Args:
        value: Candidate.
        name: Name used in the error message.

    Returns:
        The value.

    Raises:
        ValueError: If it is not a positive finite number.

    References:
        [EQ-MEAS-PLAN-018]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-PLAN-018")
def _open_level(value: float, name: str) -> float:
    """Return a level strictly inside ``(0, 1)``.

    Args:
        value: Candidate level.
        name: Argument name for the error message.

    Returns:
        The level.

    Raises:
        ValueError: If it is not strictly between zero and one.

    References:
        [EQ-MEAS-PLAN-018]. No mathematical equation is evaluated.

    """
    p = require_probability(value, name=name)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return p


@dataclass(frozen=True)
class NormalMeanPriors:
    """Design prior, analysis prior and reading spread for a normal mean.

    Args:
        design_mean: Mean ``m_d`` of the design prior of the effect.
        design_sd: Standard deviation ``s_d >= 0`` of the design prior.
        sigma: Known standard deviation of one reading, positive.
        analysis_mean: Mean ``m_a`` of the analysis prior (ignored when the
            analysis prior is flat).
        analysis_sd: Standard deviation ``s_a > 0`` of the analysis prior;
            ``math.inf`` is the flat prior, whose posterior is the
            likelihood.

    Raises:
        ValueError: If a parameter is outside its domain.

    References:
        [EQ-MEAS-PLAN-018], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """

    design_mean: float
    design_sd: float
    sigma: float
    analysis_mean: float = 0.0
    analysis_sd: float = math.inf

    @_equation("EQ-MEAS-PLAN-018")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is outside its domain.

        References:
            [EQ-MEAS-PLAN-018]. No mathematical equation is evaluated.

        """
        require_finite_real(self.design_mean, name="design_mean")
        if require_finite_real(self.design_sd, name="design_sd") < 0.0:
            raise ValueError("design_sd must be non-negative")
        _positive(self.sigma, "sigma")
        require_finite_real(self.analysis_mean, name="analysis_mean")
        sd = self.analysis_sd
        if isinstance(sd, bool) or not isinstance(sd, int | float):
            raise ValueError("analysis_sd must be a number")
        if math.isnan(sd) or sd <= 0.0:
            raise ValueError("analysis_sd must be positive (or infinite)")

    @_equation("EQ-MEAS-PLAN-018")
    def posterior_sd(self, n: int) -> float:
        """Return the posterior standard deviation after ``n`` readings.

        Args:
            n: Number of readings, at least one.

        Returns:
            ``(1 / s_a^2 + n / sigma^2)^(-1/2)``, which does not depend on
            the data.

        References:
            [EQ-MEAS-PLAN-018].

        """
        return 1.0 / math.sqrt(self._precision(_count(n, "n", 1)))

    @_equation("EQ-MEAS-PLAN-018")
    def _precision(self, n: int) -> float:
        """Return the posterior precision after ``n`` readings.

        Args:
            n: Number of readings.

        Returns:
            ``1 / s_a^2 + n / sigma^2`` (``1 / s_a^2 = 0`` for a flat prior).

        References:
            [EQ-MEAS-PLAN-018].

        """
        prior = 0.0 if math.isinf(self.analysis_sd) else 1.0 / self.analysis_sd**2
        return prior + n / self.sigma**2

    @_equation("EQ-MEAS-PLAN-018")
    @_scientific_method(
        "uncertis.normal_mean_priors.posterior_mean_law",
        operation="stats.posterior.posterior_mean_distribution",
    )
    def posterior_mean_law(self, n: int) -> tuple[float, float]:
        """Return mean and variance of the posterior mean under the design prior.

        The posterior mean is ``(m_a / s_a^2 + n xbar / sigma^2) / p`` with
        ``p`` the posterior precision, and ``xbar ~ N(m_d, s_d^2 + sigma^2 /
        n)`` under the design prior.

        Args:
            n: Number of readings, at least one.

        Returns:
            ``(M, V)`` with ``M = (m_a / s_a^2 + n m_d / sigma^2) / p`` and
            ``V = (n / sigma^2)^2 (s_d^2 + sigma^2 / n) / p^2``.

        References:
            [EQ-MEAS-PLAN-018].

        """
        count = _count(n, "n", 1)
        p = self._precision(count)
        flat = math.isinf(self.analysis_sd)
        prior_term = 0.0 if flat else self.analysis_mean / self.analysis_sd**2
        mean = (prior_term + count * self.design_mean / self.sigma**2) / p
        data_weight = count / self.sigma**2 / p
        variance = data_weight**2 * (self.design_sd**2 + self.sigma**2 / count)
        return mean, variance

    @_equation("EQ-MEAS-PLAN-018")
    def posterior_mean(self, n: int, xbar: float) -> float:
        """Return the posterior mean for a sample mean ``xbar``.

        Args:
            n: Number of readings.
            xbar: Observed sample mean.

        Returns:
            ``(m_a / s_a^2 + n xbar / sigma^2) / p``.

        References:
            [EQ-MEAS-PLAN-018].

        """
        p = self._precision(n)
        flat = math.isinf(self.analysis_sd)
        prior_term = 0.0 if flat else self.analysis_mean / self.analysis_sd**2
        return (prior_term + n * xbar / self.sigma**2) / p


# ------------------------------------------------ posterior probability


@_equation("EQ-MEAS-PLAN-018")
@_source("REF-OHAGAN-STEVENS-CAMPBELL-2005", where=None, relation="background")
@_scientific_method(
    "uncertis.posterior_probability_assurance",
    operation="measurement.design.assurance_probability",
)
def posterior_probability_assurance(
    priors: NormalMeanPriors,
    n: int,
    *,
    null_value: float = 0.0,
    gamma: float = 0.975,
) -> float:
    """Return the assurance of ``P(theta > theta_0 | data) > gamma``.

    The posterior probability is ``Phi((mu_n - theta_0) / tau)`` with
    ``tau`` the posterior sd, so success means ``mu_n > theta_0 + z_gamma
    tau``. Under the design prior ``mu_n ~ N(M, V)`` [EQ-MEAS-PLAN-018].

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Number of readings, at least one.
        null_value: Threshold ``theta_0``.
        gamma: Posterior-probability level strictly inside ``(0, 1)``.

    Returns:
        ``Phi((M - theta_0 - z_gamma tau) / sqrt(V))``. With a flat
        analysis prior this is :func:`uncertis.measurement.design.normal_assurance` for
        the shifted design mean and level ``1 - gamma``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-018], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """
    theta0 = require_finite_real(null_value, name="null_value")
    g = _open_level(gamma, "gamma")
    mean, variance = priors.posterior_mean_law(n)
    cut = theta0 + _NORMAL.inv_cdf(g) * priors.posterior_sd(n)
    return _NORMAL.cdf((mean - cut) / math.sqrt(variance))


# ------------------------------------------------------------------ width


@_equation("EQ-MEAS-PLAN-019")
@_scientific_method(
    "uncertis.width_assurance", operation="measurement.design.width_criterion_assurance"
)
def width_assurance(
    priors: NormalMeanPriors, n: int, max_width: float, *, alpha: float = 0.05
) -> float:
    """Return the assurance of an equal-tailed interval narrower than ``w``.

    With known ``sigma`` the posterior sd does not depend on the data, so
    the width ``2 z_(1-alpha/2) tau`` is deterministic and the assurance is
    zero or one [EQ-MEAS-PLAN-019]. A flat analysis prior gives the
    confidence interval ``2 z_(1-alpha/2) sigma / sqrt(n)``.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Number of readings, at least one.
        max_width: Required width ``w > 0``.
        alpha: One minus the interval level, strictly inside ``(0, 1)``.

    Returns:
        1.0 if the width is below ``w``, else 0.0.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-019].

    """
    w = _positive(max_width, "max_width")
    level = _open_level(alpha, "alpha")
    width = 2.0 * _NORMAL.inv_cdf(1.0 - level / 2.0) * priors.posterior_sd(n)
    return 1.0 if width < w else 0.0


@_equation("EQ-MEAS-PLAN-019")
@_scientific_method(
    "uncertis.unknown_variance_width_assurance",
    operation="measurement.design.width_criterion_assurance",
)
def unknown_variance_width_assurance(
    sigma: float, n: int, max_width: float, *, alpha: float = 0.05
) -> float:
    """Return ``P(t interval narrower than w)`` for an unknown variance.

    The interval ``xbar +- t_(1-alpha/2, n-1) S / sqrt(n)`` is narrower than
    ``w`` exactly when ``S^2 < (w sqrt(n) / (2 t))^2``, and
    ``(n - 1) S^2 / sigma^2`` has the chi-square law with ``n - 1`` degrees
    of freedom, evaluated at the planning value ``sigma`` [EQ-MEAS-PLAN-019].

    Args:
        sigma: Planning value of the standard deviation of one reading.
        n: Number of readings, at least two.
        max_width: Required width ``w > 0``.
        alpha: One minus the interval level, strictly inside ``(0, 1)``.

    Returns:
        ``P_chi2(n - 1)((n - 1) w^2 n / (4 t^2 sigma^2))``, the regularized
        lower incomplete gamma function at ``(n - 1) / 2`` and half the
        argument.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-019].

    """
    s = _positive(sigma, "sigma")
    count = _count(n, "n", 2)
    w = _positive(max_width, "max_width")
    level = _open_level(alpha, "alpha")
    df = count - 1
    t = student_t_quantile(1.0 - level / 2.0, df)
    chi2 = df * (w * math.sqrt(count) / (2.0 * t * s)) ** 2
    return regularized_gamma_p(df / 2.0, chi2 / 2.0)


# ---------------------------------------------------------- decision loss


@_equation("EQ-MEAS-PLAN-020")
def _loss_g(d: float) -> float:
    """Return ``d Phi(d) + phi(d)``, the standard normal first-order loss.

    Args:
        d: Standardized distance.

    Returns:
        ``E max(Z + d, 0)`` for a standard normal ``Z``; below ``d = -10``
        an asymptotic series with relative error under 1e-9 replaces the
        cancelling direct form, whose normal cdf comes from ``erfc`` because
        the library ``cdf`` loses relative accuracy in the left tail.

    References:
        [EQ-MEAS-PLAN-020].

    """
    if d > -10.0:
        return d * 0.5 * math.erfc(-d / math.sqrt(2.0)) + _NORMAL.pdf(d)
    # Far left tail: the direct form cancels, so use the asymptotic series
    # phi(x) (1/x^2 - 3/x^4 + 15/x^6 - ...) with x = -d.
    x2 = d * d
    term = 1.0 / x2
    total = term
    for k in range(1, 12):
        term *= -(2 * k + 1) / x2
        total += term
    return _NORMAL.pdf(d) * total


@_equation("EQ-MEAS-PLAN-020")
def _loss_balance(u: float, cost_false_go: float, cost_false_stop: float) -> float:
    """Return the difference of the two actions' standardized losses.

    Args:
        u: Standardized posterior mean ``(mu - theta_0) / tau``.
        cost_false_go: Loss rate of acting while ``theta < theta_0``.
        cost_false_stop: Loss rate of stopping while ``theta > theta_0``.

    Returns:
        ``c_stop g(u) - c_go g(-u)``, increasing in ``u``.

    References:
        [EQ-MEAS-PLAN-020].

    """
    return cost_false_stop * _loss_g(u) - cost_false_go * _loss_g(-u)


@_equation("EQ-MEAS-PLAN-020")
def _bisect(f: Callable[[float], float], lo: float, hi: float) -> float:
    """Return the root of an increasing function on ``[lo, hi]``.

    Args:
        f: Increasing function with ``f(lo) <= 0 <= f(hi)``.
        lo: Lower end of the bracket.
        hi: Upper end of the bracket.

    Returns:
        The root to machine resolution (100 halvings).

    References:
        [EQ-MEAS-PLAN-020]. Bisection; no mathematical equation is evaluated.

    """
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-PLAN-020")
def _check_loss(
    cost_false_go: float, cost_false_stop: float, max_loss: float
) -> tuple[float, float, float]:
    """Validate the loss parameters.

    Args:
        cost_false_go: Loss rate of acting while ``theta < theta_0``.
        cost_false_stop: Loss rate of stopping while ``theta > theta_0``.
        max_loss: Loss threshold.

    Returns:
        The three validated positive values.

    Raises:
        ValueError: If one is not positive and finite.

    References:
        [EQ-MEAS-PLAN-020]. No mathematical equation is evaluated.

    """
    return (
        _positive(cost_false_go, "cost_false_go"),
        _positive(cost_false_stop, "cost_false_stop"),
        _positive(max_loss, "max_loss"),
    )


@_equation("EQ-MEAS-PLAN-020")
def _bayes_loss(
    mu: float, tau: float, theta0: float, c_go: float, c_stop: float
) -> float:
    """Return the posterior expected loss of the Bayes action.

    Acting loses ``c_go (theta_0 - theta)^+``, stopping loses
    ``c_stop (theta - theta_0)^+``; the posterior is ``N(mu, tau^2)``.

    Args:
        mu: Posterior mean.
        tau: Posterior standard deviation.
        theta0: Threshold of the loss.
        c_go: Loss rate of acting while ``theta < theta_0``.
        c_stop: Loss rate of stopping while ``theta > theta_0``.

    Returns:
        ``tau min(c_go g((theta_0 - mu) / tau), c_stop g((mu - theta_0) /
        tau))``.

    References:
        [EQ-MEAS-PLAN-020].

    """
    d = (mu - theta0) / tau
    return tau * min(c_go * _loss_g(-d), c_stop * _loss_g(d))


@_equation("EQ-MEAS-PLAN-020")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.decision_loss_assurance",
    operation="measurement.design.assurance_probability",
)
def decision_loss_assurance(
    priors: NormalMeanPriors,
    n: int,
    *,
    max_loss: float,
    cost_false_go: float = 1.0,
    cost_false_stop: float = 1.0,
    null_value: float = 0.0,
) -> float:
    """Return the assurance of a small expected loss of the Bayes action.

    After the data the analyst takes the action (act or stop) with the
    smaller posterior expected loss; success is that this smallest loss is
    below ``max_loss``. The loss is increasing then decreasing in the
    posterior mean, so success is ``mu_n < a`` or ``mu_n > b`` with ``a`` and
    ``b`` found by bisection, and the assurance is ``Phi((a - M) / sqrt V) +
    1 - Phi((b - M) / sqrt V)`` [EQ-MEAS-PLAN-020]. Roots are searched within
    thirty posterior sds of ``theta_0``; a loss target below the loss there
    (about 1e-200 of the scale) is treated as unreachable on that side.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Number of readings, at least one.
        max_loss: Loss threshold, positive.
        cost_false_go: Loss rate ``c_go`` of acting while ``theta < theta_0``.
        cost_false_stop: Loss rate ``c_stop`` of stopping while
            ``theta > theta_0``.
        null_value: Threshold ``theta_0``.

    Returns:
        The probability under the design prior that the posterior expected
        loss of the Bayes action is below ``max_loss``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-020], [REF-RAIFFA-SCHLAIFER-1961].

    """
    c_go, c_stop, limit = _check_loss(cost_false_go, cost_false_stop, max_loss)
    theta0 = require_finite_real(null_value, name="null_value")
    mean, variance = priors.posterior_mean_law(n)
    tau = priors.posterior_sd(n)
    sd = math.sqrt(variance)
    u_star = _bisect(
        lambda u: _loss_balance(u, c_go, c_stop), -2.0 * _LOSS_RANGE, 2.0 * _LOSS_RANGE
    )
    if limit >= tau * c_stop * _loss_g(u_star):
        return 1.0
    prob = 0.0
    low_target = limit / (c_stop * tau)
    if _loss_g(-_LOSS_RANGE) < low_target:
        a = theta0 + tau * _bisect(
            lambda v: _loss_g(v) - low_target, -_LOSS_RANGE, u_star
        )
        prob += _NORMAL.cdf((a - mean) / sd)
    high_target = limit / (c_go * tau)
    if _loss_g(-_LOSS_RANGE) < high_target:
        b = theta0 + tau * _bisect(
            lambda v: high_target - _loss_g(-v), u_star, _LOSS_RANGE
        )
        prob += _NORMAL.cdf((mean - b) / sd)
    return prob


# ------------------------------------------------------- Monte Carlo checks


@dataclass(frozen=True)
class CriterionMonteCarlo:
    """Monte Carlo assurance of a success criterion.

    Args:
        assurance: Fraction of simulated studies that succeed.
        mcse: Binomial standard error ``sqrt(p (1 - p) / replications)``.
        replications: Number of simulated studies.
        seed: Seed of the generator.
        n: Readings per study.
        criterion: Name of the success criterion.

    References:
        [EQ-MEAS-PLAN-018], [EQ-MEAS-PLAN-019], [EQ-MEAS-PLAN-020].

    """

    assurance: float
    mcse: float
    replications: int
    seed: int
    n: int
    criterion: str


@_equation("EQ-MEAS-PLAN-018")
def _simulate(
    priors: NormalMeanPriors,
    n: int,
    success: Callable[[float], bool],
    replications: int,
    seed: int,
    criterion: str,
) -> CriterionMonteCarlo:
    """Simulate studies: draw the effect, then the sample mean, then test.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Readings per study.
        success: Decision on the posterior mean of one study.
        replications: Number of studies.
        seed: Seed of the ``random.Random`` generator.
        criterion: Name stored in the result.

    Returns:
        The fraction of successes and its binomial standard error.

    References:
        [EQ-MEAS-PLAN-018].

    """
    count = _count(n, "n", 1)
    reps = _count(replications, "replications", 2)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must not exceed {_MAX_REPLICATIONS}")
    rng = random.Random(seed)
    se = priors.sigma / math.sqrt(count)
    hits = 0
    for _ in range(reps):
        theta = rng.gauss(priors.design_mean, priors.design_sd)
        xbar = rng.gauss(theta, se)
        if success(priors.posterior_mean(count, xbar)):
            hits += 1
    p = hits / reps
    return CriterionMonteCarlo(
        p, math.sqrt(p * (1.0 - p) / reps), reps, seed, count, criterion
    )


@_equation("EQ-MEAS-PLAN-018")
@_scientific_method(
    "uncertis.monte_carlo_posterior_probability_assurance",
    operation="measurement.design.assurance_probability",
)
def monte_carlo_posterior_probability_assurance(
    priors: NormalMeanPriors,
    n: int,
    *,
    null_value: float = 0.0,
    gamma: float = 0.975,
    replications: int = 20_000,
    seed: int = 0,
) -> CriterionMonteCarlo:
    """Simulate the posterior-probability assurance of EQ-MEAS-PLAN-018.

    Each study draws ``theta`` from the design prior and ``xbar`` from
    ``N(theta, sigma^2 / n)``, forms the posterior ``N(mu, tau^2)`` and
    counts ``Phi((mu - theta_0) / tau) > gamma`` [EQ-MEAS-PLAN-018].

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Readings per study, at least one.
        null_value: Threshold ``theta_0``.
        gamma: Posterior-probability level strictly inside ``(0, 1)``.
        replications: Number of studies, at least 2.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        The success fraction and its binomial standard error.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-018].

    """
    theta0 = require_finite_real(null_value, name="null_value")
    g = _open_level(gamma, "gamma")
    tau = priors.posterior_sd(n)

    def success(mu: float) -> bool:
        """Return whether the posterior probability exceeds ``gamma``.

        Args:
            mu: Posterior mean of one study.

        Returns:
            ``Phi((mu - theta_0) / tau) > gamma``.

        References:
            [EQ-MEAS-PLAN-018].

        """
        return bool(_NORMAL.cdf((mu - theta0) / tau) > g)

    return _simulate(priors, n, success, replications, seed, "posterior-probability")


@_equation("EQ-MEAS-PLAN-020")
@_scientific_method(
    "uncertis.monte_carlo_decision_loss_assurance",
    operation="measurement.design.assurance_probability",
)
def monte_carlo_decision_loss_assurance(
    priors: NormalMeanPriors,
    n: int,
    *,
    max_loss: float,
    cost_false_go: float = 1.0,
    cost_false_stop: float = 1.0,
    null_value: float = 0.0,
    replications: int = 20_000,
    seed: int = 0,
) -> CriterionMonteCarlo:
    """Simulate the decision-loss assurance of EQ-MEAS-PLAN-020.

    Each study evaluates the posterior expected loss of the Bayes action
    directly, without the root search of the closed form [EQ-MEAS-PLAN-020].

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        n: Readings per study, at least one.
        max_loss: Loss threshold, positive.
        cost_false_go: Loss rate of acting while ``theta < theta_0``.
        cost_false_stop: Loss rate of stopping while ``theta > theta_0``.
        null_value: Threshold ``theta_0``.
        replications: Number of studies, at least 2.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        The success fraction and its binomial standard error.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-020].

    """
    c_go, c_stop, limit = _check_loss(cost_false_go, cost_false_stop, max_loss)
    theta0 = require_finite_real(null_value, name="null_value")
    tau = priors.posterior_sd(n)

    def success(mu: float) -> bool:
        """Return whether the Bayes-action loss is below the threshold.

        Args:
            mu: Posterior mean of one study.

        Returns:
            ``_bayes_loss(mu, tau, theta_0, c_go, c_stop) < max_loss``.

        References:
            [EQ-MEAS-PLAN-020].

        """
        return _bayes_loss(mu, tau, theta0, c_go, c_stop) < limit

    return _simulate(priors, n, success, replications, seed, "decision-loss")


@_equation("EQ-MEAS-PLAN-019")
@_scientific_method(
    "uncertis.monte_carlo_unknown_variance_width_assurance",
    operation="measurement.design.width_criterion_assurance",
)
def monte_carlo_unknown_variance_width_assurance(
    sigma: float,
    n: int,
    max_width: float,
    *,
    alpha: float = 0.05,
    replications: int = 20_000,
    seed: int = 0,
) -> CriterionMonteCarlo:
    """Simulate the unknown-variance width assurance of EQ-MEAS-PLAN-019.

    The sample variance is drawn as ``sigma^2 chi2_(n-1) / (n - 1)`` from
    its gamma representation and the width of the t interval is compared
    with ``w`` [EQ-MEAS-PLAN-019].

    Args:
        sigma: Planning value of the reading standard deviation.
        n: Readings per study, at least two.
        max_width: Required width, positive.
        alpha: One minus the interval level.
        replications: Number of studies, at least 2.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        The success fraction and its binomial standard error.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-019].

    """
    s = _positive(sigma, "sigma")
    count = _count(n, "n", 2)
    w = _positive(max_width, "max_width")
    level = _open_level(alpha, "alpha")
    reps = _count(replications, "replications", 2)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must not exceed {_MAX_REPLICATIONS}")
    df = count - 1
    t = student_t_quantile(1.0 - level / 2.0, df)
    rng = random.Random(seed)
    hits = 0
    for _ in range(reps):
        var = s**2 * rng.gammavariate(df / 2.0, 2.0) / df
        if 2.0 * t * math.sqrt(var / count) < w:
            hits += 1
    p = hits / reps
    return CriterionMonteCarlo(
        p, math.sqrt(p * (1.0 - p) / reps), reps, seed, count, "width"
    )


# ------------------------------------------------------------ sample size


@dataclass(frozen=True)
class AssuranceSampleSize:
    """Smallest sample size reaching a target assurance.

    Args:
        n: Smallest scanned ``n`` with assurance at least ``target``, or
            ``None`` when none of the scanned sizes reaches it.
        assurance: Assurance at ``n`` (at ``n_max`` when ``n`` is ``None``).
        target: Target assurance.
        criterion: Name of the success criterion.
        n_min: First scanned size.
        n_max: Last scanned size.
        monotone: Whether the scanned assurance curve is non-decreasing in
            ``n`` (to within 1e-12).
        stays_above: Whether the assurance is at least ``target`` at every
            scanned size from ``n`` on; ``False`` when ``n`` is ``None``.

    References:
        [EQ-MEAS-PLAN-021].

    """

    n: int | None
    assurance: float
    target: float
    criterion: str
    n_min: int
    n_max: int
    monotone: bool
    stays_above: bool


@_equation("EQ-MEAS-PLAN-021")
@_scientific_method(
    "uncertis.assurance_sample_size", operation="measurement.design.minimum_sample_size"
)
def assurance_sample_size(
    assurance_at: Callable[[int], float],
    target: float,
    *,
    criterion: str = "custom",
    n_min: int = 1,
    n_max: int = 2000,
) -> AssuranceSampleSize:
    """Return the smallest ``n`` whose assurance reaches ``target``.

    Every size from ``n_min`` to ``n_max`` is evaluated, because assurance
    under a posterior-probability or loss criterion need not be monotone in
    ``n`` (an informative analysis prior far from the design prior can make
    it fall). The result states whether the scanned curve was monotone and
    whether the assurance stays at or above the target from the chosen size
    on [EQ-MEAS-PLAN-021].

    Args:
        assurance_at: Function returning the assurance for a size.
        target: Target assurance strictly inside ``(0, 1]``.
        criterion: Name stored in the result.
        n_min: First size to scan, at least one.
        n_max: Last size to scan, at least ``n_min``.

    Returns:
        The smallest reaching size (``None`` if none) with the monotonicity
        flags.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-021].

    """
    goal = require_finite_real(target, name="target")
    if not 0.0 < goal <= 1.0:
        raise ValueError("target must lie in (0, 1]")
    low = _count(n_min, "n_min", 1)
    high = _count(n_max, "n_max", low)
    if high - low + 1 > _MAX_SCAN:
        raise ValueError(f"at most {_MAX_SCAN} sizes can be scanned")
    curve = [assurance_at(k) for k in range(low, high + 1)]
    monotone = all(curve[i + 1] >= curve[i] - 1e-12 for i in range(len(curve) - 1))
    found = next((i for i, v in enumerate(curve) if v >= goal), None)
    if found is None:
        return AssuranceSampleSize(
            None, curve[-1], goal, criterion, low, high, monotone, False
        )
    stays = all(v >= goal for v in curve[found:])
    return AssuranceSampleSize(
        low + found, curve[found], goal, criterion, low, high, monotone, stays
    )


@_equation("EQ-MEAS-PLAN-018")
@_equation("EQ-MEAS-PLAN-021")
@_scientific_method(
    "uncertis.posterior_probability_sample_size",
    operation="measurement.design.assurance_sample_size",
)
def posterior_probability_sample_size(
    priors: NormalMeanPriors,
    target: float,
    *,
    null_value: float = 0.0,
    gamma: float = 0.975,
    n_min: int = 1,
    n_max: int = 2000,
) -> AssuranceSampleSize:
    """Return the smallest ``n`` for a posterior-probability assurance target.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        target: Target assurance in ``(0, 1]``.
        null_value: Threshold ``theta_0``.
        gamma: Posterior-probability level.
        n_min: First size to scan.
        n_max: Last size to scan.

    Returns:
        The search result of :func:`assurance_sample_size`.

    References:
        [EQ-MEAS-PLAN-018], [EQ-MEAS-PLAN-021].

    """
    return assurance_sample_size(
        lambda k: posterior_probability_assurance(
            priors, k, null_value=null_value, gamma=gamma
        ),
        target,
        criterion="posterior-probability",
        n_min=n_min,
        n_max=n_max,
    )


@_equation("EQ-MEAS-PLAN-019")
@_equation("EQ-MEAS-PLAN-021")
@_scientific_method(
    "uncertis.width_sample_size", operation="measurement.design.assurance_sample_size"
)
def width_sample_size(
    priors: NormalMeanPriors,
    max_width: float,
    target: float = 0.5,
    *,
    alpha: float = 0.05,
    n_min: int = 1,
    n_max: int = 2000,
) -> AssuranceSampleSize:
    """Return the smallest ``n`` whose credible interval is narrower than ``w``.

    The known-variance assurance is zero or one, so any ``target`` in
    ``(0, 1]`` returns the first size with the width below ``w``.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        max_width: Required width, positive.
        target: Target assurance in ``(0, 1]``.
        alpha: One minus the interval level.
        n_min: First size to scan.
        n_max: Last size to scan.

    Returns:
        The search result of :func:`assurance_sample_size`.

    References:
        [EQ-MEAS-PLAN-019], [EQ-MEAS-PLAN-021].

    """
    return assurance_sample_size(
        lambda k: width_assurance(priors, k, max_width, alpha=alpha),
        target,
        criterion="width",
        n_min=n_min,
        n_max=n_max,
    )


@_equation("EQ-MEAS-PLAN-019")
@_equation("EQ-MEAS-PLAN-021")
@_scientific_method(
    "uncertis.unknown_variance_width_sample_size",
    operation="measurement.design.assurance_sample_size",
)
def unknown_variance_width_sample_size(
    sigma: float,
    max_width: float,
    target: float,
    *,
    alpha: float = 0.05,
    n_min: int = 2,
    n_max: int = 2000,
) -> AssuranceSampleSize:
    """Return the smallest ``n`` for the unknown-variance width assurance.

    Args:
        sigma: Planning value of the reading standard deviation.
        max_width: Required width, positive.
        target: Target probability in ``(0, 1]``.
        alpha: One minus the interval level.
        n_min: First size to scan, at least two.
        n_max: Last size to scan.

    Returns:
        The search result of :func:`assurance_sample_size`.

    References:
        [EQ-MEAS-PLAN-019], [EQ-MEAS-PLAN-021].

    """
    return assurance_sample_size(
        lambda k: unknown_variance_width_assurance(sigma, k, max_width, alpha=alpha),
        target,
        criterion="width-unknown-variance",
        n_min=n_min,
        n_max=n_max,
    )


@_equation("EQ-MEAS-PLAN-020")
@_equation("EQ-MEAS-PLAN-021")
@_scientific_method(
    "uncertis.decision_loss_sample_size",
    operation="measurement.design.assurance_sample_size",
)
def decision_loss_sample_size(
    priors: NormalMeanPriors,
    target: float,
    *,
    max_loss: float,
    cost_false_go: float = 1.0,
    cost_false_stop: float = 1.0,
    null_value: float = 0.0,
    n_min: int = 1,
    n_max: int = 2000,
) -> AssuranceSampleSize:
    """Return the smallest ``n`` for a decision-loss assurance target.

    Args:
        priors: Design prior, analysis prior and ``sigma``.
        target: Target assurance in ``(0, 1]``.
        max_loss: Loss threshold, positive.
        cost_false_go: Loss rate of acting while ``theta < theta_0``.
        cost_false_stop: Loss rate of stopping while ``theta > theta_0``.
        null_value: Threshold ``theta_0``.
        n_min: First size to scan.
        n_max: Last size to scan.

    Returns:
        The search result of :func:`assurance_sample_size`.

    References:
        [EQ-MEAS-PLAN-020], [EQ-MEAS-PLAN-021].

    """
    return assurance_sample_size(
        lambda k: decision_loss_assurance(
            priors,
            k,
            max_loss=max_loss,
            cost_false_go=cost_false_go,
            cost_false_stop=cost_false_stop,
            null_value=null_value,
        ),
        target,
        criterion="decision-loss",
        n_min=n_min,
        n_max=n_max,
    )
