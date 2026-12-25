"""Partial EVPI by regression, nested Monte Carlo EVSI and a retest decision.

This module extends :mod:`uncertis.engineering.risk.decision.value_of_information`:

- :func:`regression_partial_evpi` estimates the partial expected value of
  perfect information for one parameter from a probabilistic sensitivity
  sample by regressing the net benefit of each decision on a polynomial of
  that parameter, with a leave-one-out choice of the degree and a bootstrap
  standard error [EQ-MEAS-VOI-007];
- :func:`nested_monte_carlo_evsi` is the two-level Monte Carlo estimator of
  EVSI, whose maximum over decisions inside the inner loop biases it upward,
  next to a policy-evaluation estimator with an independent inner sample
  that is biased downward. :func:`nested_evsi_expectation` gives the
  expectation of both estimators in closed form for a normal prior and a
  linear accept value, and :func:`nested_evsi_bias_study` compares the
  simulated bias with it as the inner sample grows [EQ-MEAS-VOI-008];
- :func:`three_action_decision` and :func:`three_action_regions` extend the
  accept-or-reject choice with a retest at a stated cost for a normal
  measurement of a quantity against one specification limit, giving the
  expected loss of each action and the regions of the posterior mean in
  which each action is optimal [EQ-MEAS-VOI-009].

A negative estimated EVSI is never clipped silently; the estimators here
report their standard errors so that an apparent negative value can be read
against them.

References:
    [REF-HOWARD-1966], [REF-ADES-LU-CLAXTON-2004],
    [REF-STRONG-OAKLEY-BRENNAN-2014], [REF-RAINFORTH-ETAL-2018],
    [REF-JCGM-106-2012].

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
from uncertis.core import require_finite_real
from uncertis.engineering.risk.decision.value_of_information import (
    _check_cost,
    _integral,
    _phi,
)
from uncertis.numerics.optimize import brent_root

__all__ = [
    "ActionRegion",
    "NestedEvsi",
    "NestedEvsiBiasRow",
    "NestedEvsiExpectation",
    "RegressionEvpi",
    "ThreeActionDecision",
    "ThreeActionRegions",
    "ThreeActionSpec",
    "nested_evsi_bias_study",
    "nested_evsi_expectation",
    "nested_monte_carlo_evsi",
    "regression_partial_evpi",
    "three_action_decision",
    "three_action_regions",
]

_STANDARD = NormalDist()


@_equation("EQ-MEAS-VOI-001")
@_equation("EQ-MEAS-VOI-008")
def _positive_part_mean(mean: float, variance: float) -> float:
    """Return ``E[max(Y, 0)]`` for ``Y ~ N(mean, variance)``.

    Args:
        mean: Mean of ``Y``.
        variance: Non-negative variance of ``Y``.

    Returns:
        ``mean Phi(mean/s) + s phi(mean/s)`` with ``s = sqrt(variance)``,
        or ``max(mean, 0)`` when the variance is zero.

    References:
        [EQ-MEAS-VOI-001], [EQ-MEAS-VOI-008].

    """
    if variance <= 0.0:
        return max(mean, 0.0)
    s = math.sqrt(variance)
    z = mean / s
    return mean * _STANDARD.cdf(z) + s * _phi(z)


@_equation("EQ-MEAS-VOI-007")
def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the sample standard deviation of a sequence.

    Args:
        values: At least two numbers.

    Returns:
        ``(mean, sd)`` with the ``n - 1`` divisor.

    References:
        [EQ-MEAS-VOI-007]. No mathematical equation of the registry beyond
        the sample moments is evaluated.

    """
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))


# --------------------------------------------- regression partial EVPI


@_equation("EQ-MEAS-VOI-007")
@_source("REF-STRONG-OAKLEY-BRENNAN-2014", where=None, relation="background")
def _orthonormal_basis(columns: list[list[float]]) -> list[list[float]]:
    """Return orthonormal columns spanning the leading columns, in order.

    Args:
        columns: Basis columns in order of increasing complexity.

    Returns:
        Orthonormal vectors from Gram-Schmidt with one re-orthogonalization;
        the list stops at the first column that is numerically dependent on
        the earlier ones.

    References:
        [EQ-MEAS-VOI-007], [REF-STRONG-OAKLEY-BRENNAN-2014].

    """
    basis: list[list[float]] = []
    for column in columns:
        v = list(column)
        first = math.sqrt(math.fsum(x * x for x in v))
        for _ in range(2):
            for q in basis:
                dot = math.fsum(a * b for a, b in zip(v, q, strict=True))
                v = [a - dot * b for a, b in zip(v, q, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in v))
        if norm <= 1e-10 * first:
            break
        basis.append([x / norm for x in v])
    return basis


@_equation("EQ-MEAS-VOI-007")
def _power_columns(values: Sequence[float], degree: int) -> list[list[float]]:
    """Return the standardized power columns ``1, z, ..., z^degree``.

    Args:
        values: Parameter sample.
        degree: Highest power.

    Returns:
        The columns of the polynomial design matrix of the standardized
        parameter.

    References:
        [EQ-MEAS-VOI-007].

    """
    mean, sd = _mean_sd(values)
    z = [(v - mean) / sd for v in values]
    columns = [[1.0] * len(z)]
    for _ in range(degree):
        columns.append([a * b for a, b in zip(columns[-1], z, strict=True)])
    return columns


@_equation("EQ-MEAS-VOI-007")
def _partial_evpi(fitted: list[list[float]]) -> tuple[float, list[float]]:
    """Return the partial EVPI of fitted conditional net benefits.

    Args:
        fitted: ``fitted[d][s]``, the regression estimate of
            ``E[NB_d | parameter_s]``.

    Returns:
        ``(evpi, q)`` with ``q_s = max_d fitted[d][s] - fitted[d*][s]`` where
        ``d*`` has the largest mean; the estimate is ``mean(q)``.

    References:
        [EQ-MEAS-VOI-007].

    """
    n = len(fitted[0])
    means = [math.fsum(row) / n for row in fitted]
    best = max(range(len(fitted)), key=lambda d: means[d])
    q = [max(row[s] for row in fitted) - fitted[best][s] for s in range(n)]
    return math.fsum(q) / n, q


@dataclass(frozen=True)
class RegressionEvpi:
    """Regression estimate of a partial EVPI with its error.

    Args:
        evpi: Estimated partial expected value of perfect information.
        standard_error: Bootstrap standard error (resampling the sample
            pairs, refitting the chosen degree); ``nan`` without bootstrap.
        mc_standard_error: ``sd(q) / sqrt(n)`` of the per-point gains; it
            reflects the sampling of the parameter only and ignores the
            regression error, so it is a lower guide.
        degree: Polynomial degree used.
        degree_selected: Whether the degree was chosen by leave-one-out
            cross-validation.
        press_by_degree: ``(degree, PRESS)`` pairs, the leave-one-out sum of
            squared residuals over all decisions.
        r_squared: Coefficient of determination of the fit per decision.
        n_samples: Sample size.
        n_bootstrap: Bootstrap replications.
        prior_value: ``max_d mean(NB_d)``, the value of the best decision now.
        best_decision_now: Index of that decision.
        method: Description for the record.

    References:
        [EQ-MEAS-VOI-007], [REF-STRONG-OAKLEY-BRENNAN-2014].

    """

    evpi: float
    standard_error: float
    mc_standard_error: float
    degree: int
    degree_selected: bool
    press_by_degree: tuple[tuple[int, float], ...]
    r_squared: tuple[float, ...]
    n_samples: int
    n_bootstrap: int
    prior_value: float
    best_decision_now: int
    method: str


@_equation("EQ-MEAS-VOI-007")
@_source("REF-STRONG-OAKLEY-BRENNAN-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.regression_partial_evpi", operation="uq.value_of_information.partial_evpi"
)
def regression_partial_evpi(
    parameter: Sequence[float],
    net_benefit: Sequence[Sequence[float]],
    *,
    degree: int | None = None,
    max_degree: int = 6,
    press_tolerance: float = 1e-3,
    bootstrap: int = 100,
    seed: int = 0,
) -> RegressionEvpi:
    """Estimate a partial EVPI by polynomial regression on one parameter.

    For a sample of the parameter of interest and the net benefit of every
    decision under the same joint draws, ``E[NB_d | parameter]`` is
    estimated by least squares on ``1, z, ..., z^p`` with ``z`` the
    standardized parameter. The partial EVPI is
    ``mean_s max_d g_d(z_s) - max_d mean_s g_d(z_s)``. The degree ``p`` is
    chosen by the leave-one-out residual sum (``e_i / (1 - h_ii)``) when
    not given (the smallest degree within ``press_tolerance`` of the best),
    and the standard error comes from a bootstrap of the sample pairs with
    the chosen degree held fixed [EQ-MEAS-VOI-007]. The
    estimate is not smaller than zero because the basis contains the
    constant; a smoother that does not could return a negative value, which
    would be reported and not clipped.

    Args:
        parameter: The sampled parameter of interest, at least ``degree + 3``
            values with positive spread.
        net_benefit: ``net_benefit[d][s]`` for at least two decisions, each
            row as long as ``parameter``.
        degree: Fixed degree, or ``None`` to select it.
        max_degree: Largest degree considered when selecting.
        press_tolerance: The smallest degree whose leave-one-out residual sum
            is within this relative margin of the smallest is chosen, so a
            higher degree must pay for itself.
        bootstrap: Bootstrap replications; zero skips the standard error.
        seed: Seed of the bootstrap generator.

    Returns:
        The estimate, its standard errors, the degree and fit diagnostics.

    Raises:
        ValueError: If the data are inconsistent or too few.
        ArithmeticError: If the estimate is below ``-1e-10``.

    References:
        [EQ-MEAS-VOI-007], [REF-STRONG-OAKLEY-BRENNAN-2014].

    """
    x = [require_finite_real(v, name="parameter") for v in parameter]
    n = len(x)
    rows = [
        [require_finite_real(v, name="net_benefit") for v in r] for r in net_benefit
    ]
    if len(rows) < 2:
        raise ValueError("at least two decisions are required")
    if any(len(r) != n for r in rows):
        raise ValueError("each decision needs one net benefit per parameter value")
    if (
        isinstance(max_degree, bool)
        or not isinstance(max_degree, int)
        or max_degree < 0
    ):
        raise ValueError("max_degree must be a non-negative integer")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 0:
        raise ValueError("bootstrap must be a non-negative integer")
    tolerance = require_finite_real(press_tolerance, name="press_tolerance")
    if tolerance < 0.0:
        raise ValueError("press_tolerance must be non-negative")
    top = max_degree if degree is None else degree
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        raise ValueError("degree must be a non-negative integer")
    if n < top + 3:
        raise ValueError("too few sample points for this degree")
    if _mean_sd(x)[1] <= 0.0:
        raise ValueError("the parameter sample has no spread")
    basis = _orthonormal_basis(_power_columns(x, top))
    if degree is not None and len(basis) < degree + 1:
        raise ValueError("the polynomial basis is numerically dependent at this degree")

    def projections(q: list[list[float]], y: list[float]) -> list[float]:
        """Return the fitted values of ``y`` on the orthonormal basis ``q``.

        References:
            [EQ-MEAS-VOI-007].

        """
        fit = [0.0] * len(y)
        for column in q:
            coefficient = math.fsum(a * b for a, b in zip(column, y, strict=True))
            fit = [f + coefficient * c for f, c in zip(fit, column, strict=True)]
        return fit

    press: list[tuple[int, float]] = []
    chosen = len(basis) - 1 if degree is None else degree
    if degree is None:
        fits = [[0.0] * n for _ in rows]
        leverage = [0.0] * n
        for p, column in enumerate(basis):
            for d, y in enumerate(rows):
                coefficient = math.fsum(a * b for a, b in zip(column, y, strict=True))
                fits[d] = [
                    f + coefficient * c for f, c in zip(fits[d], column, strict=True)
                ]
            leverage = [h + c * c for h, c in zip(leverage, column, strict=True)]
            if n - (p + 1) < 2:
                break
            total = math.fsum(
                math.fsum(
                    ((y[i] - fits[d][i]) / (1.0 - leverage[i])) ** 2 for i in range(n)
                )
                for d, y in enumerate(rows)
            )
            press.append((p, total))
        best_press = min(value for _, value in press)
        chosen = min(p for p, value in press if value <= best_press * (1.0 + tolerance))
    q_used = basis[: chosen + 1]
    fitted = [projections(q_used, y) for y in rows]
    estimate, gains = _partial_evpi(fitted)
    if estimate < -1e-10:
        raise ArithmeticError(f"negative partial EVPI {estimate:.3e}: numerical error")
    means = [math.fsum(y) / n for y in rows]
    r2: list[float] = []
    for y, f in zip(rows, fitted, strict=True):
        total_ss = math.fsum((v - math.fsum(y) / n) ** 2 for v in y)
        resid = math.fsum((a - b) ** 2 for a, b in zip(y, f, strict=True))
        r2.append(1.0 - resid / total_ss if total_ss > 0.0 else 1.0)
    se = math.nan
    if bootstrap > 0:
        rng = random.Random(seed)
        replicates: list[float] = []
        for _ in range(bootstrap):
            idx = [rng.randrange(n) for _ in range(n)]
            xb = [x[i] for i in idx]
            if _mean_sd(xb)[1] <= 0.0:
                continue
            qb = _orthonormal_basis(_power_columns(xb, chosen))
            if len(qb) < chosen + 1:
                continue
            fb = [projections(qb, [y[i] for i in idx]) for y in rows]
            replicates.append(_partial_evpi(fb)[0])
        if len(replicates) >= 2:
            se = _mean_sd(replicates)[1]
    best = max(range(len(rows)), key=lambda d: means[d])
    return RegressionEvpi(
        estimate,
        se,
        _mean_sd(gains)[1] / math.sqrt(n),
        chosen,
        degree is None,
        tuple(press),
        tuple(r2),
        n,
        bootstrap,
        means[best],
        best,
        "polynomial-regression",
    )


# ------------------------------------------------------ nested EVSI


@dataclass(frozen=True)
class NestedEvsi:
    """Two-level Monte Carlo estimates of EVSI from one simulation.

    Args:
        evsi_upper: ``mean_i max(E_i, 0) - max(mean E, 0)`` with ``E_i`` the
            inner-sample mean of the accept value; biased upward in
            expectation because the maximum is taken of a noisy mean.
        standard_error_upper: Standard error of ``evsi_upper`` over the
            outer sample.
        evsi_policy: Estimate with the decision chosen from ``E_i`` and
            valued with an independent inner sample ``E'_i``; biased
            downward because the decision is not always the best one.
        standard_error_policy: Its standard error.
        prior_value: Estimate of ``max(E u, 0)`` used by both.
        outer: Outer sample size (parameter and observation draws).
        inner: Inner sample size of each of the two inner means.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-VOI-008], [REF-RAINFORTH-ETAL-2018], [REF-ADES-LU-CLAXTON-2004].

    """

    evsi_upper: float
    standard_error_upper: float
    evsi_policy: float
    standard_error_policy: float
    prior_value: float
    outer: int
    inner: int
    seed: int


@_equation("EQ-MEAS-VOI-008")
def _check_size(value: int, name: str) -> int:
    """Validate a positive integer size.

    Args:
        value: Candidate.
        name: Argument name for the message.

    Returns:
        The value.

    Raises:
        ValueError: If not a positive integer.

    References:
        [EQ-MEAS-VOI-008]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@_equation("EQ-MEAS-VOI-001")
@_equation("EQ-MEAS-VOI-008")
def _normal_setup(
    prior_mean: float, prior_variance: float, noise_variance: float
) -> tuple[float, float, float, float]:
    """Return the prior and posterior scales of the conjugate normal model.

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Positive ``r``.

    Returns:
        ``(mu0, v0, tau, s)``: the preposterior standard deviation of the
        posterior mean ``tau = v0 / sqrt(v0 + r)`` and the posterior
        standard deviation ``s = sqrt(v0 r / (v0 + r))``.

    Raises:
        ValueError: If a variance is not positive.

    References:
        [EQ-MEAS-VOI-001], [EQ-MEAS-VOI-008].

    """
    mu0 = require_finite_real(prior_mean, name="prior_mean")
    v0 = require_finite_real(prior_variance, name="prior_variance")
    r = require_finite_real(noise_variance, name="noise_variance")
    if v0 <= 0.0 or r <= 0.0:
        raise ValueError("prior_variance and noise_variance must be positive")
    return mu0, v0, v0 / math.sqrt(v0 + r), math.sqrt(v0 * r / (v0 + r))


@_equation("EQ-MEAS-VOI-008")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_source("REF-RAINFORTH-ETAL-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_monte_carlo_evsi", operation="engineering.risk.evsi_estimation"
)
def nested_monte_carlo_evsi(
    prior_mean: float,
    prior_variance: float,
    noise_variance: float,
    accept_value: Callable[[float], float],
    *,
    outer: int,
    inner: int,
    seed: int,
) -> NestedEvsi:
    """Estimate EVSI by nested Monte Carlo and by policy evaluation.

    For each of ``outer`` draws, ``theta ~ N(mu0, v0)`` and
    ``y ~ N(theta, r)`` are simulated and the exact conjugate posterior
    ``N(m, s^2)`` is sampled twice with ``inner`` draws, giving two
    independent inner means ``E`` and ``E'`` of ``accept_value(theta)``.
    The naive estimator averages ``max(E, 0)``; the policy estimator
    averages ``1[E > 0] E'``. Exact posterior sampling removes the error of
    an inner approximation and leaves only the bias of the maximum
    [EQ-MEAS-VOI-008].

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Positive observation noise variance ``r``.
        accept_value: ``u(theta)``, the value of accepting (rejecting is
            worth zero).
        outer: Number of outer draws.
        inner: Posterior draws in each inner mean.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        Both estimates with their standard errors.

    Raises:
        ValueError: If a size or a variance is invalid.

    References:
        [EQ-MEAS-VOI-008], [REF-RAINFORTH-ETAL-2018], [REF-ADES-LU-CLAXTON-2004].

    """
    n = _check_size(outer, "outer")
    m_inner = _check_size(inner, "inner")
    mu0, v0, _, s = _normal_setup(prior_mean, prior_variance, noise_variance)
    r = float(noise_variance)
    rng = random.Random(seed)
    first: list[float] = []
    second: list[float] = []
    for _ in range(n):
        theta = rng.gauss(mu0, math.sqrt(v0))
        y = rng.gauss(theta, math.sqrt(r))
        post_mean = (mu0 / v0 + y / r) / (1.0 / v0 + 1.0 / r)
        first.append(
            math.fsum(accept_value(rng.gauss(post_mean, s)) for _ in range(m_inner))
            / m_inner
        )
        second.append(
            math.fsum(accept_value(rng.gauss(post_mean, s)) for _ in range(m_inner))
            / m_inner
        )
    average = [0.5 * (a + b) for a, b in zip(first, second, strict=True)]
    grand = math.fsum(average) / n
    now = max(grand, 0.0)
    indicator = 1.0 if grand > 0.0 else 0.0
    upper = [max(a, 0.0) - indicator * c for a, c in zip(first, average, strict=True)]
    policy = [
        (a > 0.0) * b - indicator * c
        for a, b, c in zip(first, second, average, strict=True)
    ]
    mu_u, sd_u = _mean_sd(upper)
    mu_p, sd_p = _mean_sd(policy)
    root = math.sqrt(n)
    return NestedEvsi(mu_u, sd_u / root, mu_p, sd_p / root, now, n, m_inner, seed)


@dataclass(frozen=True)
class NestedEvsiExpectation:
    """Closed-form expectation of the two nested estimators.

    Args:
        evsi: Exact EVSI of the normal model.
        expected_upper: Expectation of the naive nested estimator at the
            given inner size, with the outer expectation exact.
        expected_policy: Expectation of the policy-evaluation estimator.
        bias_upper: ``expected_upper - evsi`` (positive).
        bias_policy: ``expected_policy - evsi`` (negative).
        inner: Inner sample size.

    References:
        [EQ-MEAS-VOI-008].

    """

    evsi: float
    expected_upper: float
    expected_policy: float
    bias_upper: float
    bias_policy: float
    inner: int


@_equation("EQ-MEAS-VOI-001")
@_equation("EQ-MEAS-VOI-008")
@_scientific_method(
    "uncertis.nested_evsi_expectation",
    operation="engineering.risk.nested_monte_carlo_bias",
)
def nested_evsi_expectation(
    prior_mean: float,
    prior_variance: float,
    noise_variance: float,
    inner: int,
    *,
    break_even: float = 0.0,
) -> NestedEvsiExpectation:
    """Return the expectation of the nested estimators for ``u = theta - c``.

    The inner mean is normal around the posterior mean with variance
    ``s^2 / M``, so ``E`` is normal with mean ``mu = mu0 - c`` and variance
    ``w^2 = tau^2 + s^2 / M``. Hence the naive estimator has expectation
    ``E[max(N(mu, w^2), 0)] - max(mu, 0)`` and the policy estimator
    ``mu Phi(mu/w) + (tau^2/w) phi(mu/w) - max(mu, 0)``, because
    ``E[m 1(m + e > 0)]`` follows from the joint normal law of ``m`` and
    ``m + e`` [EQ-MEAS-VOI-008].

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Positive ``r``.
        inner: Inner sample size ``M``.
        break_even: ``c``.

    Returns:
        The exact EVSI and the two expectations with their biases.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-VOI-008], [EQ-MEAS-VOI-001].

    """
    m_inner = _check_size(inner, "inner")
    mu0, _, tau, s = _normal_setup(prior_mean, prior_variance, noise_variance)
    mu = mu0 - require_finite_real(break_even, name="break_even")
    now = max(mu, 0.0)
    evsi = _positive_part_mean(mu, tau**2) - now
    spread = tau**2 + s**2 / m_inner
    upper = _positive_part_mean(mu, spread) - now
    w = math.sqrt(spread)
    policy = mu * _STANDARD.cdf(mu / w) + (tau**2 / w) * _phi(mu / w) - now
    return NestedEvsiExpectation(
        evsi, upper, policy, upper - evsi, policy - evsi, m_inner
    )


@dataclass(frozen=True)
class NestedEvsiBiasRow:
    """Simulated and expected bias of the nested estimators at one inner size.

    Args:
        inner: Inner sample size.
        replications: Independent nested runs averaged.
        mean_upper: Mean naive estimate over the replications.
        mcse_upper: Monte Carlo standard error of that mean.
        mean_policy: Mean policy-evaluation estimate.
        mcse_policy: Its Monte Carlo standard error.
        expectation: Closed-form expectations at this inner size.
        bias_upper: ``mean_upper`` minus the exact EVSI.
        bias_policy: ``mean_policy`` minus the exact EVSI.
        z_upper: ``(mean_upper - expected_upper) / mcse_upper``.
        z_policy: ``(mean_policy - expected_policy) / mcse_policy``.

    References:
        [EQ-MEAS-VOI-008].

    """

    inner: int
    replications: int
    mean_upper: float
    mcse_upper: float
    mean_policy: float
    mcse_policy: float
    expectation: NestedEvsiExpectation
    bias_upper: float
    bias_policy: float
    z_upper: float
    z_policy: float


@_equation("EQ-MEAS-VOI-008")
@_source("REF-RAINFORTH-ETAL-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_evsi_bias_study",
    operation="engineering.decision.value_of_information",
)
def nested_evsi_bias_study(
    prior_mean: float,
    prior_variance: float,
    noise_variance: float,
    *,
    inner_sizes: Sequence[int],
    outer: int,
    replications: int,
    seed: int,
    break_even: float = 0.0,
) -> tuple[NestedEvsiBiasRow, ...]:
    """Study the bias of nested Monte Carlo EVSI as the inner sample grows.

    For each inner size, ``replications`` independent nested runs of
    :func:`nested_monte_carlo_evsi` with ``u = theta - c`` are averaged; the
    standard error combines the per-run standard errors,
    ``sqrt(sum se_k^2) / replications``. The result is set against the exact
    EVSI and the closed-form expectation of :func:`nested_evsi_expectation`, whose bias
    decays like ``1 / M`` [EQ-MEAS-VOI-008].

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Positive ``r``.
        inner_sizes: Inner sample sizes to study.
        outer: Outer draws per run.
        replications: Independent runs per inner size, at least 2.
        seed: Base seed; each run gets its own derived seed.
        break_even: ``c`` of the accept value ``theta - c``.

    Returns:
        One row per inner size.

    Raises:
        ValueError: If a size is invalid.

    References:
        [EQ-MEAS-VOI-008], [REF-RAINFORTH-ETAL-2018].

    """
    reps = _check_size(replications, "replications")
    if reps < 2:
        raise ValueError("replications must be at least 2")
    c = require_finite_real(break_even, name="break_even")

    def accept(theta: float) -> float:
        """Return the accept value ``theta - c``.

        References:
            [EQ-MEAS-VOI-008].

        """
        return theta - c

    rows: list[NestedEvsiBiasRow] = []
    for m_inner in inner_sizes:
        size = _check_size(m_inner, "inner size")
        runs = [
            nested_monte_carlo_evsi(
                prior_mean,
                prior_variance,
                noise_variance,
                accept,
                outer=outer,
                inner=size,
                seed=seed * 1_000_003 + size * 1009 + k,
            )
            for k in range(reps)
        ]
        mu_u = math.fsum(r.evsi_upper for r in runs) / reps
        mu_p = math.fsum(r.evsi_policy for r in runs) / reps
        se_u = math.sqrt(math.fsum(r.standard_error_upper**2 for r in runs)) / reps
        se_p = math.sqrt(math.fsum(r.standard_error_policy**2 for r in runs)) / reps
        expectation = nested_evsi_expectation(
            prior_mean, prior_variance, noise_variance, size, break_even=c
        )
        rows.append(
            NestedEvsiBiasRow(
                size,
                reps,
                mu_u,
                se_u,
                mu_p,
                se_p,
                expectation,
                mu_u - expectation.evsi,
                mu_p - expectation.evsi,
                (mu_u - expectation.expected_upper) / se_u,
                (mu_p - expectation.expected_policy) / se_p,
            )
        )
    return tuple(rows)


# ------------------------------------------------- three-action decision


@dataclass(frozen=True)
class ThreeActionSpec:
    """Losses and retest of a decision against one specification limit.

    The quantity conforms when ``q <= limit`` (``side="upper"``) or
    ``q >= limit`` (``side="lower"``). Accepting a nonconforming item costs
    ``false_accept_loss`` and rejecting a conforming one costs
    ``false_reject_loss``; correct decisions cost nothing. A retest costs
    ``retest_cost`` and adds one independent measurement with variance
    ``retest_noise_variance``, after which the better of accept and reject
    is chosen.

    Args:
        specification_limit: The limit ``T``, in the unit of the quantity.
        false_accept_loss: Loss of accepting a nonconforming item, positive.
        false_reject_loss: Loss of rejecting a conforming item, positive.
        retest_cost: Non-negative cost of the retest in the same loss unit.
        retest_noise_variance: Variance of the retest measurement; zero is a
            perfect retest, ``math.inf`` a useless one.
        side: ``"upper"`` or ``"lower"``.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-VOI-009], [REF-JCGM-106-2012].

    """

    specification_limit: float
    false_accept_loss: float
    false_reject_loss: float
    retest_cost: float
    retest_noise_variance: float
    side: str = "upper"

    @_equation("EQ-MEAS-VOI-009")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-VOI-009]. No mathematical equation is evaluated.

        """
        require_finite_real(self.specification_limit, name="specification_limit")
        if require_finite_real(self.false_accept_loss, name="false_accept_loss") <= 0.0:
            raise ValueError("false_accept_loss must be positive")
        if require_finite_real(self.false_reject_loss, name="false_reject_loss") <= 0.0:
            raise ValueError("false_reject_loss must be positive")
        _check_cost(self.retest_cost)
        r = float(self.retest_noise_variance)
        if math.isnan(r) or r < 0.0:
            raise ValueError("retest_noise_variance must be non-negative")
        if self.side not in ("upper", "lower"):
            raise ValueError("side must be 'upper' or 'lower'")


@dataclass(frozen=True)
class ThreeActionDecision:
    """Expected loss of accept, reject and retest at one posterior.

    Args:
        posterior_mean: Posterior mean of the quantity.
        posterior_sd: Posterior standard deviation.
        nonconformity_probability: ``P(q outside the specification)``.
        loss_accept: ``false_accept_loss`` times that probability.
        loss_reject: ``false_reject_loss`` times its complement.
        terminal_loss_after_retest: Expected loss of the better terminal
            action after the retest, before its cost.
        loss_retest: ``retest_cost`` plus that terminal loss.
        action: ``"accept"``, ``"reject"`` or ``"retest"``, the smallest
            expected loss (accept, then reject, then retest on ties).
        retest_information_value: ``min(loss_accept, loss_reject)`` minus
            the terminal loss after the retest, the EVSI of the retest in
            loss units, before its cost.
        retest_net_value: That value minus ``retest_cost``.

    References:
        [EQ-MEAS-VOI-009].

    """

    posterior_mean: float
    posterior_sd: float
    nonconformity_probability: float
    loss_accept: float
    loss_reject: float
    terminal_loss_after_retest: float
    loss_retest: float
    action: str
    retest_information_value: float
    retest_net_value: float


@dataclass(frozen=True)
class ActionRegion:
    """An interval of the posterior mean in which one action is optimal.

    Args:
        action: ``"accept"``, ``"reject"`` or ``"retest"``.
        lower: Lower end of the interval (``-inf`` for the first region).
        upper: Upper end (``inf`` for the last region).

    References:
        [EQ-MEAS-VOI-009].

    """

    action: str
    lower: float
    upper: float


@dataclass(frozen=True)
class ThreeActionRegions:
    """Optimal-action regions of the posterior mean for a fixed posterior sd.

    Args:
        posterior_sd: Posterior standard deviation the regions refer to.
        regions: Consecutive regions in increasing order of the posterior
            mean (for ``side="lower"`` that is the order of the quantity).
        switch_point: The posterior mean at which accepting and rejecting
            are equally costly, ignoring the retest.
        retest_never_optimal: Whether no retest region exists on the scan.
        scan: ``(low, high)`` posterior means that were scanned; a region
            that reaches the scan end is not claimed beyond it.

    References:
        [EQ-MEAS-VOI-009].

    """

    posterior_sd: float
    regions: tuple[ActionRegion, ...]
    switch_point: float
    retest_never_optimal: bool
    scan: tuple[float, float]


@_equation("EQ-MEAS-CONF-001")
@_equation("EQ-MEAS-VOI-009")
def _nonconformity(mean: float, sd: float, spec: ThreeActionSpec) -> float:
    """Return ``P(q is nonconforming)`` for ``q ~ N(mean, sd^2)``.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation (zero is deterministic; a value
            exactly at the limit conforms).
        spec: The specification.

    Returns:
        The probability that ``q`` lies beyond the limit.

    References:
        [EQ-MEAS-VOI-009], [EQ-MEAS-CONF-001].

    """
    limit = spec.specification_limit
    if sd <= 0.0:
        beyond = mean > limit if spec.side == "upper" else mean < limit
        return 1.0 if beyond else 0.0
    z = (mean - limit) / sd
    return _STANDARD.cdf(z) if spec.side == "upper" else _STANDARD.cdf(-z)


@_equation("EQ-MEAS-VOI-009")
def _terminal_loss(mean: float, sd: float, spec: ThreeActionSpec) -> float:
    """Return the expected loss of the best terminal action after a retest.

    The retest shrinks the posterior variance to
    ``s'^2 = s^2 r / (s^2 + r)`` and spreads the posterior mean as
    ``N(m, s^2 - s'^2)``; the expected loss is the integral of
    ``min(k_a p', k_r (1 - p'))`` over that law, split at the point where the
    two terms are equal and at ``T +- 8 s'`` where ``p'`` changes [EQ-MEAS-VOI-009].

    Args:
        mean: Current posterior mean.
        sd: Current posterior standard deviation.
        spec: The specification and losses.

    Returns:
        The expected terminal loss; zero for a perfect retest.

    References:
        [EQ-MEAS-VOI-009].

    """
    ka, kr = spec.false_accept_loss, spec.false_reject_loss
    r = float(spec.retest_noise_variance)
    if r == 0.0 and sd > 0.0:
        return 0.0
    if sd <= 0.0 or math.isinf(r):
        return min(
            ka * _nonconformity(mean, sd, spec),
            kr * (1.0 - _nonconformity(mean, sd, spec)),
        )
    post_sd = math.sqrt(sd * sd * r / (sd * sd + r))
    spread = math.sqrt(max(sd * sd - post_sd * post_sd, 0.0))
    if spread == 0.0:
        return min(
            ka * _nonconformity(mean, sd, spec),
            kr * (1.0 - _nonconformity(mean, sd, spec)),
        )
    sign = 1.0 if spec.side == "upper" else -1.0
    limit = spec.specification_limit

    def loss_at(m_new: float) -> float:
        """Return ``min(k_a p', k_r (1 - p'))`` at a new posterior mean.

        References:
            [EQ-MEAS-VOI-009].

        """
        p = _STANDARD.cdf(sign * (m_new - limit) / post_sd)
        return min(ka * p, kr * (1.0 - p))

    kink = limit + sign * post_sd * _STANDARD.inv_cdf(kr / (ka + kr))
    marks = [kink] + [limit + post_sd * j for j in range(-8, 9)]
    points = sorted({(v - mean) / spread for v in marks})
    return _integral(lambda w: loss_at(mean + spread * w) * _phi(w), points, 12.0)


@_equation("EQ-MEAS-VOI-009")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The guide's worked decisions are binary. The third retest action and "
        "its expected loss were not located."
    ),
)
@_scientific_method(
    "uncertis.three_action_decision", operation="engineering.risk.retest_decision"
)
def three_action_decision(
    posterior_mean: float, posterior_sd: float, spec: ThreeActionSpec
) -> ThreeActionDecision:
    """Return the expected loss of accept, reject and retest.

    With posterior ``q ~ N(m, s^2)``, the expected loss of accepting is
    ``k_a P(q nonconforming)`` and of rejecting ``k_r P(q conforming)``.
    Retesting costs ``c`` and then takes the better of the two under the
    updated posterior, whose mean is not yet known, so its expected loss is
    ``c`` plus the terminal loss of :func:`_terminal_loss` [EQ-MEAS-VOI-009].
    The result is a decision aid under the stated model and losses, not a
    certification.

    Args:
        posterior_mean: Posterior mean of the quantity.
        posterior_sd: Posterior standard deviation, non-negative.
        spec: Limit, losses, retest cost and retest noise.

    Returns:
        The three expected losses, the optimal action and the value of the
        retest.

    Raises:
        ValueError: If the posterior standard deviation is negative.

    References:
        [EQ-MEAS-VOI-009], [REF-JCGM-106-2012], [REF-HOWARD-1966].

    """
    m = require_finite_real(posterior_mean, name="posterior_mean")
    s = require_finite_real(posterior_sd, name="posterior_sd")
    if s < 0.0:
        raise ValueError("posterior_sd must be non-negative")
    p = _nonconformity(m, s, spec)
    loss_a = spec.false_accept_loss * p
    loss_r = spec.false_reject_loss * (1.0 - p)
    terminal = _terminal_loss(m, s, spec)
    loss_t = spec.retest_cost + terminal
    options = (("accept", loss_a), ("reject", loss_r), ("retest", loss_t))
    action = min(options, key=lambda item: item[1])[0]
    value = min(loss_a, loss_r) - terminal
    return ThreeActionDecision(
        m,
        s,
        p,
        loss_a,
        loss_r,
        terminal,
        loss_t,
        action,
        value,
        value - spec.retest_cost,
    )


@_equation("EQ-MEAS-VOI-009")
@_source("REF-BRENT-1973", where=None, relation="background")
@_scientific_method(
    "uncertis.three_action_regions", operation="uq.decision.action_regions"
)
def three_action_regions(
    posterior_sd: float,
    spec: ThreeActionSpec,
    *,
    half_width: float = 10.0,
    grid: int = 200,
) -> ThreeActionRegions:
    """Return the posterior-mean regions in which each action is optimal.

    The posterior mean is scanned on ``limit +- half_width * sd`` with
    ``grid`` intervals; wherever the optimal action changes, the boundary is
    the root of the difference of the two expected losses by Brent's method.
    Accept is optimal on the conforming side and reject on the other; a
    retest region sits between them when its cost is below the value of the
    information [EQ-MEAS-VOI-009].

    Args:
        posterior_sd: Posterior standard deviation, positive.
        spec: Limit, losses, retest cost and retest noise.
        half_width: Half-width of the scan in posterior standard deviations.
        grid: Number of scan intervals, at least 20.

    Returns:
        The regions in increasing order of the posterior mean.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-VOI-009], [REF-BRENT-1973].

    """
    s = require_finite_real(posterior_sd, name="posterior_sd")
    if s <= 0.0:
        raise ValueError("posterior_sd must be positive")
    width = require_finite_real(half_width, name="half_width")
    if width <= 0.0 or isinstance(grid, bool) or not isinstance(grid, int) or grid < 20:
        raise ValueError(
            "half_width must be positive and grid an integer of at least 20"
        )
    limit = spec.specification_limit
    sign = 1.0 if spec.side == "upper" else -1.0
    switch = limit + sign * s * _STANDARD.inv_cdf(
        spec.false_reject_loss / (spec.false_accept_loss + spec.false_reject_loss)
    )
    low, high = limit - width * s, limit + width * s
    xs = [low + (high - low) * i / grid for i in range(grid + 1)]
    losses = [three_action_decision(x, s, spec) for x in xs]
    names = [d.action for d in losses]
    loss_of = {
        "accept": "loss_accept",
        "reject": "loss_reject",
        "retest": "loss_retest",
    }

    def difference(first: str, second: str) -> Callable[[float], float]:
        """Return the loss of ``first`` minus the loss of ``second``.

        References:
            [EQ-MEAS-VOI-009].

        """

        def f(x: float) -> float:
            """Return the loss difference at posterior mean ``x``.

            References:
                [EQ-MEAS-VOI-009].

            """
            d = three_action_decision(x, s, spec)
            return float(getattr(d, loss_of[first]) - getattr(d, loss_of[second]))

        return f

    cuts: list[tuple[float, str]] = []
    for i in range(grid):
        if names[i] != names[i + 1]:
            f = difference(names[i], names[i + 1])
            cuts.append(
                (brent_root(f, xs[i], xs[i + 1], tolerance=1e-12).root, names[i + 1])
            )
    regions: list[ActionRegion] = []
    start = -math.inf
    current = names[0]
    for position, following in cuts:
        regions.append(ActionRegion(current, start, position))
        start, current = position, following
    regions.append(ActionRegion(current, start, math.inf))
    return ThreeActionRegions(
        s,
        tuple(regions),
        switch,
        all(region.action != "retest" for region in regions),
        (low, high),
    )
