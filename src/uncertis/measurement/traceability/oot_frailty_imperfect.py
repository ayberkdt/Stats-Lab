"""Shared gamma frailty for interval-censored records and an imperfect check.

Two extensions of :mod:`uncertis.measurement.traceability.oot_interval_brownian` and
:mod:`uncertis.measurement.traceability.oot_cure_checked` for the time to
out-of-tolerance of an instrument.

Shared frailty. Instruments of one group (a lot, a laboratory, a site) share a
multiplicative frailty ``Z`` with a gamma law of mean one and variance
``theta``; given ``Z`` the times are independent Weibull with the cumulative
hazard ``Z (t / eta)^beta``. A record says that the crossing lies in
``(L, R]`` (``R = inf``: still in tolerance at ``L``; ``L = R``: an exactly
known time).

- :func:`frailty_weibull_loglikelihood` is the marginal log-likelihood of the
  groups, obtained by writing every interval term as a difference of two
  exponentials and using the Laplace transform of the gamma law
  [EQ-MEAS-TRC-070]. For ``theta = 0`` it is the interval-censored
  likelihood of
  :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`
  and it tends to it as ``theta`` goes to zero;
- :func:`frailty_weibull_scores` are its analytic scores in
  ``(log eta, log beta, log theta)`` [EQ-MEAS-TRC-071];
- :func:`fit_frailty_weibull` maximizes it, reports the boundary
  ``theta = 0`` when the data show no shared frailty, and gives the marginal
  survival of a new instrument [EQ-MEAS-TRC-071].

Age replacement with an imperfect check and downtime. The instrument is
checked at ``tau, 2 tau, ...`` and a failure that has happened is found at
each check after it independently with probability ``p``; the instrument is
replaced when a failure is found or at the age ``T``, and a replacement takes
a downtime:

- :func:`imperfect_checked_cycle` gives the expected length of a cycle, the
  expected time that a failed instrument is used undetected, the
  probabilities of failure and of detection and the expected cost of a cycle
  [EQ-MEAS-TRC-072];
- :func:`imperfect_checked_cost_rate` is the long-run cost rate by the
  renewal-reward theorem and :func:`optimal_imperfect_checked_age` its
  minimizer over the age [EQ-MEAS-TRC-073]. With ``p = 1`` and no downtime
  they are the perfect-check policy of
  :func:`uncertis.measurement.traceability.oot_cure_checked.checked_age_replacement_cost_rate`;
- :func:`simulate_imperfect_checked_replacement` is a seeded renewal
  simulation used as a check, never as an expected value.

Assumptions:
    Independent groups; within a group the times are conditionally
    independent given a gamma frailty that does not depend on the checks;
    checks that do not depend on the unobserved crossing; for the policy a
    Weibull time to failure, checks that miss a failure independently, a
    failure that does not stop the use of the instrument until it is found
    and renewal to an as-good-as-new instrument.

Common pitfalls:
    - The frailty variance is only identified from groups with at least two
      records; with groups of one record it is confounded with the shape and
      the fit is poor. A variance at the boundary ``theta = 0`` is reported
      as such (``at_boundary``) and is not a failure of the fit.
    - The shape and scale of the fit are conditional on the frailty, so they
      are not those of the marginal law; the marginal survival of a new
      instrument is ``(1 + theta H(t))^(-1/theta)``, which is longer-tailed
      than the Weibull law of the same ``eta`` and ``beta``.
    - The marginal likelihood expands the product of the interval terms of a
      group into ``2^m`` terms of alternating sign, ``m`` being the number of its
      finite-interval records. The sum loses digits when the intervals are narrow, so a
      group with more than sixteen such records, or one whose terms cancel by more than
      seven digits, is refused with a message and not evaluated with a silent loss of
      accuracy. For groups of narrow intervals
      :mod:`uncertis.measurement.traceability.oot_frailty_quadrature` computes the gamma
      likelihood by quadrature over the frailty.
    - A missed check is not a check that was not made: the policy with an
      imperfect check lengthens the cycle and raises the undetected time, so
      its cost rate is not that of a perfect check at a longer interval.
    - The cost rate of the checked policy is not smooth in the age: it has a
      kink at every multiple of the check interval and its minimum can sit
      at a check. If the downtime after a detected failure differs from that
      after the replacement at the age it also jumps there, because a check
      at the age finds the failure with probability ``p``; the minimizer is
      then the limit from the left, replacement just before the check.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-072], [EQ-MEAS-TRC-073].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.oot_covariates_modes import (
    _central_hessian,
    _covariance,
    _maximize,
)
from uncertis.measurement.traceability.oot_cure_checked import (
    _golden,
    _mean_min,
    _survival,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    IntervalWeibullFit,
    _group,
    _loglik_grad,
    fit_interval_weibull,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    ReplacementSimulation,
)

__all__ = [
    "FrailtyWeibullFit",
    "ImperfectCheckCosts",
    "ImperfectCheckedCycle",
    "OptimalImperfectCheckedAge",
    "fit_frailty_weibull",
    "frailty_weibull_loglikelihood",
    "frailty_weibull_scores",
    "imperfect_checked_cost_rate",
    "imperfect_checked_cycle",
    "optimal_imperfect_checked_age",
    "simulate_imperfect_checked_replacement",
]

_BIG = 700.0
_MAX_INTERVALS = 16
_CANCELLATION = 1e-7
_LAMBDA_LOW = math.log(1e-5)
_LAMBDA_HIGH = math.log(1e3)
_MAX_CHECKS = 2_000_000

Matrix = tuple[tuple[float, ...], ...]


class _Cancellation(ValueError):
    """The alternating sum of a group has lost too many digits.

    References:
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """


@_equation("EQ-MEAS-TRC-070")
def _positive(value: float, name: str) -> float:
    """Validate a finite positive number.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite and positive.

    References:
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-TRC-072")
def _non_negative(value: float, name: str) -> float:
    """Validate a finite non-negative number.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite or is negative.

    References:
        [EQ-MEAS-TRC-072]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return x


@_equation("EQ-MEAS-TRC-072")
def _probability(value: float, name: str) -> float:
    """Validate a number in the closed unit interval.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite or lies outside ``[0, 1]``.

    References:
        [EQ-MEAS-TRC-072]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return x


# ----------------------------------------------------------- gamma frailty


@dataclass(frozen=True)
class _Prepared:
    """One group with the logarithms of its record bounds.

    Args:
        exact: Natural logs of the exactly known times.
        lowers: Natural logs of the positive lower bounds that enter the
            base sum (those of right-censored records and of intervals).
        intervals: ``(log L, log R)`` of the finite intervals, ``log L`` being
            ``-inf`` for ``L = 0``.
        records: The records of the group.

    References:
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """

    exact: tuple[float, ...]
    lowers: tuple[float, ...]
    intervals: tuple[tuple[float, float], ...]
    records: tuple[IntervalOotRecord, ...]


@_equation("EQ-MEAS-TRC-070")
def _prepare(groups: Sequence[Sequence[IntervalOotRecord]]) -> list[_Prepared]:
    """Validate the groups and take the logarithms of their bounds.

    Args:
        groups: One sequence of interval records per group.

    Returns:
        One prepared group per input group.

    Raises:
        ValueError: If there are no groups, a group is empty, an entry is not
            an interval record, or a group has more than sixteen records with
            a finite interval.

    References:
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """
    if not groups:
        raise ValueError("at least one group is required")
    out: list[_Prepared] = []
    for index, group in enumerate(groups):
        if not group:
            raise ValueError(f"group {index} is empty")
        exact: list[float] = []
        lowers: list[float] = []
        intervals: list[tuple[float, float]] = []
        for rec in group:
            if not isinstance(rec, IntervalOotRecord):
                raise ValueError("every record must be an IntervalOotRecord")
            if rec.lower == rec.upper:
                exact.append(math.log(rec.lower))
            elif math.isinf(rec.upper):
                lowers.append(math.log(rec.lower))
            else:
                log_lo = math.log(rec.lower) if rec.lower > 0.0 else -math.inf
                if rec.lower > 0.0:
                    lowers.append(log_lo)
                intervals.append((log_lo, math.log(rec.upper)))
        if len(intervals) > _MAX_INTERVALS:
            raise ValueError(
                f"group {index} has {len(intervals)} records with a finite "
                f"interval; at most {_MAX_INTERVALS} are supported"
            )
        out.append(
            _Prepared(tuple(exact), tuple(lowers), tuple(intervals), tuple(group))
        )
    return out


@_equation("EQ-MEAS-TRC-071")
def _series_h(x: float) -> float:
    """Return ``log(1 + x) - x / (1 + x)`` without cancellation for small ``x``.

    Args:
        x: A number greater than ``-1``.

    Returns:
        The difference, from its series ``sum_{n>=2} (-1)^n (n-1) x^n / n``
        (derived here) for ``|x| < 0.01`` and from the two terms otherwise.

    References:
        [EQ-MEAS-TRC-071].

    """
    if abs(x) >= 0.01:
        return math.log1p(x) - x / (1.0 + x)
    total = 0.0
    power = x * x
    for n in range(2, 14):
        total += (-1.0) ** n * (n - 1.0) / n * power
        power *= x
    return total


@_equation("EQ-MEAS-TRC-070")
@_equation("EQ-MEAS-TRC-071")
def _group_value(
    prep: _Prepared, mu: float, beta: float, theta: float
) -> tuple[float, float, float, float]:
    """Return the marginal log-likelihood of one group and its scores.

    With ``H(t) = exp(beta (log t - mu))`` the conditional terms are
    ``exp(-Z H(L))`` (right-censored), ``exp(-Z H(L)) - exp(-Z H(R))``
    (interval) and ``Z h(t) exp(-Z H(t))`` (exact). Expanding the product of
    the ``m`` interval terms into ``2^m`` signed exponentials and using
    ``E[Z^k exp(-s Z)] = prod_{j<k} (1 + j theta) (1 + theta s)^(-1/theta - k)``
    for a gamma ``Z`` of mean one and variance ``theta`` (derived here, the
    Laplace transform of the gamma law being classical and not read) gives
    ``L_g = prod h(t_i) prod_{j<k} (1 + j theta) sum_S (-1)^|S|
    (1 + theta s_S)^(-1/theta - k)`` with ``s_S`` the base sum of the
    cumulative hazards plus those increments ``H(R) - H(L)`` that are in
    ``S``. Because every term of ``s_S`` is an ``H``, ``d s / d mu = -beta s``
    and ``d s / d rho = beta r`` with ``r`` the same sum weighted by
    ``log t - mu``.

    Args:
        prep: The prepared group.
        mu: ``log eta``.
        beta: Shape.
        theta: Frailty variance, positive.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho, d ell / d log theta)``.

    Raises:
        _Cancellation: If the alternating sum has lost more than seven digits.

    References:
        [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-071].

    """
    log_beta = math.log(beta)
    s0 = r0 = log_h = g_mu_h = g_rho_h = 0.0
    for lt in prep.exact:
        w = lt - mu
        a = math.exp(min(beta * w, _BIG))
        s0 += a
        r0 += w * a
        log_h += log_beta - beta * mu + (beta - 1.0) * lt
        g_mu_h -= beta
        g_rho_h += 1.0 + beta * w
    for ll in prep.lowers:
        w = ll - mu
        a = math.exp(min(beta * w, _BIG))
        s0 += a
        r0 += w * a
    steps_s: list[float] = []
    steps_r: list[float] = []
    for ll, lr in prep.intervals:
        w_r = lr - mu
        a_r = math.exp(min(beta * w_r, _BIG))
        if math.isinf(ll):
            steps_s.append(a_r)
            steps_r.append(w_r * a_r)
        else:
            w_l = ll - mu
            a_l = math.exp(min(beta * w_l, _BIG))
            steps_s.append(a_l * math.expm1(min(beta * (lr - ll), _BIG)))
            steps_r.append(w_r * a_r - w_l * a_l)
    s_list = [s0]
    r_list = [r0]
    signs = [1.0]
    for ds, dr in zip(steps_s, steps_r, strict=True):
        s_list += [s + ds for s in s_list]
        r_list += [r + dr for r in r_list]
        signs += [-v for v in signs]
    k = len(prep.exact)
    q = 1.0 / theta + k
    log_p = sum(math.log1p(j * theta) for j in range(k))
    p_prime = sum(j / (1.0 + j * theta) for j in range(k))
    t_a: list[float] = []
    t_mu: list[float] = []
    t_rho: list[float] = []
    t_th: list[float] = []
    mags: list[float] = []
    for sign, s, r in zip(signs, s_list, r_list, strict=True):
        x = theta * s
        e = math.exp(-q * math.log1p(x))
        mags.append(e)
        t_a.append(sign * e)
        t_mu.append(sign * e * q * theta * beta * s / (1.0 + x))
        t_rho.append(-sign * e * q * theta * beta * r / (1.0 + x))
        g_s = _series_h(x) / (theta * theta) - k * s / (1.0 + x)
        t_th.append(sign * e * g_s)
    total = math.fsum(t_a)
    if total <= _CANCELLATION * math.fsum(mags):
        raise _Cancellation(
            "the terms of a group cancel by more than seven digits; use wider "
            "intervals or fewer interval records in the group"
        )
    ell = log_h + log_p + math.log(total)
    g_mu = g_mu_h + math.fsum(t_mu) / total
    g_rho = g_rho_h + math.fsum(t_rho) / total
    g_lam = theta * (p_prime + math.fsum(t_th) / total)
    return ell, g_mu, g_rho, g_lam


@_equation("EQ-MEAS-TRC-070")
@_equation("EQ-MEAS-TRC-071")
def _total(
    preps: Sequence[_Prepared], mu: float, beta: float, theta: float
) -> tuple[float, float, float, float]:
    """Return the summed log-likelihood of the groups and its scores.

    Args:
        preps: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Frailty variance, non-negative. For zero the ordinary
            interval-censored likelihood of all the records is used and the
            score in ``log theta`` is returned as zero.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho, d ell / d log theta)``.

    References:
        [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-071].

    """
    if theta == 0.0:
        flat = [rec for p in preps for rec in p.records]
        ell, g_mu, g_rho = _loglik_grad(_group(flat), mu, beta)
        return ell, g_mu, g_rho, 0.0
    ell = g_mu = g_rho = g_lam = 0.0
    for prep in preps:
        a, b, c, d = _group_value(prep, mu, beta, theta)
        ell += a
        g_mu += b
        g_rho += c
        g_lam += d
    return ell, g_mu, g_rho, g_lam


@_equation("EQ-MEAS-TRC-030")
@_equation("EQ-MEAS-TRC-070")
@_scientific_method(
    "uncertis.frailty_weibull_loglikelihood",
    operation="measurement.traceability.frailty_weibull_likelihood",
)
def frailty_weibull_loglikelihood(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
) -> float:
    """Return the marginal log-likelihood of groups with a shared gamma frailty.

    Instruments of one group have, given a gamma frailty ``Z`` of mean one and
    variance ``theta``, independent Weibull times with the cumulative hazard
    ``Z (t / eta)^beta``. The log-likelihood is the sum over groups of the log
    of ``E[prod_i term_i(Z)]``, evaluated by the Laplace transform of the
    gamma law (derived here, see :func:`_group_value`). For ``theta = 0`` it is
    the interval-censored log-likelihood of all the records.

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.
        theta: Non-negative frailty variance.

    Returns:
        The marginal log-likelihood.

    Raises:
        ValueError: If a parameter is invalid, a group is empty or has more
            than sixteen finite-interval records, or the terms of a group
            cancel by more than seven digits.

    References:
        [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    var = _non_negative(theta, "theta")
    preps = _prepare(groups)
    return _total(preps, math.log(scale), shape, var)[0]


@_equation("EQ-MEAS-TRC-071")
@_scientific_method(
    "uncertis.frailty_weibull_scores",
    operation="measurement.traceability.frailty_likelihood_scores",
)
def frailty_weibull_scores(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
) -> tuple[float, float, float]:
    """Return the scores of the marginal log-likelihood in log parameters.

    The derivatives are taken with respect to ``(log eta, log beta,
    log theta)`` (derived here by differentiating the signed sum of
    :func:`_group_value`; the derivative with respect to ``theta`` uses
    ``log(1 + x) - x / (1 + x)`` of the argument ``x = theta s``).

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.
        theta: Positive frailty variance.

    Returns:
        The three scores.

    Raises:
        ValueError: As :func:`frailty_weibull_loglikelihood`, and if
            ``theta`` is not positive.

    References:
        [EQ-MEAS-TRC-071].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    var = _positive(theta, "theta")
    preps = _prepare(groups)
    _, g_mu, g_rho, g_lam = _total(preps, math.log(scale), shape, var)
    return g_mu, g_rho, g_lam


@dataclass(frozen=True)
class FrailtyWeibullFit:
    """Maximum-likelihood Weibull fit with a shared gamma frailty.

    Args:
        eta: Conditional Weibull scale (given a frailty of one).
        beta: Conditional shape.
        theta: Frailty variance; ``0`` at the boundary.
        loglik: Marginal log-likelihood at the solution.
        covariance: Inverse observed information in ``(log eta, log beta,
            log theta)`` (a ``2 x 2`` matrix in ``(log eta, log beta)`` when
            ``theta`` is held or at the boundary), or ``None`` when it is not
            positive definite.
        loglik_no_frailty: Log-likelihood of the fit without frailty.
        at_boundary: Whether the maximum is at ``theta = 0``.
        theta_held: Whether ``theta`` was given and not estimated.
        n_groups: Number of groups.
        n_records: Number of records.
        gradient_norm: Largest absolute score at the solution (in the
            parameters that were estimated).
        converged: Whether the iteration converged.

    References:
        [EQ-MEAS-TRC-071]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    theta: float
    loglik: float
    covariance: Matrix | None
    loglik_no_frailty: float
    at_boundary: bool
    theta_held: bool
    n_groups: int
    n_records: int
    gradient_norm: float
    converged: bool

    @property
    @_equation("EQ-MEAS-TRC-071")
    def lr_statistic(self) -> float:
        """Return twice the log-likelihood gain over the model without frailty.

        Returns:
            ``2 (loglik - loglik_no_frailty)``, never negative.

        References:
            [EQ-MEAS-TRC-071]. No mathematical equation is evaluated.

        """
        return max(2.0 * (self.loglik - self.loglik_no_frailty), 0.0)

    @_equation("EQ-MEAS-TRC-070")
    def conditional_survival(self, time: float, frailty: float = 1.0) -> float:
        """Return ``exp(-z (t / eta)^beta)`` for a given frailty ``z``.

        Args:
            time: Non-negative time since adjustment.
            frailty: Non-negative frailty value.

        Returns:
            The in-tolerance probability of an instrument with that frailty.

        Raises:
            ValueError: If an argument is negative or not finite.

        References:
            [EQ-MEAS-TRC-070].

        """
        t = _non_negative(time, "time")
        z = _non_negative(frailty, "frailty")
        return math.exp(-z * (t / self.eta) ** self.beta)

    @_equation("EQ-MEAS-TRC-070")
    def survival(self, time: float) -> float:
        """Return the marginal in-tolerance probability of a new instrument.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``(1 + theta H(t))^(-1 / theta)`` with ``H = (t / eta)^beta``, and
            ``exp(-H)`` for ``theta = 0`` (derived here from the Laplace
            transform of the gamma law).

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-070].

        """
        t = _non_negative(time, "time")
        h = (t / self.eta) ** self.beta
        if self.theta == 0.0:
            return math.exp(-h)
        return math.exp(-math.log1p(self.theta * h) / self.theta)


@_equation("EQ-MEAS-TRC-070")
def _flat(preps: Sequence[_Prepared]) -> list[IntervalOotRecord]:
    """Return all the records of the prepared groups.

    Args:
        preps: Prepared groups.

    Returns:
        The records in group order.

    References:
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """
    return [rec for p in preps for rec in p.records]


@_equation("EQ-MEAS-TRC-071")
def _fit_from_interval(
    fit: IntervalWeibullFit, preps: Sequence[_Prepared], held: bool
) -> FrailtyWeibullFit:
    """Return the boundary solution ``theta = 0`` from the ordinary fit.

    Args:
        fit: The fit of :func:`fit_interval_weibull` on all the records.
        preps: Prepared groups.
        held: Whether ``theta = 0`` was requested.

    Returns:
        A frailty fit with ``theta = 0`` and the covariance of the ordinary
        fit.

    References:
        [EQ-MEAS-TRC-071].

    """
    cov: Matrix | None = None
    if fit.covariance is not None:
        cov = tuple(tuple(r) for r in fit.covariance)
    return FrailtyWeibullFit(
        eta=fit.eta,
        beta=fit.beta,
        theta=0.0,
        loglik=fit.loglik,
        covariance=cov,
        loglik_no_frailty=fit.loglik,
        at_boundary=not held,
        theta_held=held,
        n_groups=len(preps),
        n_records=sum(len(p.records) for p in preps),
        gradient_norm=fit.gradient_norm,
        converged=fit.converged,
    )


@_equation("EQ-MEAS-TRC-070")
@_equation("EQ-MEAS-TRC-071")
@_scientific_method(
    "uncertis.fit_frailty_weibull",
    operation="measurement.traceability.frailty_weibull_fit",
)
def fit_frailty_weibull(
    groups: Sequence[Sequence[IntervalOotRecord]],
    *,
    theta: float | None = None,
) -> FrailtyWeibullFit:
    """Fit a Weibull law with a shared gamma frailty to interval-censored groups.

    The marginal log-likelihood of :func:`frailty_weibull_loglikelihood` is
    maximized in ``(log eta, log beta, log theta)`` by the damped Newton
    iteration of
    :func:`uncertis.measurement.traceability.oot_covariates_modes._maximize` on the
    analytic scores (derived here), started from the fit without frailty and
    two values of ``theta``. The variance is searched in ``[1e-5, 1e3]``; if
    no interior point beats the fit without frailty the maximum is reported at
    the boundary ``theta = 0`` with the parameters of
    :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`.
    With ``theta`` given it is held and only ``(log eta, log beta)`` are
    estimated (``theta = 0`` is the fit without frailty).

    Args:
        groups: One sequence of interval records per group.
        theta: Held frailty variance, non-negative, or ``None`` to estimate it.

    Returns:
        The fit; ``covariance`` is the inverse observed information.

    Raises:
        ValueError: If the groups are invalid, no record has a finite upper
            bound, ``theta`` is negative, or the terms of a group cancel by
            more than seven digits at the starting point.

    References:
        [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-071].

    """
    preps = _prepare(groups)
    held = None if theta is None else _non_negative(theta, "theta")
    base = fit_interval_weibull(_flat(preps))
    if held == 0.0:
        return _fit_from_interval(base, preps, True)
    mu0 = math.log(base.eta)
    rho0 = math.log(base.beta)

    def evaluate_full(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho, lambda)``.

        Args:
            v: ``(log eta, log beta, log theta)``.

        Returns:
            ``(ell, scores)``; ``-inf`` outside the search range or when a
            group cancels.

        References:
            [EQ-MEAS-TRC-071].

        """
        if not _LAMBDA_LOW <= v[2] <= _LAMBDA_HIGH:
            return -math.inf, [0.0, 0.0, 0.0]
        try:
            ell, a, b, c = _total(preps, v[0], math.exp(v[1]), math.exp(v[2]))
        except _Cancellation:
            return -math.inf, [0.0, 0.0, 0.0]
        return ell, [a, b, c]

    if held is not None:

        def evaluate_held(v: Sequence[float]) -> tuple[float, list[float]]:
            """Return the log-likelihood and scores in ``(mu, rho)``.

            Args:
                v: ``(log eta, log beta)``.

            Returns:
                ``(ell, scores)``.

            References:
                [EQ-MEAS-TRC-071].

            """
            ell, a, b, _ = _total(preps, v[0], math.exp(v[1]), held)
            return ell, [a, b]

        start = evaluate_held([mu0, rho0])
        if not math.isfinite(start[0]):
            raise ValueError("the likelihood cannot be evaluated at the start")
        sol, ell, grad, ok = _maximize(evaluate_held, [mu0, rho0])
        hess = _central_hessian(evaluate_held, sol)
        return FrailtyWeibullFit(
            eta=math.exp(sol[0]),
            beta=math.exp(sol[1]),
            theta=held,
            loglik=ell,
            covariance=_covariance(hess),
            loglik_no_frailty=base.loglik,
            at_boundary=False,
            theta_held=True,
            n_groups=len(preps),
            n_records=sum(len(p.records) for p in preps),
            gradient_norm=max(abs(g) for g in grad),
            converged=ok,
        )

    best: tuple[list[float], float, list[float], bool] | None = None
    for theta_start in (0.3, 0.02):
        first = evaluate_full([mu0, rho0, math.log(theta_start)])
        if not math.isfinite(first[0]):
            continue
        cand = _maximize(evaluate_full, [mu0, rho0, math.log(theta_start)])
        if math.isfinite(cand[1]) and (best is None or cand[1] > best[1]):
            best = cand
        if (
            best is not None
            and best[3]
            and max(abs(g) for g in best[2]) < 1e-6
            and best[1] > base.loglik + 1e-9
        ):
            break
    if best is None:
        raise ValueError("the likelihood cannot be evaluated at the start")
    sol, ell, grad, ok = best
    interior = ell > base.loglik + 1e-9 and _LAMBDA_LOW + 1e-3 < sol[2]
    if not interior:
        return _fit_from_interval(base, preps, False)
    hess = _central_hessian(evaluate_full, sol)
    return FrailtyWeibullFit(
        eta=math.exp(sol[0]),
        beta=math.exp(sol[1]),
        theta=math.exp(sol[2]),
        loglik=ell,
        covariance=_covariance(hess),
        loglik_no_frailty=base.loglik,
        at_boundary=False,
        theta_held=False,
        n_groups=len(preps),
        n_records=sum(len(p.records) for p in preps),
        gradient_norm=max(abs(g) for g in grad),
        converged=ok,
    )


# ------------------------------------- imperfect checks and downtime


@dataclass(frozen=True)
class ImperfectCheckCosts:
    """Costs and downtimes of replacement with imperfect periodic checks.

    Args:
        replacement_cost: Cost ``c_r`` paid at every renewal, positive.
        failure_cost: Extra cost ``c_o`` of a failure (paid once per failed
            instrument, whether it is found at a check or at the preventive
            replacement), non-negative.
        undetected_cost_rate: Cost ``c_u`` per unit time that an instrument is
            used out of tolerance before the failure is found, non-negative.
        downtime_detected: Time ``d_d`` out of service for the replacement
            that follows a failure found at a check, non-negative.
        downtime_preventive: Time ``d_p`` out of service for the replacement
            at the age, non-negative.
        downtime_cost_rate: Cost ``c_d`` per unit time of downtime,
            non-negative.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-TRC-073]. No mathematical equation is evaluated.

    """

    replacement_cost: float
    failure_cost: float = 0.0
    undetected_cost_rate: float = 0.0
    downtime_detected: float = 0.0
    downtime_preventive: float = 0.0
    downtime_cost_rate: float = 0.0

    @_equation("EQ-MEAS-TRC-073")
    def __post_init__(self) -> None:
        """Validate the costs.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-TRC-073]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self,
            "replacement_cost",
            _positive(self.replacement_cost, "replacement_cost"),
        )
        for name in (
            "failure_cost",
            "undetected_cost_rate",
            "downtime_detected",
            "downtime_preventive",
            "downtime_cost_rate",
        ):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))


@dataclass(frozen=True)
class ImperfectCheckedCycle:
    """Expected quantities of one cycle with imperfect checks and downtime.

    Args:
        operating_length: Expected time ``L`` that the instrument is in use.
        length: Expected length of the cycle including the downtime.
        undetected: Expected time ``E[U]`` that a failed instrument is used
            before the failure is found.
        failure_probability: Probability ``F(T)`` that the instrument fails
            before the replacement age.
        detected_probability: Probability that a failure is found at a check
            before the age is reached.
        expected_cost: Expected cost of the cycle.

    References:
        [EQ-MEAS-TRC-072]. No mathematical equation is evaluated.

    """

    operating_length: float
    length: float
    undetected: float
    failure_probability: float
    detected_probability: float
    expected_cost: float


@_equation("EQ-MEAS-TRC-072")
def _operating(
    age: float, tau: float, p: float, eta: float, beta: float
) -> tuple[float, float]:
    """Return the expected operating time of a cycle and ``P(detected)``.

    With ``G_j = (1 - p) G_{j-1} + S((j-1) tau) - S(j tau)`` the probability
    that a failure has happened by the check ``j`` and was not found at an
    earlier check, the failure is found at the check ``j`` with probability
    ``p G_j`` and the cycle ends at the age with probability
    ``S(m tau) + (1 - p) G_m``, so
    ``L = sum_{j<=m} j tau p G_j + T [S(m tau) + (1 - p) G_m]`` with
    ``m = floor(T / tau)`` (derived here). For ``T = inf`` the sum runs to the
    horizon where ``S`` is below ``1e-26`` and the tail ``G_j = (1 - p)^{j-J}
    G_J`` is added in closed form.

    Args:
        age: Age ``T``, positive (``inf`` allowed when ``p > 0``).
        tau: Check interval, positive.
        p: Detection probability at a check.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        ``(L, P(detected before the age))``.

    Raises:
        ValueError: If there would be more than two million checks.

    References:
        [EQ-MEAS-TRC-072].

    """
    r = 1.0 - p
    infinite = math.isinf(age)
    if infinite:
        horizon = eta * 60.0 ** (1.0 / beta)
        m = int(horizon / tau) + 2
    else:
        m = int(age / tau)
    if m > _MAX_CHECKS:
        raise ValueError("too many checks; use a larger interval")
    g = 0.0
    terms: list[float] = []
    detected: list[float] = []
    h_prev = 0.0
    for j in range(1, m + 1):
        h_now = ((j * tau) / eta) ** beta
        d_f = math.exp(-h_prev) * -math.expm1(-(h_now - h_prev))
        g = r * g + d_f
        terms.append(j * tau * p * g)
        detected.append(p * g)
        h_prev = h_now
    length = math.fsum(terms)
    found = math.fsum(detected)
    if infinite:
        length += tau * g * r * (m + 1.0 / p)
        found += g * r
        return length, min(found, 1.0)
    s_m = _survival(m * tau, eta, beta) if m > 0 else 1.0
    length += age * (s_m + r * g)
    return length, found


@_equation("EQ-MEAS-TRC-072")
@_scientific_method(
    "uncertis.imperfect_checked_cycle",
    operation="measurement.traceability.checked_replacement_cycle",
)
def imperfect_checked_cycle(
    age: float,
    interval: float,
    detection_probability: float,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> ImperfectCheckedCycle:
    """Return the expected cycle of replacement with imperfect periodic checks.

    The instrument is checked at ``tau, 2 tau, ...``; a failure is found at
    each check after it independently with probability ``p`` and the
    instrument is replaced then or at the age ``T``, whichever is first. The
    operating length ``L`` and the probability ``P_d`` that the cycle ends at
    a check are given by :func:`_operating`; the expected undetected time of
    a failed instrument is ``E[U] = L - E[min(X, T)]`` (derived here, the same
    identity as for a perfect check) and the downtime is ``d_d`` after a
    detected failure and ``d_p`` after the replacement at the age. The
    expected cost of the cycle is
    ``c_r + c_o F(T) + c_u E[U] + c_d (d_d P_d + d_p (1 - P_d))``
    [EQ-MEAS-TRC-072].

    Args:
        age: Replacement age ``T``, positive; ``inf`` means run until the
            failure is found (then ``p`` must be positive).
        interval: Time ``tau`` between checks, positive.
        detection_probability: Probability ``p`` that a check finds a failure
            that has happened, in ``[0, 1]``.
        eta: Weibull scale of the time to failure.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The expected cycle.

    Raises:
        ValueError: If an argument is invalid, ``age`` is infinite with
            ``p = 0``, or there would be more than two million checks.

    References:
        [EQ-MEAS-TRC-072].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    p = _probability(detection_probability, "detection_probability")
    t = float(age)
    if math.isnan(t) or t <= 0.0:
        raise ValueError("age must be positive")
    if math.isinf(t) and p == 0.0:
        raise ValueError("a failure is never found with p = 0 and no age")
    length_op, found = _operating(t, tau, p, scale, shape)
    fail = 1.0 if math.isinf(t) else -math.expm1(-((t / scale) ** shape))
    undetected = max(length_op - _mean_min(t, scale, shape), 0.0)
    down = costs.downtime_detected * found
    down += costs.downtime_preventive * (1.0 - found)
    cost = (
        costs.replacement_cost
        + costs.failure_cost * fail
        + costs.undetected_cost_rate * undetected
        + costs.downtime_cost_rate * down
    )
    return ImperfectCheckedCycle(
        operating_length=length_op,
        length=length_op + down,
        undetected=undetected,
        failure_probability=fail,
        detected_probability=found,
        expected_cost=cost,
    )


@_equation("EQ-MEAS-TRC-073")
@_scientific_method(
    "uncertis.imperfect_checked_cost_rate",
    operation="measurement.traceability.imperfect_check_policy_cost_rate",
)
def imperfect_checked_cost_rate(
    age: float,
    interval: float,
    detection_probability: float,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> float:
    """Return the long-run cost per unit time with imperfect checks and downtime.

    The cost rate is the expected cost of a cycle over its expected length
    including the downtime (renewal-reward theorem, classical and not read
    here, checked by simulation) [EQ-MEAS-TRC-073]. With ``p = 1`` and no
    downtime it is
    :func:`uncertis.measurement.traceability.oot_cure_checked.checked_age_replacement_cost_rate`.

    Args:
        age: Replacement age, positive (``inf`` for run until found).
        interval: Time between checks, positive.
        detection_probability: Probability that a check finds a failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-073].

    """
    cyc = imperfect_checked_cycle(
        age, interval, detection_probability, eta, beta, costs
    )
    return cyc.expected_cost / cyc.length


@dataclass(frozen=True)
class OptimalImperfectCheckedAge:
    """Replacement age that minimizes the cost rate with imperfect checks.

    Args:
        age: The recommended age (``inf`` for run until found).
        cost_rate: Cost rate at that age.
        failure_probability: Probability ``F(age)`` of a failure before it.
        run_to_detection_rate: Cost rate without preventive replacement
            (``inf`` when ``p = 0``).
        finite_minimum: Whether a finite age beats run to detection.
        at_check: Whether the age is a multiple of the check interval.
        capped: Whether the policy maximum replaced the minimizer.

    References:
        [EQ-MEAS-TRC-073]. No mathematical equation is evaluated.

    """

    age: float
    cost_rate: float
    failure_probability: float
    run_to_detection_rate: float
    finite_minimum: bool
    at_check: bool
    capped: bool


@_equation("EQ-MEAS-TRC-073")
@_scientific_method(
    "uncertis.optimal_imperfect_checked_age",
    operation="measurement.traceability.optimal_replacement_age",
)
def optimal_imperfect_checked_age(
    interval: float,
    detection_probability: float,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    max_age: float | None = None,
) -> OptimalImperfectCheckedAge:
    """Find the replacement age that minimizes the cost rate with imperfect checks.

    The cost rate is evaluated on 800 ages with ``(T / eta)^beta`` log-spaced
    between ``1e-12`` and ``50`` together with the multiples of the interval in
    that range (when there are at most 4000), compared with the rate of
    running until a failure is found, and the best point is refined between
    its neighbours by the multiples of the interval inside that bracket and a
    golden-section minimum on the cell around the best of them. The rate has a
    kink at every multiple of the interval (the derivative of the expected
    operating length is piecewise constant, derived here), so the minimum can
    be at a check. When the downtime after a detected failure differs from
    the downtime after the replacement at the age, the rate also jumps at a
    multiple of the interval (the check at the age counts as a check), and
    the minimizer can be the limit from the left, an age a hair below the
    check, which is then reported with ``at_check`` true. A second local
    minimum between points is not excluded [EQ-MEAS-TRC-073].

    Args:
        interval: Time between checks, positive.
        detection_probability: Probability that a check finds a failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-073].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    p = _probability(detection_probability, "detection_probability")
    cap = None if max_age is None else _positive(max_age, "max_age")

    def rate(t: float) -> float:
        """Return the cost rate at an age.

        Args:
            t: Replacement age.

        Returns:
            The cost rate of the policy.

        References:
            [EQ-MEAS-TRC-073].

        """
        return imperfect_checked_cost_rate(t, tau, p, scale, shape, costs)

    rtf = math.inf if p == 0.0 else rate(math.inf)
    n_grid = 800
    lx0, lx1 = math.log(1e-12), math.log(50.0)
    ages = {
        scale * math.exp((lx0 + (lx1 - lx0) * i / (n_grid - 1)) / shape)
        for i in range(n_grid)
    }
    top = max(ages)
    if top / tau <= 4000.0:
        ages.update(j * tau for j in range(1, int(top / tau) + 1))
    grid = sorted(ages)
    values = [rate(a) for a in grid]
    i_best = min(range(len(grid)), key=lambda i: values[i])
    finite = i_best < len(grid) - 1 and values[i_best] < rtf
    best_age = grid[i_best]
    best_rate = values[i_best]
    if finite:
        lo = grid[max(i_best - 1, 0)]
        hi = grid[i_best + 1]
        pts = {lo, hi, best_age}
        first = int(lo / tau) + 1
        last = int(hi / tau)
        if 0 < last - first + 1 <= 2000:
            pts.update(j * tau for j in range(first, last + 1))
        sub = sorted(pts)
        sub_vals = [rate(a) for a in sub]
        j_best = min(range(len(sub)), key=lambda j: sub_vals[j])
        best_age, best_rate = sub[j_best], sub_vals[j_best]
        a = sub[max(j_best - 1, 0)]
        b = sub[min(j_best + 1, len(sub) - 1)]
        if b > a:
            arg, val = _golden(rate, a, b, 1e-14 * b)
            if val < best_rate:
                best_age, best_rate = arg, val
    chosen = best_age if finite else math.inf
    capped = False
    if cap is not None and chosen > cap:
        chosen = cap
        capped = True
    if math.isinf(chosen) and p == 0.0:
        raise ValueError(
            "no finite age minimizes the rate for p = 0: it falls towards the "
            "undetected cost rate"
        )
    final = rate(chosen)
    fail = 1.0 if math.isinf(chosen) else -math.expm1(-((chosen / scale) ** shape))
    at_check = False
    if not math.isinf(chosen):
        ratio = chosen / tau
        at_check = abs(ratio - round(ratio)) < 1e-9 * max(1.0, ratio)
    return OptimalImperfectCheckedAge(
        age=chosen,
        cost_rate=final,
        failure_probability=fail,
        run_to_detection_rate=rtf,
        finite_minimum=finite,
        at_check=at_check,
        capped=capped,
    )


@_equation("EQ-MEAS-TRC-073")
@_scientific_method(
    "uncertis.simulate_imperfect_checked_replacement",
    operation="measurement.traceability.imperfect_check_policy_simulation",
)
def simulate_imperfect_checked_replacement(
    age: float,
    interval: float,
    detection_probability: float,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    n_cycles: int,
    seed: int,
) -> ReplacementSimulation:
    """Simulate the renewal process of replacement with imperfect checks.

    Each cycle draws a Weibull time to failure ``X`` by inversion. If
    ``X > T`` the cycle ends at ``T`` with the preventive downtime. Otherwise
    each check after the failure that is not after ``T`` finds it with a
    Bernoulli draw of probability ``p``; the cycle ends at the first check
    that finds it (detected downtime) or, if none does, at ``T`` (preventive
    downtime).

    Args:
        age: Replacement age, positive and finite.
        interval: Time between checks, positive.
        detection_probability: Probability that a check finds a failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        n_cycles: Number of cycles, at least 2.
        seed: Seed of the random source.

    Returns:
        The simulated cost rate with a delta-method standard error.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-073] (a check, never an expected value).

    """
    t = _positive(age, "age")
    tau = _positive(interval, "interval")
    p = _probability(detection_probability, "detection_probability")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if n_cycles < 2:
        raise ValueError("n_cycles must be at least 2")
    rng = random.Random(seed)
    m = math.floor(t / tau)
    sum_c = sum_l = sum_cc = sum_ll = sum_cl = 0.0
    fails = 0
    for _ in range(n_cycles):
        x = scale * (-math.log(1.0 - rng.random())) ** (1.0 / shape)
        end = t
        found = False
        if x <= m * tau:
            for j in range(max(math.ceil(x / tau), 1), m + 1):
                if rng.random() < p:
                    end = j * tau
                    found = True
                    break
        down = costs.downtime_detected if found else costs.downtime_preventive
        c = costs.replacement_cost + costs.downtime_cost_rate * down
        if x <= t:
            c += costs.failure_cost + costs.undetected_cost_rate * (end - x)
            fails += 1
        length = end + down
        sum_c += c
        sum_l += length
        sum_cc += c * c
        sum_ll += length * length
        sum_cl += c * length
    n = float(n_cycles)
    mc, ml = sum_c / n, sum_l / n
    rate = mc / ml
    var_c = (sum_cc / n - mc * mc) * n / (n - 1.0)
    var_l = (sum_ll / n - ml * ml) * n / (n - 1.0)
    cov = (sum_cl / n - mc * ml) * n / (n - 1.0)
    var_rate = (var_c - 2.0 * rate * cov + rate * rate * var_l) / (n * ml * ml)
    return ReplacementSimulation(
        cost_rate=rate,
        standard_error=math.sqrt(max(var_rate, 0.0)),
        failure_fraction=fails / n,
        n_cycles=n_cycles,
    )
