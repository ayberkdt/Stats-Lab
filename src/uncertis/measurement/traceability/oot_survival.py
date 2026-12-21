"""Survival model of time to out-of-tolerance and a cost-based interval.

A calibration record says either that the instrument was found out of
tolerance at an as-found check ``t`` after its last adjustment (an event) or
that it was still in tolerance when it was recalibrated at ``t`` (a right
censored time). This module models the time ``X`` to out-of-tolerance as
Weibull and plans the recalibration interval from it:

- :func:`fit_weibull_oot` is the maximum-likelihood fit with right-censored
  records, from the profile score equation of the shape
  [EQ-MEAS-TRC-022]; :func:`fit_exponential_oot` is the closed form of the
  shape-one case.
- :func:`weibull_interval` is the interval that keeps the in-tolerance
  probability ``S(T) = exp(-(T / eta)^beta)`` at or above a target, with an
  optional lower confidence limit from the delta method
  [EQ-MEAS-TRC-023].
- :func:`cost_optimal_interval` minimizes the long-run cost per unit time of
  a stated cost model exactly [EQ-MEAS-TRC-024].

The cost model is the renewal-reward one: every recalibration returns the
instrument to the state after adjustment, so the calibrations are the
renewal points a time ``T`` apart; a calibration costs ``c_cal``; an
instrument that has gone out of tolerance at ``X < T`` is used out of
tolerance until the next calibration, which costs ``c_oot`` per unit time.
The cost rate is ``C(T) = (c_cal + c_oot E[(T - X)^+]) / T``.

Assumptions:
    Independent instruments, one Weibull law for all of them, an out of
    tolerance state that is only discovered at a calibration (so an event
    time is the as-found check time and is itself a right bound of the
    true time, see the pitfalls), no cost of an in-tolerance state beyond
    the calibration, and calibrations that restore the as-adjusted state.

Common pitfalls:
    - A record found out of tolerance at ``t`` says that the crossing
      happened some time in ``(t_prev, t]``; treating ``t`` as the crossing
      time tends to shift the fitted law to the right, so the interval is
      too long. The fit here takes the times as exact and does not model
      that interval.
    - Without a finite mean time ``c_cal < c_oot E[X]`` the cost rate keeps
      falling as the interval grows and there is no finite minimizer; the
      result then says so and returns the policy maximum if one is given.
    - An interval is a recommendation for a person to review. It never
      exceeds the policy maximum given.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [REF-ILAC-G24-2022],
    [EQ-MEAS-TRC-003], [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-023],
    [EQ-MEAS-TRC-024].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import Gamma

__all__ = [
    "CostModel",
    "CostOptimalInterval",
    "ExponentialOotFit",
    "OotRecord",
    "WeibullIntervalRecommendation",
    "WeibullOotFit",
    "cost_optimal_interval",
    "fit_exponential_oot",
    "fit_weibull_oot",
    "weibull_cost_rate",
    "weibull_interval",
    "weibull_loglikelihood",
]


@_equation("EQ-MEAS-TRC-022")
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
        [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@dataclass(frozen=True)
class OotRecord:
    """One calibration record of an instrument.

    Args:
        time: Time since the last adjustment, positive.
        out_of_tolerance: ``True`` when the instrument was found out of
            tolerance at ``time`` (an event), ``False`` when it was still in
            tolerance (right censored).

    Raises:
        ValueError: If the time is not finite and positive.

    References:
        [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

    """

    time: float
    out_of_tolerance: bool

    @_equation("EQ-MEAS-TRC-022")
    def __post_init__(self) -> None:
        """Validate the time.

        Raises:
            ValueError: If the time is not finite and positive.

        References:
            [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

        """
        object.__setattr__(self, "time", _positive(self.time, "time"))


@_equation("EQ-MEAS-TRC-022")
def _split(
    records: Sequence[OotRecord],
) -> tuple[list[float], list[bool]]:
    """Return log times and event flags of the records.

    Args:
        records: Calibration records.

    Returns:
        The natural logs of the times and the event indicators.

    Raises:
        ValueError: If there are no records.

    References:
        [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    return (
        [math.log(r.time) for r in records],
        [bool(r.out_of_tolerance) for r in records],
    )


@_equation("EQ-MEAS-TRC-022")
def _loglik(
    logs: Sequence[float], events: Sequence[bool], mu: float, beta: float
) -> float:
    """Return the Weibull log-likelihood in ``(log eta, beta)``.

    Args:
        logs: Log times.
        events: Event flags.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        ``sum_ev [log beta - mu + (beta - 1)(l - mu)] - sum_all exp(beta (l - mu))``.

    References:
        [EQ-MEAS-TRC-022].

    """
    total = 0.0
    for lg, ev in zip(logs, events, strict=True):
        w = lg - mu
        total -= math.exp(beta * w)
        if ev:
            total += math.log(beta) - mu + (beta - 1.0) * w
    return total


@_equation("EQ-MEAS-TRC-022")
@_scientific_method(
    "uncertis.weibull_loglikelihood",
    operation="stats.inference.right_censored_loglikelihood",
)
def weibull_loglikelihood(
    records: Sequence[OotRecord], eta: float, beta: float
) -> float:
    """Return the Weibull log-likelihood of right-censored records.

    Args:
        records: Calibration records.
        eta: Positive scale.
        beta: Positive shape.

    Returns:
        ``sum_events [log f(t)] + sum_censored [log S(t)]`` with
        ``f(t) = (beta / eta)(t / eta)^(beta - 1) exp(-(t / eta)^beta)``.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-TRC-022].

    """
    logs, events = _split(records)
    return _loglik(
        logs, events, math.log(_positive(eta, "eta")), _positive(beta, "beta")
    )


@dataclass(frozen=True)
class WeibullOotFit:
    """Maximum-likelihood Weibull fit of the time to out-of-tolerance.

    Args:
        eta: Scale (the 63.2 % life).
        beta: Shape (above one the hazard rises with time since adjustment).
        loglik: Log-likelihood at the maximum.
        covariance: Inverse observed information in ``(log eta, log beta)``,
            or ``None`` when it is not positive definite.
        n_events: Records found out of tolerance.
        n_censored: Records still in tolerance.
        converged: Whether the root search of the shape converged.

    References:
        [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    loglik: float
    covariance: tuple[tuple[float, float], tuple[float, float]] | None
    n_events: int
    n_censored: int
    converged: bool

    @_equation("EQ-MEAS-TRC-022")
    def survival(self, time: float) -> float:
        """Return the in-tolerance probability ``S(t) = exp(-(t/eta)^beta)``.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            The probability of still being in tolerance at ``time``.

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-022].

        """
        t = require_finite_real(time, name="time")
        if t < 0.0:
            raise ValueError("time must be non-negative")
        return math.exp(-((t / self.eta) ** self.beta))

    @_equation("EQ-MEAS-TRC-022")
    def mean_time(self) -> float:
        """Return the mean time to out-of-tolerance ``eta Gamma(1 + 1/beta)``.

        Returns:
            The mean of the fitted law.

        References:
            [EQ-MEAS-TRC-022]. The Weibull mean.

        """
        return self.eta * math.gamma(1.0 + 1.0 / self.beta)


@_equation("EQ-MEAS-TRC-022")
def _information(
    logs: Sequence[float], events: Sequence[bool], mu: float, beta: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the observed information in ``(log eta, log beta)``.

    Args:
        logs: Log times.
        events: Event flags.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        Minus the Hessian of the log-likelihood, from the closed forms
        ``H_mm = -beta^2 sum u``, ``H_mr = beta (sum u - d) + beta^2 sum u w``
        and ``H_rr = beta sum_ev w - beta sum u w (1 + beta w)`` with
        ``w = log t - mu``, ``u = exp(beta w)``.

    References:
        [EQ-MEAS-TRC-022].

    """
    d = sum(1 for e in events if e)
    su = suw = 0.0
    sw_ev = 0.0
    srr = 0.0
    for lg, ev in zip(logs, events, strict=True):
        w = lg - mu
        u = math.exp(beta * w)
        su += u
        suw += u * w
        srr += beta * u * w * (1.0 + beta * w)
        if ev:
            sw_ev += w
    h_mm = -beta * beta * su
    h_mr = beta * (su - d) + beta * beta * suw
    h_rr = beta * sw_ev - srr
    return ((-h_mm, -h_mr), (-h_mr, -h_rr))


@_equation("EQ-MEAS-TRC-022")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_weibull_oot", operation="stats.estimation.weibull_right_censored_fit"
)
def fit_weibull_oot(records: Sequence[OotRecord]) -> WeibullOotFit:
    """Fit a Weibull law to the time to out-of-tolerance by maximum likelihood.

    For a shape ``beta`` the maximizing scale is
    ``eta^beta = sum_all t^beta / d`` (``d`` events), and the shape solves
    the profile score equation
    ``1/beta + mean_events(log t) - sum t^beta log t / sum t^beta = 0``, whose
    left side is strictly decreasing, so the root is unique when it exists.

    Args:
        records: Records with at least two events at different times and at
            least one time larger than the mean log time of the events.

    Returns:
        The fit; ``covariance`` is the inverse observed information in
        ``(log eta, log beta)``.

    Raises:
        ValueError: If the records have fewer than two events, all events
            share the largest time, or no root exists.

    References:
        [EQ-MEAS-TRC-022]; right-censored likelihood as in
        [REF-KLEIN-MOESCHBERGER-2003] (not re-read, equations derived here).

    """
    logs, events = _split(records)
    d = sum(1 for e in events if e)
    if d < 2:
        raise ValueError("at least two out-of-tolerance events are required")
    lmax = max(logs)
    mean_ev = sum(lg for lg, e in zip(logs, events, strict=True) if e) / d
    spread = lmax - min(logs)
    if spread <= 0.0 or mean_ev >= lmax - 1e-12 * (1.0 + abs(lmax)):
        raise ValueError(
            "the shape is not identified: the events are at the largest time"
        )

    def score(beta: float) -> float:
        """Return the profile score of the shape.

        Args:
            beta: Positive shape.

        Returns:
            ``1/beta + mean_events(log t) - sum t^beta log t / sum t^beta``.

        References:
            [EQ-MEAS-TRC-022].

        """
        num = den = 0.0
        for lg in logs:
            e = math.exp(beta * (lg - lmax))
            num += e * lg
            den += e
        return 1.0 / beta + mean_ev - num / den

    lower = 0.5 / (spread + 1.0)
    upper = 2.0 * lower
    while score(upper) > 0.0:
        upper *= 2.0
        if upper > 1e8:
            raise ValueError("no finite shape solves the score equation")
    root = brent_root(score, lower, upper, tolerance=1e-14)
    beta = root.root
    den = sum(math.exp(beta * (lg - lmax)) for lg in logs)
    mu = lmax + math.log(den / d) / beta
    info = _information(logs, events, mu, beta)
    det = info[0][0] * info[1][1] - info[0][1] * info[1][0]
    cov = None
    if det > 0.0 and info[0][0] > 0.0:
        cov = (
            (info[1][1] / det, -info[0][1] / det),
            (-info[1][0] / det, info[0][0] / det),
        )
    return WeibullOotFit(
        eta=math.exp(mu),
        beta=beta,
        loglik=_loglik(logs, events, mu, beta),
        covariance=cov,
        n_events=d,
        n_censored=len(events) - d,
        converged=root.converged,
    )


@dataclass(frozen=True)
class ExponentialOotFit:
    """Maximum-likelihood exponential fit of the time to out-of-tolerance.

    Args:
        eta: Mean time to out-of-tolerance, total time on test over events.
        se_eta: Standard error ``eta / sqrt(d)``.
        loglik: Log-likelihood ``-d log eta - d``.
        n_events: Number of events.
        total_time: Total time on test of all records.

    References:
        [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

    """

    eta: float
    se_eta: float
    loglik: float
    n_events: int
    total_time: float


@_equation("EQ-MEAS-TRC-022")
@_scientific_method(
    "uncertis.fit_exponential_oot",
    operation="measurement.traceability.exponential_time_fit",
)
def fit_exponential_oot(records: Sequence[OotRecord]) -> ExponentialOotFit:
    """Fit the shape-one Weibull (exponential) law in closed form.

    Args:
        records: Records with at least one event.

    Returns:
        ``eta = (sum_all t) / d`` and ``se = eta / sqrt(d)``.

    Raises:
        ValueError: If there is no event.

    References:
        [EQ-MEAS-TRC-022]; the closed form is the ``beta = 1`` case of the
        profile equation, derived here.

    """
    _split(records)
    d = sum(1 for r in records if r.out_of_tolerance)
    if d < 1:
        raise ValueError("at least one out-of-tolerance event is required")
    total = sum(r.time for r in records)
    eta = total / d
    return ExponentialOotFit(
        eta=eta,
        se_eta=eta / math.sqrt(d),
        loglik=-d * math.log(eta) - d,
        n_events=d,
        total_time=total,
    )


@dataclass(frozen=True)
class WeibullIntervalRecommendation:
    """Interval that keeps the in-tolerance probability above a target.

    Args:
        interval: The recommended interval (lower confidence limit when a
            confidence was asked for, never above ``max_interval``).
        point_interval: Plug-in solution of ``S(T) = target``.
        lower_limit: Lower confidence limit of the same, or ``None``.
        confidence: Confidence of the one-sided limit, or ``None``.
        target: The required in-tolerance probability.
        capped: Whether the policy maximum reduced the interval.

    References:
        [EQ-MEAS-TRC-023]. No mathematical equation is evaluated.

    """

    interval: float
    point_interval: float
    lower_limit: float | None
    confidence: float | None
    target: float
    capped: bool


@_equation("EQ-MEAS-TRC-003")
@_equation("EQ-MEAS-TRC-023")
@_scientific_method(
    "uncertis.weibull_interval",
    operation="measurement.traceability.recalibration_interval_recommendation",
)
def weibull_interval(
    fit: WeibullOotFit,
    target: float,
    *,
    confidence: float | None = None,
    max_interval: float | None = None,
) -> WeibullIntervalRecommendation:
    """Return the longest interval with in-tolerance probability at least ``target``.

    The plug-in value is ``T = eta (-log target)^(1/beta)``. With a
    ``confidence`` the recommended interval is the lower one-sided limit
    ``exp(log T - z se)``, where ``se`` comes from the delta method on
    ``log T = log eta + (1/beta) log(-log target)`` with the gradient
    ``(1, -(1/beta) log(-log target))`` in ``(log eta, log beta)``.

    Args:
        fit: A Weibull fit.
        target: Required in-tolerance probability in ``(0, 1)``.
        confidence: One-sided confidence in ``(0, 1)`` or ``None``.
        max_interval: Policy maximum, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is invalid or the fit has no covariance
            when a confidence is requested.

    References:
        [EQ-MEAS-TRC-023]; the maximum is applied as in [EQ-MEAS-TRC-003].

    """
    p = require_finite_real(target, name="target")
    if not 0.0 < p < 1.0:
        raise ValueError("target must lie strictly between 0 and 1")
    cap = None if max_interval is None else _positive(max_interval, "max_interval")
    point = fit.eta * (-math.log(p)) ** (1.0 / fit.beta)
    lower: float | None = None
    conf: float | None = None
    chosen = point
    if confidence is not None:
        conf = require_finite_real(confidence, name="confidence")
        if not 0.0 < conf < 1.0:
            raise ValueError("confidence must lie strictly between 0 and 1")
        if fit.covariance is None:
            raise ValueError("the fit has no covariance")
        g = (1.0, -math.log(-math.log(p)) / fit.beta)
        var = sum(
            g[i] * fit.covariance[i][j] * g[j] for i in range(2) for j in range(2)
        )
        z = NormalDist().inv_cdf(conf)
        lower = math.exp(math.log(point) - z * math.sqrt(max(var, 0.0)))
        chosen = lower
    capped = cap is not None and chosen > cap
    if capped and cap is not None:
        chosen = cap
    return WeibullIntervalRecommendation(
        interval=chosen,
        point_interval=point,
        lower_limit=lower,
        confidence=conf,
        target=p,
        capped=capped,
    )


@dataclass(frozen=True)
class CostModel:
    """Cost model of a recalibration plan.

    Args:
        calibration_cost: Cost ``c_cal`` of one calibration (including
            downtime), positive.
        oot_cost_rate: Cost ``c_oot`` per unit time of using an instrument
            that is out of tolerance, positive.

    Raises:
        ValueError: If a cost is not finite and positive.

    References:
        [EQ-MEAS-TRC-024]. No mathematical equation is evaluated.

    """

    calibration_cost: float
    oot_cost_rate: float

    @_equation("EQ-MEAS-TRC-024")
    def __post_init__(self) -> None:
        """Validate the costs.

        Raises:
            ValueError: If a cost is not finite and positive.

        References:
            [EQ-MEAS-TRC-024]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self,
            "calibration_cost",
            _positive(self.calibration_cost, "calibration_cost"),
        )
        object.__setattr__(
            self, "oot_cost_rate", _positive(self.oot_cost_rate, "oot_cost_rate")
        )


@_equation("EQ-MEAS-TRC-024")
@_scientific_method(
    "uncertis.weibull_cost_rate",
    operation="measurement.traceability.recalibration_cost_rate",
)
def weibull_cost_rate(
    interval: float, eta: float, beta: float, cost: CostModel
) -> float:
    """Return the long-run cost per unit time of a fixed interval.

    ``C(T) = (c_cal + c_oot (T - E[min(X, T)])) / T`` with
    ``E[min(X, T)] = eta Gamma(1 + 1/beta) P(1/beta, (T/eta)^beta)``, where
    ``P`` is the regularized lower incomplete gamma function.

    Args:
        interval: Interval ``T``, positive.
        eta: Weibull scale.
        beta: Weibull shape.
        cost: The cost model.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is not positive.

    References:
        [EQ-MEAS-TRC-024].

    """
    t = _positive(interval, "interval")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    x = (t / scale) ** shape
    mean_min = scale * math.gamma(1.0 + 1.0 / shape) * Gamma(1.0 / shape).cdf(x)
    return (cost.calibration_cost + cost.oot_cost_rate * (t - mean_min)) / t


@dataclass(frozen=True)
class CostOptimalInterval:
    """Interval that minimizes the long-run cost rate.

    Args:
        interval: Recommended interval (``inf`` when there is no finite
            minimizer and no maximum was given).
        cost_rate: Cost per unit time at ``interval`` (the limit ``c_oot``
            when the interval is infinite).
        oot_probability: Probability ``F(T)`` that the instrument has gone
            out of tolerance within one interval.
        unconstrained: The stationary point ``T*``, or ``inf`` when there is
            none.
        finite_minimum: Whether ``c_cal < c_oot E[X]`` so that ``T*`` exists.
        capped: Whether the policy maximum replaced ``T*``.

    References:
        [EQ-MEAS-TRC-024]. No mathematical equation is evaluated.

    """

    interval: float
    cost_rate: float
    oot_probability: float
    unconstrained: float
    finite_minimum: bool
    capped: bool


@_equation("EQ-MEAS-TRC-003")
@_equation("EQ-MEAS-TRC-024")
@_scientific_method(
    "uncertis.cost_optimal_interval",
    operation="engineering.maintenance.inspection_interval_optimum",
)
def cost_optimal_interval(
    eta: float,
    beta: float,
    cost: CostModel,
    *,
    max_interval: float | None = None,
) -> CostOptimalInterval:
    """Minimize ``C(T)`` exactly for a Weibull (``beta = 1``: exponential) law.

    ``T^2 C'(T) = c_oot E[X; X <= T] - c_cal`` with
    ``E[X; X <= T] = eta Gamma(1 + 1/beta) P(1 + 1/beta, (T/eta)^beta)``
    increasing in ``T``, so ``C`` falls and then rises and the unique
    minimizer solves ``P(1 + 1/beta, (T/eta)^beta) = q`` with
    ``q = c_cal / (c_oot eta Gamma(1 + 1/beta))``, that is
    ``T* = eta Q(q)^(1/beta)`` with ``Q`` the quantile of a unit-rate gamma
    law of shape ``1 + 1/beta``. If ``q >= 1`` the cost rate decreases for
    every ``T`` and there is no finite minimizer. The minimum cost rate is
    ``c_oot F(T*)``.

    Args:
        eta: Weibull scale.
        beta: Weibull shape.
        cost: The cost model.
        max_interval: Policy maximum, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is not positive.

    References:
        [EQ-MEAS-TRC-024] (derived here); the maximum is applied as in
        [EQ-MEAS-TRC-003].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    cap = None if max_interval is None else _positive(max_interval, "max_interval")
    mean = scale * math.gamma(1.0 + 1.0 / shape)
    q = cost.calibration_cost / (cost.oot_cost_rate * mean)
    finite = q < 1.0
    t_star = math.inf
    if finite:
        t_star = scale * Gamma(1.0 + 1.0 / shape).quantile(q) ** (1.0 / shape)
    chosen = t_star
    capped = False
    if cap is not None and chosen > cap:
        chosen = cap
        capped = True
    if math.isinf(chosen):
        return CostOptimalInterval(
            interval=math.inf,
            cost_rate=cost.oot_cost_rate,
            oot_probability=1.0,
            unconstrained=t_star,
            finite_minimum=finite,
            capped=capped,
        )
    f_value = 1.0 - math.exp(-((chosen / scale) ** shape))
    return CostOptimalInterval(
        interval=chosen,
        cost_rate=weibull_cost_rate(chosen, scale, shape, cost),
        oot_probability=f_value,
        unconstrained=t_star,
        finite_minimum=finite,
        capped=capped,
    )
