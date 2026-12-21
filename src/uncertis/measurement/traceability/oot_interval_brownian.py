"""Interval-censored out-of-tolerance times and a Brownian drift of the error.

Two models for the planning of a recalibration interval that
:mod:`uncertis.measurement.traceability.oot_survival` and
:mod:`uncertis.measurement.traceability.drift_nonlinear` do not cover.

An out-of-tolerance state is only discovered at a check, so a record says
that the crossing lies in ``(L, R]`` between two checks (or after the last
check, ``R = inf``). Written as a Weibull model of the time ``X`` to
out-of-tolerance:

- :class:`IntervalOotRecord` and :func:`interval_record_from_checks` turn
  the outcomes of the checks of one instrument into such a record;
- :func:`fit_interval_weibull` is the maximum-likelihood fit with the
  likelihood ``S(L) - S(R)`` per interval, ``f(t)`` per exact time and
  ``S(L)`` per right-censored record [EQ-MEAS-TRC-030]; when the intervals
  shrink to points it tends to the fit of
  :func:`uncertis.measurement.traceability.oot_survival.fit_weibull_oot`.

The error of an instrument is also modelled as a Brownian motion with drift,
``e(t) = e(0) + mu t + sigma W(t)``, read at calibrations:

- :func:`fit_brownian_drift` is the maximum-likelihood estimate of the drift
  rate and the diffusion from the increments of calibration histories
  [EQ-MEAS-TRC-031];
- :func:`brownian_stay_probability` is the probability that the error has
  stayed inside two tolerance limits up to a time, from the first-passage law
  of a Brownian motion with drift through two barriers [EQ-MEAS-TRC-032];
- :func:`brownian_interval` is the longest interval that keeps this
  probability at or above a target, with an optional lower confidence limit
  from the delta method [EQ-MEAS-TRC-033].

Assumptions:
    Independent instruments; for the Weibull model one law for all of them
    and checks that do not depend on the unobserved crossing time; for the
    Brownian model errors that are read without measurement noise, one
    constant drift rate and diffusion, increments that are independent
    Gaussian variables, and a tolerance that is a fixed pair of limits on the
    error.

Common pitfalls:
    - Treating the check time at which an instrument was found out of
      tolerance as the crossing time makes the fitted law too long; the
      interval record keeps the whole interval ``(L, R]``. Records with
      ``L = 0`` (out of tolerance at the first check) are left-censored and
      carry little information about the shape.
    - The Brownian model conditions on the first reading of a history and
      uses only its increments; a reading with noise adds a negative
      correlation between increments that is not modelled here, so the
      diffusion is then too large and the stay probability too small.
    - The stay probability is the probability that the error has not left
      the band at any time, not only at the checks; between checks it can
      leave and return, which is why it is lower than the probability of
      being inside at one time.
    - The confidence limits are asymptotic (delta method on maximum
      likelihood estimates) and slightly anti-conservative for small samples.
    - An interval is a recommendation for a person to review. It never
      exceeds the policy maximum given.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [REF-ILAC-G24-2022],
    [EQ-MEAS-TRC-003], [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-023],
    [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-031], [EQ-MEAS-TRC-032],
    [EQ-MEAS-TRC-033].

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
from uncertis.measurement.traceability.drift_nonlinear import DriftHistory
from uncertis.measurement.traceability.oot_survival import (
    OotRecord,
    WeibullOotFit,
    fit_weibull_oot,
)
from uncertis.numerics.optimize import brent_root

__all__ = [
    "BrownianDriftFit",
    "BrownianIntervalRecommendation",
    "IntervalOotRecord",
    "IntervalWeibullFit",
    "brownian_interval",
    "brownian_loglikelihood",
    "brownian_stay_probability",
    "fit_brownian_drift",
    "fit_interval_weibull",
    "interval_record_from_checks",
    "interval_weibull_loglikelihood",
]


@_equation("EQ-MEAS-TRC-030")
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
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-TRC-033")
def _unit(value: float, name: str) -> float:
    """Validate a number strictly between 0 and 1.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not strictly inside ``(0, 1)``.

    References:
        [EQ-MEAS-TRC-033]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if not 0.0 < x < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return x


# ------------------------------------------------- interval-censored Weibull


@dataclass(frozen=True)
class IntervalOotRecord:
    """Record of one instrument: the crossing lies in ``(lower, upper]``.

    Args:
        lower: Last check at which the instrument was in tolerance (``0``
            when it was out of tolerance at the first check), non-negative.
        upper: Check at which it was found out of tolerance, ``inf`` when it
            was still in tolerance at ``lower`` (right censored), or equal to
            ``lower`` for an exactly known crossing time.

    Raises:
        ValueError: If the bounds are not ordered, ``lower`` is negative or
            not finite, or the record carries no information
            (``lower = 0`` and ``upper = inf``), or ``lower = upper = 0``.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """

    lower: float
    upper: float

    @_equation("EQ-MEAS-TRC-030")
    def __post_init__(self) -> None:
        """Validate the bounds.

        Raises:
            ValueError: If the bounds are invalid.

        References:
            [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(self.lower, name="lower")
        hi = float(self.upper)
        if math.isnan(hi):
            raise ValueError("upper must not be NaN")
        if lo < 0.0:
            raise ValueError("lower must be non-negative")
        if hi < lo:
            raise ValueError("upper must not be smaller than lower")
        if hi == lo and lo == 0.0:
            raise ValueError("an exact time must be positive")
        if lo == 0.0 and math.isinf(hi):
            raise ValueError("a record with bounds (0, inf) carries no information")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)


@_equation("EQ-MEAS-TRC-030")
@_scientific_method(
    "uncertis.interval_record_from_checks",
    operation="measurement.traceability.check_record_interval",
)
def interval_record_from_checks(
    check_times: Sequence[float], out_of_tolerance: Sequence[bool]
) -> IntervalOotRecord:
    """Return the interval record of one instrument from its checks.

    The checks are made at increasing times since the last adjustment. The
    crossing lies after the last check that found the instrument in tolerance
    and at or before the first check that found it out of tolerance; checks
    after the first out-of-tolerance finding are ignored (the instrument is
    adjusted then).

    Args:
        check_times: Strictly increasing positive check times.
        out_of_tolerance: One flag per check, ``True`` when found out of
            tolerance.

    Returns:
        ``(t_{k-1}, t_k]`` for the first out-of-tolerance check ``k`` (with
        ``t_0 = 0``), or ``(t_last, inf)`` when every check was in tolerance.

    Raises:
        ValueError: If the sequences are empty or of different lengths, or
            the times are not positive and strictly increasing.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    times = [_positive(t, "check time") for t in check_times]
    flags = [bool(f) for f in out_of_tolerance]
    if not times or len(times) != len(flags):
        raise ValueError("check_times and out_of_tolerance must match and be non-empty")
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("check times must be strictly increasing")
    previous = 0.0
    for t, flag in zip(times, flags, strict=True):
        if flag:
            return IntervalOotRecord(previous, t)
        previous = t
    return IntervalOotRecord(previous, math.inf)


@_equation("EQ-MEAS-TRC-030")
def _group(
    records: Sequence[IntervalOotRecord],
) -> list[tuple[float, float, float, float, int]]:
    """Group identical records and return their log bounds with counts.

    Args:
        records: Interval records.

    Returns:
        Tuples ``(lower, upper, log lower, log upper, count)``; ``log lower``
        is ``-inf`` for a lower bound of zero and ``log upper`` is ``inf``
        for a right-censored record.

    Raises:
        ValueError: If there are no records.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    counts: dict[tuple[float, float], int] = {}
    for r in records:
        key = (r.lower, r.upper)
        counts[key] = counts.get(key, 0) + 1
    out = []
    for (lo, hi), n in sorted(counts.items()):
        out.append(
            (
                lo,
                hi,
                math.log(lo) if lo > 0.0 else -math.inf,
                math.log(hi) if not math.isinf(hi) else math.inf,
                n,
            )
        )
    return out


@_equation("EQ-MEAS-TRC-030")
def _term(
    lo: float,
    hi: float,
    log_lo: float,
    log_hi: float,
    mu: float,
    beta: float,
) -> tuple[float, float, float]:
    """Return the log-likelihood of one record and its scores.

    Args:
        lo: Lower bound.
        hi: Upper bound.
        log_lo: Natural log of the lower bound (``-inf`` for zero).
        log_hi: Natural log of the upper bound (``inf`` for infinity).
        mu: ``log eta``.
        beta: Shape.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho)`` with ``rho = log beta``. For
        an exact time ``ell = rho - mu + (beta - 1) w - u``; for a
        right-censored record ``ell = -u``; for an interval
        ``ell = -a_L + log(1 - exp(-D))`` with ``a = exp(beta (log t - mu))``
        and ``D = a_R - a_L``; the scores are derived here and the interval
        scores use ``expm1`` so that they stay accurate when the interval is
        short.

    References:
        [EQ-MEAS-TRC-030].

    """
    big = 700.0
    if lo == hi:
        w = log_hi - mu
        u = math.exp(min(beta * w, big))
        rho = math.log(beta)
        ell = rho - mu + (beta - 1.0) * w - u
        return ell, beta * (u - 1.0), 1.0 + beta * w - beta * w * u
    w_l = log_lo - mu if lo > 0.0 else 0.0
    a_l = math.exp(min(beta * w_l, big)) if lo > 0.0 else 0.0
    if math.isinf(hi):
        return -a_l, beta * a_l, -beta * w_l * a_l
    w_r = log_hi - mu
    a_r = math.exp(min(beta * w_r, big))
    delta = a_r - a_l
    if lo > 0.0:
        delta = a_l * math.expm1(beta * (log_hi - log_lo))
    if delta <= 0.0:
        return -math.inf, 0.0, 0.0
    log_mass = math.log(-math.expm1(-delta)) if delta < 700.0 else 0.0
    ell = -a_l + log_mass
    d_mu = beta * (a_l - delta / math.expm1(min(delta, big)))
    d_rho = -beta * (
        w_r * a_r + (w_l * a_l - w_r * a_r) / (-math.expm1(-min(delta, big)))
    )
    return ell, d_mu, d_rho


@_equation("EQ-MEAS-TRC-030")
def _loglik_grad(
    groups: Sequence[tuple[float, float, float, float, int]],
    mu: float,
    beta: float,
) -> tuple[float, float, float]:
    """Return the log-likelihood and its scores in ``(log eta, log beta)``.

    Args:
        groups: Grouped records from :func:`_group`.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho)`` summed with the counts.

    References:
        [EQ-MEAS-TRC-030].

    """
    ell = g_mu = g_rho = 0.0
    for lo, hi, log_lo, log_hi, n in groups:
        a, b, c = _term(lo, hi, log_lo, log_hi, mu, beta)
        ell += n * a
        g_mu += n * b
        g_rho += n * c
    return ell, g_mu, g_rho


@_equation("EQ-MEAS-TRC-030")
@_scientific_method(
    "uncertis.interval_weibull_loglikelihood",
    operation="stats.inference.interval_censored_loglikelihood",
)
def interval_weibull_loglikelihood(
    records: Sequence[IntervalOotRecord], eta: float, beta: float
) -> float:
    """Return the Weibull log-likelihood of interval-censored records.

    Args:
        records: Interval records.
        eta: Positive scale.
        beta: Positive shape.

    Returns:
        ``sum log(S(L) - S(R))`` over intervals, ``sum log f(t)`` over exact
        times and ``sum log S(L)`` over right-censored records, with
        ``S(t) = exp(-(t / eta)^beta)``.

    Raises:
        ValueError: If a parameter is not positive or there are no records.

    References:
        [EQ-MEAS-TRC-030].

    """
    groups = _group(records)
    return _loglik_grad(
        groups, math.log(_positive(eta, "eta")), _positive(beta, "beta")
    )[0]


@dataclass(frozen=True)
class IntervalWeibullFit:
    """Maximum-likelihood Weibull fit of interval-censored records.

    Args:
        eta: Scale (the 63.2 % life).
        beta: Shape.
        loglik: Log-likelihood at the maximum.
        covariance: Inverse observed information in ``(log eta, log beta)``
            (second differences of the analytic scores), or ``None`` when it
            is not positive definite.
        n_exact: Records with an exactly known time.
        n_interval: Records with a finite interval ``(L, R]``.
        n_censored: Right-censored records.
        gradient_norm: Largest absolute score at the solution.
        converged: Whether the Newton iteration converged.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    loglik: float
    covariance: tuple[tuple[float, float], tuple[float, float]] | None
    n_exact: int
    n_interval: int
    n_censored: int
    gradient_norm: float
    converged: bool

    @_equation("EQ-MEAS-TRC-030")
    def survival(self, time: float) -> float:
        """Return the in-tolerance probability ``S(t) = exp(-(t/eta)^beta)``.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            The probability of still being in tolerance at ``time``.

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-030].

        """
        t = require_finite_real(time, name="time")
        if t < 0.0:
            raise ValueError("time must be non-negative")
        return math.exp(-((t / self.eta) ** self.beta))

    @_equation("EQ-MEAS-TRC-023")
    @_equation("EQ-MEAS-TRC-030")
    def to_oot_fit(self) -> WeibullOotFit:
        """Return the same law as a right-censored fit object.

        The returned object can be passed to
        :func:`uncertis.measurement.traceability.oot_survival.weibull_interval`. Its
        event count is the number of exact and interval records.

        Returns:
            A :class:`WeibullOotFit` with the same ``eta``, ``beta``,
            log-likelihood and covariance.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-023].

        """
        return WeibullOotFit(
            eta=self.eta,
            beta=self.beta,
            loglik=self.loglik,
            covariance=self.covariance,
            n_events=self.n_exact + self.n_interval,
            n_censored=self.n_censored,
            converged=self.converged,
        )


@_equation("EQ-MEAS-TRC-022")
@_equation("EQ-MEAS-TRC-030")
def _start(records: Sequence[IntervalOotRecord]) -> tuple[float, float]:
    """Return a starting point ``(log eta, beta)`` for the iteration.

    Args:
        records: Interval records.

    Returns:
        The right-censored fit that treats the middle of every interval as an
        exact time, or ``(log mean time, 1)`` when that fit does not exist.

    References:
        [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-030].

    """
    proxy = []
    for r in records:
        if math.isinf(r.upper):
            proxy.append(OotRecord(r.lower, False))
        else:
            proxy.append(OotRecord((r.lower + r.upper) / 2.0, True))
    try:
        fit = fit_weibull_oot(proxy)
        return math.log(fit.eta), fit.beta
    except ValueError:
        total = sum(p.time for p in proxy)
        events = max(1, sum(1 for p in proxy if p.out_of_tolerance))
        return math.log(total / events), 1.0


@_equation("EQ-MEAS-TRC-030")
def _hessian(
    groups: Sequence[tuple[float, float, float, float, int]],
    mu: float,
    rho: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the Hessian of the log-likelihood in ``(mu, rho)``.

    Args:
        groups: Grouped records.
        mu: ``log eta``.
        rho: ``log beta``.

    Returns:
        Central differences of the analytic scores with step ``1e-5``,
        symmetrized.

    References:
        [EQ-MEAS-TRC-030]. Numerical differentiation of the scores.

    """
    h = 1e-5
    mp = _loglik_grad(groups, mu + h, math.exp(rho))
    mm = _loglik_grad(groups, mu - h, math.exp(rho))
    rp = _loglik_grad(groups, mu, math.exp(rho + h))
    rm = _loglik_grad(groups, mu, math.exp(rho - h))
    h_mm = (mp[1] - mm[1]) / (2.0 * h)
    h_rr = (rp[2] - rm[2]) / (2.0 * h)
    h_mr = 0.5 * ((mp[2] - mm[2]) + (rp[1] - rm[1])) / (2.0 * h)
    return ((h_mm, h_mr), (h_mr, h_rr))


@_equation("EQ-MEAS-TRC-030")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_interval_weibull",
    operation="measurement.traceability.interval_censored_fit",
)
def fit_interval_weibull(records: Sequence[IntervalOotRecord]) -> IntervalWeibullFit:
    """Fit a Weibull law to interval-censored times to out-of-tolerance.

    The log-likelihood is ``sum log(S(L) - S(R))`` for intervals,
    ``sum log f(t)`` for exact times and ``sum log S(L)`` for right-censored
    records, maximized in ``(log eta, log beta)`` by a damped Newton
    iteration on the analytic scores (derived here) with the Hessian from
    central differences of the scores, started from the fit that takes the
    middle of every interval as the crossing time.

    Args:
        records: Interval records with at least one record of finite upper
            bound, and not all of them right-censored.

    Returns:
        The fit; ``covariance`` is the inverse observed information.

    Raises:
        ValueError: If there are no records or none has a finite upper bound.

    References:
        [EQ-MEAS-TRC-030]; the interval-censored likelihood is the standard
        one ([REF-KLEIN-MOESCHBERGER-2003], not re-read), the scores are
        derived here.

    """
    groups = _group(records)
    n_exact = sum(n for lo, hi, _, _, n in groups if lo == hi)
    n_cens = sum(n for _, hi, _, _, n in groups if math.isinf(hi))
    n_int = len(records) - n_exact - n_cens
    if n_exact + n_int < 1:
        raise ValueError("at least one record with a finite upper bound is required")
    mu, beta0 = _start(records)
    rho = math.log(beta0)
    ell, g_mu, g_rho = _loglik_grad(groups, mu, math.exp(rho))
    converged = False
    for _ in range(200):
        hess = _hessian(groups, mu, rho)
        det = hess[0][0] * hess[1][1] - hess[0][1] * hess[1][0]
        if hess[0][0] < 0.0 and det > 0.0:
            d_mu = -(hess[1][1] * g_mu - hess[0][1] * g_rho) / det
            d_rho = -(-hess[1][0] * g_mu + hess[0][0] * g_rho) / det
        else:
            scale = 0.1 / (1.0 + math.hypot(g_mu, g_rho))
            d_mu, d_rho = scale * g_mu, scale * g_rho
        step = 1.0
        accepted = False
        for _ in range(60):
            new = _loglik_grad(groups, mu + step * d_mu, math.exp(rho + step * d_rho))
            if math.isfinite(new[0]) and new[0] >= ell - 1e-13 * (1.0 + abs(ell)):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max(abs(g_mu), abs(g_rho)) < 1e-6
            break
        mu += step * d_mu
        rho += step * d_rho
        moved = max(abs(step * d_mu), abs(step * d_rho))
        ell, g_mu, g_rho = new
        if moved < 1e-13 * (1.0 + abs(mu) + abs(rho)):
            converged = True
            break
        if moved < 1e-10 and max(abs(g_mu), abs(g_rho)) < 1e-8:
            converged = True
            break
    hess = _hessian(groups, mu, rho)
    info = ((-hess[0][0], -hess[0][1]), (-hess[1][0], -hess[1][1]))
    det = info[0][0] * info[1][1] - info[0][1] * info[1][0]
    cov = None
    if det > 0.0 and info[0][0] > 0.0:
        cov = (
            (info[1][1] / det, -info[0][1] / det),
            (-info[1][0] / det, info[0][0] / det),
        )
    return IntervalWeibullFit(
        eta=math.exp(mu),
        beta=math.exp(rho),
        loglik=ell,
        covariance=cov,
        n_exact=n_exact,
        n_interval=n_int,
        n_censored=n_cens,
        gradient_norm=max(abs(g_mu), abs(g_rho)),
        converged=converged,
    )


# ------------------------------------------------------------- Brownian drift


@dataclass(frozen=True)
class BrownianDriftFit:
    """Maximum-likelihood Brownian drift and diffusion of an instrument error.

    Args:
        drift: Drift rate ``mu`` (error units per time unit): total change of
            the error over total time.
        sigma: Diffusion ``sigma`` (error units per square root of time),
            the square root of the maximum-likelihood variance rate.
        sigma2: Maximum-likelihood variance rate ``sigma^2`` (divisor ``N``).
        sigma2_unbiased: The same with divisor ``N - 1`` (unbiased).
        loglik: Log-likelihood at the maximum.
        n_increments: Number ``N`` of increments used.
        total_time: Total time ``T`` spanned by the increments.
        se_drift: Standard error ``sigma / sqrt(T)`` of the drift.
        covariance: Covariance of ``(drift, log sigma)``: the entries
            ``sigma2 / T`` and ``1 / (2 N)`` on the diagonal, zero off it.

    References:
        [EQ-MEAS-TRC-031]. No mathematical equation is evaluated.

    """

    drift: float
    sigma: float
    sigma2: float
    sigma2_unbiased: float
    loglik: float
    n_increments: int
    total_time: float
    se_drift: float
    covariance: tuple[tuple[float, float], tuple[float, float]]

    @_equation("EQ-MEAS-TRC-032")
    def stay_probability(
        self, time: float, lower: float, upper: float, start: float = 0.0
    ) -> float:
        """Return the probability that the error stays inside the band.

        Args:
            time: Non-negative time since the start.
            lower: Lower tolerance limit of the error (below ``start``).
            upper: Upper tolerance limit of the error (above ``start``).
            start: Error at time zero.

        Returns:
            The probability of no exit through ``lower`` or ``upper`` up to
            ``time`` under the fitted drift and diffusion.

        References:
            [EQ-MEAS-TRC-032].

        """
        return brownian_stay_probability(
            time, self.drift, self.sigma, lower, upper, start
        )


@_equation("EQ-MEAS-TRC-031")
def _increments(
    histories: Sequence[DriftHistory],
) -> list[tuple[float, float]]:
    """Return the increments ``(delta t, delta y)`` of all histories.

    Args:
        histories: Histories with at least two readings each.

    Returns:
        Consecutive differences of every history.

    Raises:
        ValueError: If there are no histories, a history has fewer than two
            readings or its times are not strictly increasing.

    References:
        [EQ-MEAS-TRC-031]. No mathematical equation is evaluated.

    """
    if not histories:
        raise ValueError("at least one history is required")
    out: list[tuple[float, float]] = []
    for h in histories:
        if len(h.times) < 2:
            raise ValueError("every history needs at least two readings")
        for k in range(1, len(h.times)):
            dt = h.times[k] - h.times[k - 1]
            if dt <= 0.0:
                raise ValueError("reading times must be strictly increasing")
            out.append((dt, h.deviations[k] - h.deviations[k - 1]))
    return out


@_equation("EQ-MEAS-TRC-031")
@_scientific_method(
    "uncertis.brownian_loglikelihood",
    operation="measurement.traceability.drift_likelihood",
)
def brownian_loglikelihood(
    histories: Sequence[DriftHistory], drift: float, sigma: float
) -> float:
    """Return the Brownian-drift log-likelihood of calibration histories.

    Args:
        histories: Histories, conditioned on their first readings.
        drift: Drift rate.
        sigma: Positive diffusion.

    Returns:
        ``-sum_k [log(2 pi sigma^2 dt_k) / 2 + (dy_k - mu dt_k)^2 /
        (2 sigma^2 dt_k)]`` over all increments.

    Raises:
        ValueError: If ``sigma`` is not positive or the histories are
            invalid.

    References:
        [EQ-MEAS-TRC-031].

    """
    mu = require_finite_real(drift, name="drift")
    s2 = _positive(sigma, "sigma") ** 2
    total = 0.0
    for dt, dy in _increments(histories):
        total -= 0.5 * math.log(2.0 * math.pi * s2 * dt)
        total -= (dy - mu * dt) ** 2 / (2.0 * s2 * dt)
    return total


@_equation("EQ-MEAS-TRC-031")
@_scientific_method(
    "uncertis.fit_brownian_drift", operation="measurement.traceability.drift_fit"
)
def fit_brownian_drift(histories: Sequence[DriftHistory]) -> BrownianDriftFit:
    """Fit a Brownian motion with drift to calibration histories.

    The increments ``dy_k`` over times ``dt_k`` are independent
    ``N(mu dt_k, sigma^2 dt_k)``. The maximum-likelihood estimates (derived
    here) are ``mu = sum dy / sum dt`` and
    ``sigma^2 = (1/N) sum (dy - mu dt)^2 / dt``.

    Args:
        histories: One or more histories (times since adjustment and
            readings of the error), each with at least two readings and
            strictly increasing times; all share one drift and diffusion.

    Returns:
        The fit. At least two increments are needed so that the variance
        rate is estimable.

    Raises:
        ValueError: If there are fewer than two increments in all or a
            history is invalid, or the variance estimate is zero.

    References:
        [EQ-MEAS-TRC-031] (derived here; the Gaussian independent-increment
        model is the definition of a Brownian motion with drift).

    """
    inc = _increments(histories)
    n = len(inc)
    if n < 2:
        raise ValueError("at least two increments are required")
    total_time = sum(dt for dt, _ in inc)
    mu = sum(dy for _, dy in inc) / total_time
    s2 = sum((dy - mu * dt) ** 2 / dt for dt, dy in inc) / n
    if s2 <= 0.0:
        raise ValueError("the increments have no scatter about a straight line")
    loglik = -0.5 * sum(math.log(2.0 * math.pi * s2 * dt) for dt, _ in inc) - 0.5 * n
    return BrownianDriftFit(
        drift=mu,
        sigma=math.sqrt(s2),
        sigma2=s2,
        sigma2_unbiased=s2 * n / (n - 1),
        loglik=loglik,
        n_increments=n,
        total_time=total_time,
        se_drift=math.sqrt(s2 / total_time),
        covariance=((s2 / total_time, 0.0), (0.0, 1.0 / (2.0 * n))),
    )


@_equation("EQ-MEAS-TRC-032")
def _log_ndtr(x: float) -> float:
    """Return ``log Phi(x)`` of the standard normal law.

    Args:
        x: Argument.

    Returns:
        The logarithm of the distribution function, from ``erfc`` for
        ``x > -30`` and from the asymptotic series of the Mills ratio below
        (relative error of the series about 1e-14 at ``x = -30``).

    References:
        [EQ-MEAS-TRC-032]. The normal distribution function.

    """
    if x > -30.0:
        return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))
    x2 = x * x
    series = 1.0
    term = 1.0
    for k in range(1, 8):
        term *= -(2 * k - 1) / x2
        series += term
    return -0.5 * x2 - math.log(-x) - 0.5 * math.log(2.0 * math.pi) + math.log(series)


@_equation("EQ-MEAS-TRC-032")
def _log_mass(a: float, b: float) -> float:
    """Return ``log(Phi(b) - Phi(a))`` for ``a < b`` without underflow.

    Args:
        a: Lower limit.
        b: Upper limit, larger than ``a``.

    Returns:
        The logarithm of the standard normal probability of ``(a, b]``.

    References:
        [EQ-MEAS-TRC-032]. The normal distribution function.

    """
    if a >= 0.0:
        a, b = -b, -a
    if b > 0.0:
        return math.log(
            0.5 * math.erfc(-b / math.sqrt(2.0)) - 0.5 * math.erfc(-a / math.sqrt(2.0))
        )
    log_b = _log_ndtr(b)
    ratio = math.exp(_log_ndtr(a) - log_b)
    return log_b + math.log1p(-ratio)


@_equation("EQ-MEAS-TRC-032")
def _stay_images(time: float, mu: float, sigma: float, x: float, w: float) -> float:
    """Return the stay probability by the image series.

    Args:
        time: Positive time.
        mu: Drift rate.
        sigma: Positive diffusion.
        x: Starting distance above the lower limit, ``0 < x < w``.
        w: Width of the band.

    Returns:
        ``sum_k { e^{-2 k w c} [Phi((w - x + 2 k w - mu t)/s) -
        Phi((2 k w - x - mu t)/s)] - e^{-2 c (x + k w)} [Phi((w + x + 2 k w -
        mu t)/s) - Phi((x + 2 k w - mu t)/s)] }`` with ``c = mu / sigma^2``
        and ``s = sigma sqrt(t)``; each term is evaluated in log space.

    References:
        [EQ-MEAS-TRC-032] (derived here from the method of images and a
        change of measure).

    """
    s = sigma * math.sqrt(time)
    c = mu / (sigma * sigma)
    kmax = int(math.ceil((abs(mu) * time + 40.0 * s + w) / (2.0 * w))) + 3
    total = 0.0
    for k in range(-kmax, kmax + 1):
        a1 = (2.0 * k * w - x - mu * time) / s
        total += math.exp(min(-2.0 * k * w * c + _log_mass(a1, a1 + w / s), 0.0))
        a2 = (x + 2.0 * k * w - mu * time) / s
        total -= math.exp(min(-2.0 * c * (x + k * w) + _log_mass(a2, a2 + w / s), 0.0))
    return total


@_equation("EQ-MEAS-TRC-032")
def _stay_eigen(time: float, mu: float, sigma: float, x: float, w: float) -> float:
    """Return the stay probability by the eigenfunction series.

    Args:
        time: Positive time.
        mu: Drift rate.
        sigma: Positive diffusion.
        x: Starting distance above the lower limit, ``0 < x < w``.
        w: Width of the band.

    Returns:
        ``(2 / w) sum_n sin(n pi x / w) kappa_n [e^{-c x} - (-1)^n e^{c (w -
        x)}] / (c^2 + kappa_n^2) exp(-mu^2 t / (2 sigma^2) - kappa_n^2
        sigma^2 t / 2)`` with ``kappa_n = n pi / w`` and ``c = mu /
        sigma^2``.

    References:
        [EQ-MEAS-TRC-032] (derived here by separation of variables and a
        change of measure).

    """
    c = mu / (sigma * sigma)
    tau = sigma * sigma * time / (w * w)
    n_terms = int(math.ceil(math.sqrt(2.0 * 45.0 / (math.pi**2 * tau)))) + 2
    base = -(mu * mu) * time / (2.0 * sigma * sigma)
    total = 0.0
    for n in range(1, n_terms + 1):
        kappa = n * math.pi / w
        decay = base - 0.5 * kappa * kappa * sigma * sigma * time
        sign = -1.0 if n % 2 else 1.0
        bracket = math.exp(-c * x + decay) - sign * math.exp(c * (w - x) + decay)
        total += math.sin(kappa * x) * kappa * bracket / (c * c + kappa * kappa)
    return 2.0 / w * total


@_equation("EQ-MEAS-TRC-032")
@_scientific_method(
    "uncertis.brownian_stay_probability",
    operation="measurement.traceability.tolerance_band_survival",
)
def brownian_stay_probability(
    time: float,
    drift: float,
    sigma: float,
    lower: float,
    upper: float,
    start: float = 0.0,
) -> float:
    """Return the probability that a Brownian error stays inside a band.

    The error is ``e(s) = start + drift s + sigma W(s)``; the result is
    ``P(lower < e(s) < upper for all s <= time)``. With the band width
    ``w = upper - lower``, ``x = start - lower`` and
    ``tau = sigma^2 time / w^2``, the eigenfunction series is used for
    ``tau >= 0.1`` and the image series otherwise; both are exact
    representations of the same law (derived here, a classical result that
    was not read).

    Args:
        time: Non-negative time.
        drift: Drift rate.
        sigma: Positive diffusion.
        lower: Lower tolerance limit of the error.
        upper: Upper tolerance limit, larger than ``lower``.
        start: Error at time zero, strictly between the limits.

    Returns:
        The probability, between zero and one; one at ``time = 0``.

    Raises:
        ValueError: If an argument is invalid or ``start`` is not strictly
            inside the band.

    References:
        [EQ-MEAS-TRC-032].

    """
    t = require_finite_real(time, name="time")
    if t < 0.0:
        raise ValueError("time must be non-negative")
    mu = require_finite_real(drift, name="drift")
    sig = _positive(sigma, "sigma")
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    x0 = require_finite_real(start, name="start")
    if not lo < x0 < hi:
        raise ValueError("start must lie strictly inside the tolerance limits")
    if t == 0.0:
        return 1.0
    w = hi - lo
    x = x0 - lo
    tau = sig * sig * t / (w * w)
    value = (
        _stay_eigen(t, mu, sig, x, w) if tau >= 0.1 else _stay_images(t, mu, sig, x, w)
    )
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class BrownianIntervalRecommendation:
    """Interval that keeps the stay probability above a target.

    Args:
        interval: The recommended interval (lower confidence limit when a
            confidence was asked for, never above ``max_interval``).
        point_interval: Plug-in solution of ``S(T) = target``.
        lower_limit: Lower confidence limit of the same, or ``None``.
        confidence: Confidence of the one-sided limit, or ``None``.
        target: The required stay probability.
        capped: Whether the policy maximum reduced the interval.

    References:
        [EQ-MEAS-TRC-033]. No mathematical equation is evaluated.

    """

    interval: float
    point_interval: float
    lower_limit: float | None
    confidence: float | None
    target: float
    capped: bool


@_equation("EQ-MEAS-TRC-033")
def _solve_time(
    target: float,
    drift: float,
    sigma: float,
    lower: float,
    upper: float,
    start: float,
) -> float:
    """Return the time ``T`` with ``S(T) = target``.

    Args:
        target: Required stay probability in ``(0, 1)``.
        drift: Drift rate.
        sigma: Positive diffusion.
        lower: Lower limit.
        upper: Upper limit.
        start: Starting error.

    Returns:
        The root of the decreasing function ``S`` by bracketing and Brent's
        method.

    References:
        [EQ-MEAS-TRC-033].

    """

    def gap(t: float) -> float:
        """Return ``S(t) - target``.

        Args:
            t: Time.

        Returns:
            The difference.

        References:
            [EQ-MEAS-TRC-033].

        """
        return brownian_stay_probability(t, drift, sigma, lower, upper, start) - target

    w = upper - lower
    hi = max(1e-12, 0.05 * w * w / (sigma * sigma))
    lo = hi
    while gap(hi) > 0.0:
        lo = hi
        hi *= 2.0
        if hi > 1e12 * w * w / (sigma * sigma):
            raise ValueError("the stay probability does not fall below the target")
    while lo > 1e-300 and gap(lo) < 0.0:
        hi = lo
        lo *= 0.5
    return brent_root(gap, lo, hi, tolerance=1e-13 * hi).root


@_equation("EQ-MEAS-TRC-003")
@_equation("EQ-MEAS-TRC-033")
@_scientific_method(
    "uncertis.brownian_interval",
    operation="measurement.traceability.stay_probability_interval",
)
def brownian_interval(
    fit: BrownianDriftFit,
    target: float,
    lower: float,
    upper: float,
    *,
    start: float = 0.0,
    confidence: float | None = None,
    max_interval: float | None = None,
) -> BrownianIntervalRecommendation:
    """Return the longest interval with stay probability at least ``target``.

    The plug-in value solves ``S(T; mu, sigma) = target`` for the fitted
    drift and diffusion. With a ``confidence`` the recommended interval is
    the lower one-sided limit ``exp(log T - z se)`` where
    ``se^2 = (d log T / d mu)^2 Var(mu) + (d log T / d log sigma)^2
    Var(log sigma)``, the derivatives taken by central differences of the
    root, and ``Var(mu) = sigma^2 / T_total``, ``Var(log sigma) = 1 / (2 N)``
    (delta method, asymptotic).

    Args:
        fit: A Brownian drift fit.
        target: Required stay probability in ``(0, 1)``.
        lower: Lower tolerance limit of the error.
        upper: Upper tolerance limit.
        start: Error after adjustment, strictly inside the limits.
        confidence: One-sided confidence in ``(0, 1)`` or ``None``.
        max_interval: Policy maximum, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-033]; the maximum is applied as in [EQ-MEAS-TRC-003].

    """
    p = _unit(target, "target")
    cap = None if max_interval is None else _positive(max_interval, "max_interval")
    mu, sig = fit.drift, fit.sigma
    point = _solve_time(p, mu, sig, lower, upper, start)
    lower_limit: float | None = None
    conf: float | None = None
    chosen = point
    if confidence is not None:
        conf = _unit(confidence, "confidence")
        h_mu = 1e-4 * max(abs(mu), sig / math.sqrt(point))
        h_sig = 1e-4
        d_mu = (
            math.log(_solve_time(p, mu + h_mu, sig, lower, upper, start))
            - math.log(_solve_time(p, mu - h_mu, sig, lower, upper, start))
        ) / (2.0 * h_mu)
        d_sig = (
            math.log(_solve_time(p, mu, sig * math.exp(h_sig), lower, upper, start))
            - math.log(_solve_time(p, mu, sig * math.exp(-h_sig), lower, upper, start))
        ) / (2.0 * h_sig)
        var = d_mu**2 * fit.covariance[0][0] + d_sig**2 * fit.covariance[1][1]
        z = NormalDist().inv_cdf(conf)
        lower_limit = math.exp(math.log(point) - z * math.sqrt(var))
        chosen = lower_limit
    capped = cap is not None and chosen > cap
    if capped and cap is not None:
        chosen = cap
    return BrownianIntervalRecommendation(
        interval=chosen,
        point_interval=point,
        lower_limit=lower_limit,
        confidence=conf,
        target=p,
        capped=capped,
    )
