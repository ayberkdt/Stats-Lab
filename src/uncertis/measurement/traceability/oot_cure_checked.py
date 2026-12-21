"""Time-varying covariates, a cure fraction and replacement found at a check.

Two extensions of :mod:`uncertis.measurement.traceability.oot_covariates_modes` and
:mod:`uncertis.measurement.traceability.oot_noisy_replacement` for the time to
out-of-tolerance of an instrument. A record says that the crossing lies in
``(L, R]`` between two checks (``R = inf``: still in tolerance at ``L``;
``L = R``: an exactly known time).

Time-varying covariates and a cure fraction:

- :class:`CovariatePath` is a covariate vector that is constant between known
  change times (the temperature of the site, the load class, the operating
  mode);
- :func:`covariate_path_hazard` is the cumulative hazard of the Weibull model
  with proportional hazards on a path, ``H(t) = integral of h_0(u)
  exp(z(u)' gamma) du`` with the Weibull baseline ``H_0(t) = (t / eta)^beta``
  [EQ-MEAS-TRC-060];
- :func:`tv_cure_weibull_loglikelihood` and :func:`tv_cure_weibull_scores` are
  the interval log-likelihood and its analytic scores, with an optional cure
  fraction (a share of instruments that never go out of tolerance), constant
  or logistic in covariates [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061];
- :func:`fit_tv_cure_weibull` maximizes it. With covariates that are constant
  in time the model is the accelerated-failure-time model of
  :func:`uncertis.measurement.traceability.oot_covariates_modes.fit_covariate_weibull`
  (``gamma_AFT = -gamma / beta``), and with coefficients held at zero and no
  cure fraction it is
  :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`.

Age replacement when a failure is found at a periodic check:

- :func:`checked_expected_cycle` gives the expected length of a cycle, the
  expected time that an instrument that has failed is used undetected, and
  the failure probability, for replacement at the age ``T`` or at the first
  check after the failure, whichever comes first [EQ-MEAS-TRC-062];
- :func:`checked_age_replacement_cost_rate` is the long-run cost rate of that
  policy (renewal-reward, derived here) and :func:`optimal_checked_age` its
  minimizer over the age [EQ-MEAS-TRC-063]; with checks that are continuous
  (``interval = 0``) it is the classical age replacement of
  :func:`uncertis.measurement.traceability.oot_noisy_replacement.age_replacement_cost_rate`;
- :func:`simulate_checked_age_replacement` is a seeded renewal simulation used
  as a check, never as an expected value.

Assumptions:
    Independent instruments and checks that do not depend on the unobserved
    crossing; a Weibull baseline with one shape; a covariate that is known at
    every time of an instrument's life and constant between known change
    times; for the cure fraction a susceptible share that follows the Weibull
    law and a cured share that is never found out of tolerance; for the
    replacement policy a perfect check that finds a failure at the first
    check after it and renewal to an as-good-as-new instrument.

Common pitfalls:
    - A cure fraction is only identified from instruments that were followed
      for much longer than the susceptible ones fail. With short follow-up a
      long tail of survivors can be explained by a large scale or by a cure
      fraction, and the fit then has a nearly singular covariance or a
      logit that runs off to a large value.
    - A coefficient is a log hazard ratio at every age, not a log time ratio;
      the two coincide only through ``-gamma / beta`` for a covariate that is
      constant in time.
    - A change time is taken at its value: the covariate that holds at ``t``
      is the one of the interval ``(s_{k-1}, s_k]`` that contains ``t``. A
      record whose bounds are checks at which the covariate changes is not
      ambiguous, because the hazard is integrated.
    - The cost rate of a checked policy is not smooth in the age: it has a
      kink at every multiple of the check interval and its minimum can sit
      at a check.
    - A check interval of zero is the classical limit; a very small positive
      interval needs many terms and is refused beyond two million checks per
      age.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061],
    [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._scalar import logistic as _expit
from uncertis.measurement.traceability.oot_covariates_modes import (
    _central_hessian,
    _covariance,
    _maximize,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    fit_interval_weibull,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    ReplacementSimulation,
)
from uncertis.stats.distributions import Gamma

__all__ = [
    "CheckedCycle",
    "CheckedReplacementCosts",
    "CovariatePath",
    "OptimalCheckedAge",
    "TimeVaryingCureFit",
    "checked_age_replacement_cost_rate",
    "checked_expected_cycle",
    "covariate_path_hazard",
    "fit_tv_cure_weibull",
    "optimal_checked_age",
    "simulate_checked_age_replacement",
    "tv_cure_weibull_loglikelihood",
    "tv_cure_weibull_scores",
]

_BIG = 700.0
_MAX_CHECKS = 2_000_000

Matrix = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-TRC-060")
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
        [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-TRC-062")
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
        [EQ-MEAS-TRC-062]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return x


# ------------------------------------------------- covariate paths and hazard


@dataclass(frozen=True)
class CovariatePath:
    """Covariate vector of one instrument that is constant between changes.

    Args:
        change_times: Strictly increasing positive times ``s_1 < ... < s_m``
            at which the covariate changes (empty for a constant covariate).
        values: ``m + 1`` covariate vectors of equal length; the first holds on
            ``(0, s_1]``, the ``k``-th on ``(s_{k-1}, s_k]`` and the last on
            ``(s_m, inf)``.

    Raises:
        ValueError: If the change times are not positive and increasing, the
            number of vectors is not ``m + 1`` or the vectors are ragged or
            not finite.

    References:
        [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

    """

    change_times: tuple[float, ...]
    values: tuple[tuple[float, ...], ...]

    @_equation("EQ-MEAS-TRC-060")
    def __post_init__(self) -> None:
        """Validate and normalize the path.

        Raises:
            ValueError: If the path is invalid.

        References:
            [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

        """
        times = tuple(_positive(s, "change time") for s in self.change_times)
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("change times must be strictly increasing")
        rows = tuple(
            tuple(require_finite_real(v, name="covariate") for v in row)
            for row in self.values
        )
        if len(rows) != len(times) + 1:
            raise ValueError("one covariate vector per segment is required")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("covariate vectors must have equal length")
        object.__setattr__(self, "change_times", times)
        object.__setattr__(self, "values", rows)

    @classmethod
    @_equation("EQ-MEAS-TRC-060")
    def constant(cls, values: Sequence[float]) -> CovariatePath:
        """Return a path whose covariate does not change.

        Args:
            values: The covariate vector.

        Returns:
            A path without change times.

        References:
            [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

        """
        return cls((), (tuple(values),))

    @_equation("EQ-MEAS-TRC-060")
    def at(self, time: float) -> tuple[float, ...]:
        """Return the covariate vector that holds at a time.

        Args:
            time: Positive time; a change time belongs to the segment that
                ends there.

        Returns:
            The vector of the segment ``(s_{k-1}, s_k]`` that contains it.

        References:
            [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

        """
        k = 0
        while k < len(self.change_times) and time > self.change_times[k]:
            k += 1
        return self.values[k]


@_equation("EQ-MEAS-TRC-060")
def _a_and_slope(x: float, mu: float, beta: float) -> tuple[float, float]:
    """Return ``a = (x / eta)^beta`` and ``beta w a`` with ``w = log x - mu``.

    Args:
        x: Non-negative time.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        ``(a, da / d rho)`` with ``rho = log beta``; both zero at ``x = 0``.

    References:
        [EQ-MEAS-TRC-060].

    """
    if x <= 0.0:
        return 0.0, 0.0
    w = math.log(x) - mu
    a = math.exp(min(beta * w, _BIG))
    return a, beta * w * a


@_equation("EQ-MEAS-TRC-060")
def _window(
    path: CovariatePath,
    x0: float,
    x1: float,
    mu: float,
    beta: float,
    gamma: Sequence[float],
) -> tuple[float, float, float, list[float]]:
    """Return the hazard accumulated on ``(x0, x1]`` with its scores.

    Args:
        path: Covariate path of the instrument.
        x0: Start of the window, non-negative.
        x1: End of the window, at least ``x0``.
        mu: ``log eta``.
        beta: Shape.
        gamma: Hazard-ratio coefficients.

    Returns:
        ``(D, dD/dmu, dD/drho, dD/dgamma)`` with ``D = sum_k r_k (a(hi_k) -
        a(lo_k))`` over the segments that meet the window, ``r_k =
        exp(z_k' gamma)`` and the increment of ``a`` written with ``expm1``
        so that it stays accurate for a short window (derived here).

    References:
        [EQ-MEAS-TRC-060].

    """
    bounds = (0.0, *path.change_times)
    total = 0.0
    d_rho = 0.0
    d_gam = [0.0] * len(gamma)
    for i, z in enumerate(path.values):
        lo = max(x0, bounds[i])
        hi = x1 if i + 1 >= len(bounds) else min(x1, bounds[i + 1])
        if hi <= lo:
            continue
        r = math.exp(min(sum(g * v for g, v in zip(gamma, z, strict=True)), _BIG))
        a_hi, s_hi = _a_and_slope(hi, mu, beta)
        a_lo, s_lo = _a_and_slope(lo, mu, beta)
        if lo > 0.0:
            inc = a_lo * math.expm1(beta * (math.log(hi) - math.log(lo)))
        else:
            inc = a_hi
        total += r * inc
        d_rho += r * (s_hi - s_lo)
        for j, v in enumerate(z):
            d_gam[j] += v * r * inc
    return total, -beta * total, d_rho, d_gam


@_equation("EQ-MEAS-TRC-060")
@_scientific_method(
    "uncertis.covariate_path_hazard",
    operation="measurement.traceability.time_varying_hazard",
)
def covariate_path_hazard(
    path: CovariatePath,
    time: float,
    eta: float,
    beta: float,
    coefficients: Sequence[float],
) -> float:
    """Return the cumulative hazard of an instrument with a covariate path.

    With the Weibull baseline ``H_0(t) = (t / eta)^beta`` and a covariate
    that equals ``z_k`` on ``(s_{k-1}, s_k]``, the hazard is
    ``h_0(u) exp(z(u)' gamma)`` and the cumulative hazard is
    ``H(t) = sum_k exp(z_k' gamma) [H_0(min(t, s_k)) - H_0(min(t, s_{k-1}))]``
    over the segments that start before ``t`` (derived here); the in-tolerance
    probability is ``exp(-H(t))`` [EQ-MEAS-TRC-060].

    Args:
        path: Covariate path.
        time: Non-negative time since adjustment.
        eta: Positive baseline scale.
        beta: Positive shape.
        coefficients: Hazard-ratio coefficients, one per covariate.

    Returns:
        ``H(time)``.

    Raises:
        ValueError: If an argument is invalid or the coefficients do not match
            the covariates.

    References:
        [EQ-MEAS-TRC-060].

    """
    t = _non_negative(time, "time")
    gam = [require_finite_real(c, name="coefficient") for c in coefficients]
    if len(path.values[0]) != len(gam):
        raise ValueError("one coefficient per covariate is required")
    mu = math.log(_positive(eta, "eta"))
    return _window(path, 0.0, t, mu, _positive(beta, "beta"), gam)[0]


# ------------------------------------------------------------- likelihood


@dataclass(frozen=True)
class _Prepared:
    """Validated records, paths and cure covariates.

    Args:
        bounds: ``(lower, upper)`` per record.
        paths: Covariate path per record.
        k: Number of covariates.
        cure: ``None`` without a cure fraction, else the cure covariate rows
            (each of the length of the cure covariates, possibly empty).
        q: Number of cure parameters (zero without a cure fraction).

    References:
        [EQ-MEAS-TRC-061]. No mathematical equation is evaluated.

    """

    bounds: tuple[tuple[float, float], ...]
    paths: tuple[CovariatePath, ...]
    k: int
    cure: tuple[tuple[float, ...], ...] | None
    q: int


@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
def _prepare(
    records: Sequence[IntervalOotRecord],
    paths: Sequence[CovariatePath] | None,
    cure: bool,
    cure_covariates: Sequence[Sequence[float]] | None,
) -> _Prepared:
    """Validate and unpack the records, paths and cure covariates.

    Args:
        records: Interval records.
        paths: One covariate path per record, or ``None`` for no covariates.
        cure: Whether the model has a cure fraction.
        cure_covariates: One vector per record for a logistic cure fraction,
            or ``None`` for a constant one.

    Returns:
        The prepared data.

    Raises:
        ValueError: If there are no records, the lengths differ or the paths
            or cure covariates are inconsistent.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061]. No mathematical equation is
        evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    if paths is None:
        use = tuple(CovariatePath.constant(()) for _ in records)
    else:
        use = tuple(paths)
        if len(use) != len(records):
            raise ValueError("one covariate path per record is required")
    k = len(use[0].values[0])
    if any(len(p.values[0]) != k for p in use):
        raise ValueError("all paths must have the same number of covariates")
    rows: tuple[tuple[float, ...], ...] | None = None
    q = 0
    if cure:
        if cure_covariates is None:
            rows = tuple(() for _ in records)
        else:
            if len(cure_covariates) != len(records):
                raise ValueError("one cure covariate vector per record is required")
            rows = tuple(
                tuple(require_finite_real(v, name="cure covariate") for v in row)
                for row in cure_covariates
            )
            if any(len(r) != len(rows[0]) for r in rows):
                raise ValueError("cure covariate vectors must have equal length")
        q = 1 + len(rows[0])
    elif cure_covariates is not None:
        raise ValueError("cure covariates need cure=True")
    return _Prepared(
        bounds=tuple((r.lower, r.upper) for r in records),
        paths=use,
        k=k,
        cure=rows,
        q=q,
    )


@_equation("EQ-MEAS-TRC-061")
def _softplus(x: float) -> float:
    """Return ``log(1 + exp(x))`` without overflow.

    Args:
        x: Real argument.

    Returns:
        The softplus of ``x``.

    References:
        [EQ-MEAS-TRC-061].

    """
    if x > 30.0:
        return x + math.exp(-x)
    return math.log1p(math.exp(x))


@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
def _evaluate(prep: _Prepared, theta: Sequence[float]) -> tuple[float, list[float]]:
    """Return the log-likelihood and scores in ``(mu, gamma, rho, delta)``.

    Args:
        prep: Prepared data.
        theta: ``(mu, gamma_1, ..., gamma_k, rho, delta_0, ..., delta_{q-1})``
            with ``rho = log beta`` and the cure logit
            ``delta_0 + c_i' (delta_1, ...)``.

    Returns:
        ``(ell, scores)``. Every record depends on the hazard parameters only
        through the hazard accumulated before the lower bound ``H_L`` and
        in the interval ``D``; with ``u = exp(-H_L)`` the terms are
        ``-H_L + log(1 - e^{-D})`` for an interval, ``log h(t) - H(t)`` for an
        exact time and ``-H_L`` for a right-censored record; with a cure
        fraction ``pi`` the first two gain ``log(1 - pi)`` and the last
        becomes ``log(pi + (1 - pi) e^{-H_L})`` (all derived here).

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    """
    k = prep.k
    beta = math.exp(theta[1 + k])
    mu = theta[0]
    gamma = list(theta[1 : 1 + k])
    n_par = k + 2 + prep.q
    ell = 0.0
    g = [0.0] * n_par
    for i, ((lo, hi), path) in enumerate(zip(prep.bounds, prep.paths, strict=True)):
        # gradient of the base term in (mu, gamma..., rho)
        base = [0.0] * (k + 2)
        censored = math.isinf(hi)
        exact = lo == hi
        h_l, hm_l, hr_l, hg_l = _window(path, 0.0, lo, mu, beta, gamma)
        if exact:
            w = math.log(lo) - mu
            z = path.at(lo)
            log_h = (
                theta[1 + k]
                + beta * w
                - math.log(lo)
                + sum(c * v for c, v in zip(gamma, z, strict=True))
            )
            term = log_h - h_l
            base[0] = -beta - hm_l
            for j in range(k):
                base[1 + j] = z[j] - hg_l[j]
            base[-1] = 1.0 + beta * w - hr_l
        elif censored:
            term = -h_l
            base[0] = -hm_l
            for j in range(k):
                base[1 + j] = -hg_l[j]
            base[-1] = -hr_l
        else:
            d, dm, dr, dg = _window(path, lo, hi, mu, beta, gamma)
            if d <= 0.0:
                return -math.inf, [0.0] * n_par
            log_mass = math.log(-math.expm1(-d)) if d < _BIG else 0.0
            term = -h_l + log_mass
            ratio = 1.0 / math.expm1(min(d, _BIG))
            base[0] = -hm_l + ratio * dm
            for j in range(k):
                base[1 + j] = -hg_l[j] + ratio * dg[j]
            base[-1] = -hr_l + ratio * dr
        if prep.cure is None:
            ell += term
            for j, v in enumerate(base):
                g[j] += v
            continue
        row = prep.cure[i]
        eta_c = theta[2 + k] + sum(
            c * v for c, v in zip(theta[3 + k :], row, strict=True)
        )
        pi = _expit(eta_c)
        dpi = pi * (1.0 - pi)
        cure_vec = (1.0, *row)
        if censored:
            u = math.exp(-min(h_l, _BIG))
            p = pi + (1.0 - pi) * u
            ell += math.log(p)
            weight = -(1.0 - pi) * u / p
            g[0] += weight * hm_l
            for j in range(k):
                g[1 + j] += weight * hg_l[j]
            g[1 + k] += weight * hr_l
            for j, v in enumerate(cure_vec):
                g[2 + k + j] += dpi * (1.0 - u) / p * v
        else:
            ell += term - _softplus(eta_c)
            for j, v in enumerate(base):
                g[j] += v
            for j, v in enumerate(cure_vec):
                g[2 + k + j] -= pi * v
    return ell, g


@_equation("EQ-MEAS-TRC-060")
def _theta(
    eta: float,
    beta: float,
    coefficients: Sequence[float],
    cure_coefficients: Sequence[float],
) -> list[float]:
    """Return the parameter vector of the likelihood.

    Args:
        eta: Baseline scale.
        beta: Shape.
        coefficients: Hazard-ratio coefficients.
        cure_coefficients: Logit coefficients of the cure fraction.

    Returns:
        ``(log eta, gamma, log beta, delta)``.

    Raises:
        ValueError: If a value is invalid.

    References:
        [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

    """
    gam = [require_finite_real(c, name="coefficient") for c in coefficients]
    dlt = [require_finite_real(c, name="cure coefficient") for c in cure_coefficients]
    return [
        math.log(_positive(eta, "eta")),
        *gam,
        math.log(_positive(beta, "beta")),
        *dlt,
    ]


@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
def _prepare_for_values(
    records: Sequence[IntervalOotRecord],
    paths: Sequence[CovariatePath] | None,
    coefficients: Sequence[float],
    cure_coefficients: Sequence[float],
    cure_covariates: Sequence[Sequence[float]] | None,
) -> _Prepared:
    """Prepare the data and check the parameter lengths.

    Args:
        records: Interval records.
        paths: Covariate paths or ``None``.
        coefficients: Hazard-ratio coefficients.
        cure_coefficients: Cure logit coefficients (empty for no cure).
        cure_covariates: Cure covariates or ``None``.

    Returns:
        The prepared data.

    Raises:
        ValueError: If the parameter lengths do not match the data.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061]. No mathematical equation is
        evaluated.

    """
    prep = _prepare(records, paths, len(cure_coefficients) > 0, cure_covariates)
    if len(coefficients) != prep.k:
        raise ValueError("one coefficient per covariate is required")
    if len(cure_coefficients) != prep.q:
        raise ValueError("one cure coefficient per cure covariate and an intercept")
    return prep


@_equation("EQ-MEAS-TRC-030")
@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
@_scientific_method(
    "uncertis.tv_cure_weibull_loglikelihood",
    operation="measurement.traceability.time_varying_cure_likelihood",
)
def tv_cure_weibull_loglikelihood(
    records: Sequence[IntervalOotRecord],
    paths: Sequence[CovariatePath] | None,
    eta: float,
    beta: float,
    coefficients: Sequence[float] = (),
    *,
    cure_coefficients: Sequence[float] = (),
    cure_covariates: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return the log-likelihood with time-varying covariates and a cure share.

    Instrument ``i`` has the cumulative hazard ``H_i`` of
    :func:`covariate_path_hazard` and ``S_i = exp(-H_i)`` for the susceptible
    share. Without a cure fraction the record terms are
    ``log(S(L) - S(R))``, ``log h(t) S(t)`` and ``log S(L)`` as in
    [EQ-MEAS-TRC-030]; with the cure probability ``pi_i = expit(delta_0 +
    c_i' delta)`` the population survival is ``pi_i + (1 - pi_i) S_i`` and the
    terms are ``log(1 - pi_i) + log(S(L) - S(R))``, ``log(1 - pi_i) +
    log h S`` and ``log(pi_i + (1 - pi_i) S(L))`` (derived here)
    [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    Args:
        records: Interval records.
        paths: One covariate path per record, or ``None`` for none.
        eta: Positive baseline scale.
        beta: Positive shape.
        coefficients: Hazard-ratio coefficients, one per covariate.
        cure_coefficients: Empty for no cure fraction, else the intercept of
            the logit followed by one coefficient per cure covariate.
        cure_covariates: One vector per record for a logistic cure fraction,
            ``None`` for a constant one.

    Returns:
        The log-likelihood; with no covariates and no cure fraction it equals
        :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`.

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    """
    prep = _prepare_for_values(
        records, paths, coefficients, cure_coefficients, cure_covariates
    )
    theta = _theta(eta, beta, coefficients, cure_coefficients)
    return _evaluate(prep, theta)[0]


@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
@_scientific_method(
    "uncertis.tv_cure_weibull_scores",
    operation="measurement.traceability.time_varying_cure_likelihood",
)
def tv_cure_weibull_scores(
    records: Sequence[IntervalOotRecord],
    paths: Sequence[CovariatePath] | None,
    eta: float,
    beta: float,
    coefficients: Sequence[float] = (),
    *,
    cure_coefficients: Sequence[float] = (),
    cure_covariates: Sequence[Sequence[float]] | None = None,
) -> tuple[float, tuple[float, ...]]:
    """Return the log-likelihood and its analytic scores.

    Args:
        records: Interval records.
        paths: One covariate path per record, or ``None``.
        eta: Positive baseline scale.
        beta: Positive shape.
        coefficients: Hazard-ratio coefficients.
        cure_coefficients: Cure logit coefficients (empty for no cure).
        cure_covariates: Cure covariates or ``None``.

    Returns:
        ``(ell, scores)`` with the scores in the parameters
        ``(log eta, gamma_1, ..., gamma_k, log beta, delta_0, ...)`` (derived
        here by the chain rule through the accumulated hazards).

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    """
    prep = _prepare_for_values(
        records, paths, coefficients, cure_coefficients, cure_covariates
    )
    ell, g = _evaluate(prep, _theta(eta, beta, coefficients, cure_coefficients))
    return ell, tuple(g)


# --------------------------------------------------------------------- fit


@dataclass(frozen=True)
class TimeVaryingCureFit:
    """Maximum-likelihood fit with time-varying covariates and a cure fraction.

    Args:
        eta: Baseline scale (the 63.2 % life of the susceptible at zero
            covariates).
        beta: Shape.
        coefficients: Hazard-ratio coefficients (log hazard ratios).
        cure_coefficients: Cure logit intercept and coefficients, empty when
            the model has no cure fraction.
        loglik: Log-likelihood at the maximum.
        covariance: Inverse observed information in ``(log eta, gamma,
            log beta, delta)`` with zero rows and columns for held
            coefficients, or ``None`` when it is not positive definite.
        free: For each coefficient whether it was estimated.
        n_exact: Records with an exactly known time.
        n_interval: Records with a finite interval.
        n_censored: Right-censored records.
        gradient_norm: Largest absolute score over the free parameters.
        converged: Whether the Newton iteration converged.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061]. No mathematical equation is
        evaluated.

    """

    eta: float
    beta: float
    coefficients: tuple[float, ...]
    cure_coefficients: tuple[float, ...]
    loglik: float
    covariance: Matrix | None
    free: tuple[bool, ...]
    n_exact: int
    n_interval: int
    n_censored: int
    gradient_norm: float
    converged: bool

    @_equation("EQ-MEAS-TRC-060")
    def standard_errors(self) -> tuple[float, ...] | None:
        """Return the standard errors of all parameters.

        Returns:
            Square roots of the diagonal of the covariance in the order
            ``(log eta, gamma, log beta, delta)``, or ``None`` when the
            covariance is not available.

        References:
            [EQ-MEAS-TRC-060]. Square roots of the diagonal of the inverse
            observed information.

        """
        if self.covariance is None:
            return None
        return tuple(
            math.sqrt(max(row[i], 0.0)) for i, row in enumerate(self.covariance)
        )

    @_equation("EQ-MEAS-TRC-060")
    def cumulative_hazard(self, time: float, path: CovariatePath) -> float:
        """Return the cumulative hazard of the susceptible on a path.

        Args:
            time: Non-negative time.
            path: Covariate path.

        Returns:
            ``H(time)`` of :func:`covariate_path_hazard` at the fitted values.

        References:
            [EQ-MEAS-TRC-060].

        """
        return covariate_path_hazard(path, time, self.eta, self.beta, self.coefficients)

    @_equation("EQ-MEAS-TRC-060")
    def survival(self, time: float, path: CovariatePath) -> float:
        """Return the in-tolerance probability of a susceptible instrument.

        Args:
            time: Non-negative time.
            path: Covariate path.

        Returns:
            ``exp(-H(time))``.

        References:
            [EQ-MEAS-TRC-060].

        """
        return math.exp(-self.cumulative_hazard(time, path))

    @_equation("EQ-MEAS-TRC-061")
    def cure_probability(self, cure_covariate: Sequence[float] = ()) -> float:
        """Return the cure probability.

        Args:
            cure_covariate: The cure covariates of the instrument.

        Returns:
            ``expit(delta_0 + c' delta)``, zero without a cure fraction.

        Raises:
            ValueError: If the length does not match the cure coefficients.

        References:
            [EQ-MEAS-TRC-061].

        """
        if not self.cure_coefficients:
            return 0.0
        c = [require_finite_real(v, name="cure covariate") for v in cure_covariate]
        if len(c) != len(self.cure_coefficients) - 1:
            raise ValueError("one value per cure covariate is required")
        eta_c = self.cure_coefficients[0] + sum(
            a * b for a, b in zip(self.cure_coefficients[1:], c, strict=True)
        )
        return _expit(eta_c)

    @_equation("EQ-MEAS-TRC-061")
    def population_survival(
        self,
        time: float,
        path: CovariatePath,
        cure_covariate: Sequence[float] = (),
    ) -> float:
        """Return the probability of being in tolerance at a time.

        Args:
            time: Non-negative time.
            path: Covariate path.
            cure_covariate: The cure covariates of the instrument.

        Returns:
            ``pi + (1 - pi) exp(-H(time))``.

        References:
            [EQ-MEAS-TRC-061].

        """
        pi = self.cure_probability(cure_covariate)
        return pi + (1.0 - pi) * self.survival(time, path)


@_equation("EQ-MEAS-TRC-060")
@_equation("EQ-MEAS-TRC-061")
@_scientific_method(
    "uncertis.fit_tv_cure_weibull",
    operation="measurement.traceability.time_varying_cure_fit",
)
def fit_tv_cure_weibull(
    records: Sequence[IntervalOotRecord],
    paths: Sequence[CovariatePath] | None = None,
    *,
    fixed: Sequence[float | None] | None = None,
    cure: bool = False,
    cure_covariates: Sequence[Sequence[float]] | None = None,
) -> TimeVaryingCureFit:
    """Fit the Weibull model with time-varying covariates and a cure fraction.

    The log-likelihood of :func:`tv_cure_weibull_loglikelihood` is maximized in
    ``(log eta, gamma, log beta, delta)`` by the damped Newton iteration used by
    :func:`uncertis.measurement.traceability.oot_covariates_modes.fit_covariate_weibull`
    on the analytic scores, started from the fit without covariates, zero coefficients
    and a cure probability of 0.1 [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    Args:
        records: Interval records, at least one with a finite upper bound.
        paths: One covariate path per record, or ``None`` for none.
        fixed: Optionally one entry per hazard coefficient: a number holds it
            at the value, ``None`` estimates it.
        cure: Whether to include a cure fraction.
        cure_covariates: One vector per record for a logistic cure fraction;
            ``None`` gives a constant one.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are inconsistent, no record has a finite upper
            bound or ``fixed`` has the wrong length.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061]; the scores and the iteration
        are derived here.

    """
    prep = _prepare(records, paths, cure, cure_covariates)
    k = prep.k
    held: list[float | None] = [None] * k
    if fixed is not None:
        if len(fixed) != k:
            raise ValueError("fixed needs one entry per coefficient")
        held = [
            None if v is None else require_finite_real(v, name="fixed") for v in fixed
        ]
    n_exact = sum(1 for r in records if r.lower == r.upper)
    n_cens = sum(1 for r in records if math.isinf(r.upper))
    n_int = len(records) - n_exact - n_cens
    if n_exact + n_int < 1:
        raise ValueError("at least one record with a finite upper bound is required")
    base = fit_interval_weibull(records)
    n_par = k + 2 + prep.q
    full0 = [math.log(base.eta)] + [0.0 if v is None else v for v in held]
    full0.append(math.log(base.beta))
    if prep.q:
        full0.append(math.log(0.1 / 0.9))
        full0.extend([0.0] * (prep.q - 1))
    free_idx = (
        [0]
        + [1 + j for j in range(k) if held[j] is None]
        + [k + 1]
        + list(range(k + 2, n_par))
    )

    def expand(sub: Sequence[float]) -> list[float]:
        """Return the full parameter vector from the free parameters.

        Args:
            sub: Values of the free parameters.

        Returns:
            The full vector with the held coefficients filled in.

        References:
            [EQ-MEAS-TRC-060]. No mathematical equation is evaluated.

        """
        full = list(full0)
        for i, v in zip(free_idx, sub, strict=True):
            full[i] = v
        return full

    def evaluate(sub: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and the scores of the free parameters.

        Args:
            sub: Values of the free parameters.

        Returns:
            ``(ell, scores)`` restricted to the free parameters.

        References:
            [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

        """
        ell, g = _evaluate(prep, expand(sub))
        return ell, [g[i] for i in free_idx]

    sub0 = [full0[i] for i in free_idx]
    sub, ell, grad, converged = _maximize(evaluate, sub0)
    full = expand(sub)
    cov_sub = _covariance(_central_hessian(evaluate, sub))
    cov: Matrix | None = None
    if cov_sub is not None:
        rows = [[0.0] * n_par for _ in range(n_par)]
        for a, ia in enumerate(free_idx):
            for b, ib in enumerate(free_idx):
                rows[ia][ib] = cov_sub[a][b]
        cov = tuple(tuple(r) for r in rows)
    return TimeVaryingCureFit(
        eta=math.exp(full[0]),
        beta=math.exp(full[1 + k]),
        coefficients=tuple(full[1 : 1 + k]),
        cure_coefficients=tuple(full[2 + k :]),
        loglik=ell,
        covariance=cov,
        free=tuple(v is None for v in held),
        n_exact=n_exact,
        n_interval=n_int,
        n_censored=n_cens,
        gradient_norm=max(abs(g) for g in grad),
        converged=converged,
    )


# ------------------------------------------- age replacement with checks


@dataclass(frozen=True)
class CheckedReplacementCosts:
    """Costs of replacement at an age or at a failure found at a check.

    Args:
        replacement_cost: Cost ``c_r`` paid at every renewal, positive.
        failure_cost: Extra cost ``c_o`` of a failure (paid once per failed
            instrument, whether it is found at a check or at the preventive
            replacement), non-negative.
        undetected_cost_rate: Cost ``c_u`` per unit time that an instrument is
            used out of tolerance before the failure is found, non-negative.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-TRC-063]. No mathematical equation is evaluated.

    """

    replacement_cost: float
    failure_cost: float = 0.0
    undetected_cost_rate: float = 0.0

    @_equation("EQ-MEAS-TRC-063")
    def __post_init__(self) -> None:
        """Validate the costs.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-TRC-063]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self,
            "replacement_cost",
            _positive(self.replacement_cost, "replacement_cost"),
        )
        object.__setattr__(
            self, "failure_cost", _non_negative(self.failure_cost, "failure_cost")
        )
        object.__setattr__(
            self,
            "undetected_cost_rate",
            _non_negative(self.undetected_cost_rate, "undetected_cost_rate"),
        )


@dataclass(frozen=True)
class CheckedCycle:
    """Expected quantities of one cycle of replacement with periodic checks.

    Args:
        length: Expected length ``L`` of the cycle.
        undetected: Expected time ``E[U]`` that a failed instrument is used
            before the failure is found.
        failure_probability: Probability ``F(T)`` that the instrument fails
            before the replacement age.
        detected_probability: Probability that the failure is found at a
            check before the age is reached.

    References:
        [EQ-MEAS-TRC-062]. No mathematical equation is evaluated.

    """

    length: float
    undetected: float
    failure_probability: float
    detected_probability: float


@_equation("EQ-MEAS-TRC-062")
def _survival(x: float, eta: float, beta: float) -> float:
    """Return the Weibull survival function.

    Args:
        x: Non-negative time.
        eta: Scale.
        beta: Shape.

    Returns:
        ``exp(-(x / eta)^beta)``.

    References:
        [EQ-MEAS-TRC-062].

    """
    return math.exp(-((x / eta) ** beta))


@_equation("EQ-MEAS-TRC-043")
@_equation("EQ-MEAS-TRC-062")
def _mean_min(age: float, eta: float, beta: float) -> float:
    """Return ``E[min(X, age)]`` of a Weibull time.

    Args:
        age: Positive age, ``inf`` allowed.
        eta: Scale.
        beta: Shape.

    Returns:
        ``eta Gamma(1 + 1/beta) P(1/beta, (age / eta)^beta)``.

    References:
        [EQ-MEAS-TRC-043], [EQ-MEAS-TRC-062].

    """
    full = eta * math.gamma(1.0 + 1.0 / beta)
    if math.isinf(age):
        return full
    return full * Gamma(1.0 / beta).cdf((age / eta) ** beta)


@_equation("EQ-MEAS-TRC-062")
@_scientific_method(
    "uncertis.checked_expected_cycle",
    operation="measurement.traceability.checked_replacement_cycle",
)
def checked_expected_cycle(
    age: float, interval: float, eta: float, beta: float
) -> CheckedCycle:
    """Return the expected cycle of replacement at an age or a detected failure.

    The instrument is checked at ``tau, 2 tau, ...`` and replaced at the age
    ``T`` or at the first check at or after its failure ``X``, whichever
    comes first; ``D = tau ceil(X / tau)`` is the detection time. With
    ``m = floor(T / tau)`` the failure is found at a check before the age
    exactly when ``X <= m tau``, so the cycle lasts ``D`` then and ``T``
    otherwise, and

    ``L = E[min(D, T)] = tau sum_{k=0}^{m-1} S(k tau) + (T - m tau) S(m tau)``

    (Abel summation of ``sum k tau (S_{k-1} - S_k)``), and the expected
    undetected time of a failed instrument ``E[(min(D, T) - X) 1{X <= T}]``
    equals ``L - E[min(X, T)]`` (derived here). With ``interval = 0`` the
    checks are continuous: ``L = E[min(X, T)]`` and ``E[U] = 0`` (the classical
    age replacement) [EQ-MEAS-TRC-062]. With ``age = inf`` the cycle ends at
    the detection.

    Args:
        age: Replacement age ``T``, positive; ``inf`` means run until the
            failure is found.
        interval: Time ``tau`` between checks, non-negative (zero for
            continuous checks).
        eta: Weibull scale of the time to failure.
        beta: Weibull shape.

    Returns:
        The expected cycle.

    Raises:
        ValueError: If an argument is invalid or ``age / interval`` exceeds two
            million.

    References:
        [EQ-MEAS-TRC-062].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _non_negative(interval, "interval")
    t = float(age)
    if math.isnan(t) or t <= 0.0:
        raise ValueError("age must be positive")
    fail = 1.0 if math.isinf(t) else -math.expm1(-((t / scale) ** shape))
    if tau == 0.0:
        length = _mean_min(t, scale, shape)
        return CheckedCycle(length, 0.0, fail, fail)
    horizon = scale * 60.0 ** (1.0 / shape)
    if math.isinf(t):
        m = int(horizon / tau) + 2
        if m > _MAX_CHECKS:
            raise ValueError("too many checks; use interval=0 for continuous checks")
        length = tau * math.fsum(_survival(j * tau, scale, shape) for j in range(m))
        detected = 1.0
    else:
        m = int(t / tau)
        if m > _MAX_CHECKS:
            raise ValueError("too many checks; use interval=0 for continuous checks")
        s_m = _survival(m * tau, scale, shape)
        length = tau * math.fsum(_survival(j * tau, scale, shape) for j in range(m))
        length += (t - m * tau) * s_m
        detected = 1.0 - s_m
    undetected = max(length - _mean_min(t, scale, shape), 0.0)
    return CheckedCycle(length, undetected, fail, detected)


@_equation("EQ-MEAS-TRC-063")
@_scientific_method(
    "uncertis.checked_age_replacement_cost_rate",
    operation="measurement.traceability.periodic_check_policy_cost_rate",
)
def checked_age_replacement_cost_rate(
    age: float,
    interval: float,
    eta: float,
    beta: float,
    costs: CheckedReplacementCosts,
) -> float:
    """Return the long-run cost per unit time of replacement with checks.

    A cycle costs ``c_r + c_o 1{X <= T} + c_u U`` with ``U`` the undetected
    time, so the expected cost is ``A = c_r + c_o F(T) + c_u E[U]`` and the
    cost rate is ``A / L`` with ``L`` the expected length of
    :func:`checked_expected_cycle` (renewal-reward theorem, classical and not
    read here, checked by simulation) [EQ-MEAS-TRC-063]. With
    ``interval = 0`` and no undetected cost it is
    :func:`uncertis.measurement.traceability.oot_noisy_replacement.age_replacement_cost_rate`
    without downtime.

    Args:
        age: Replacement age, positive (``inf`` for run until found).
        interval: Time between checks, non-negative.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-063].

    """
    cyc = checked_expected_cycle(age, interval, eta, beta)
    cost = (
        costs.replacement_cost
        + costs.failure_cost * cyc.failure_probability
        + costs.undetected_cost_rate * cyc.undetected
    )
    return cost / cyc.length


@dataclass(frozen=True)
class OptimalCheckedAge:
    """Replacement age that minimizes the cost rate with periodic checks.

    Args:
        age: The recommended age (``inf`` for run until found).
        cost_rate: Cost rate at that age.
        failure_probability: Probability ``F(age)`` of a failure before it.
        run_to_detection_rate: Cost rate without preventive replacement.
        finite_minimum: Whether a finite age beats run to detection.
        at_check: Whether the age is a multiple of the check interval (the
            minimum sits at a kink of the cost rate).
        capped: Whether the policy maximum replaced the minimizer.

    References:
        [EQ-MEAS-TRC-063]. No mathematical equation is evaluated.

    """

    age: float
    cost_rate: float
    failure_probability: float
    run_to_detection_rate: float
    finite_minimum: bool
    at_check: bool
    capped: bool


@_equation("EQ-MEAS-TRC-063")
def _golden(
    func: Callable[[float], float], lo: float, hi: float, tol: float
) -> tuple[float, float]:
    """Minimize a function on an interval by golden-section search.

    Args:
        func: Function to minimize.
        lo: Left end.
        hi: Right end.
        tol: Absolute width at which to stop.

    Returns:
        ``(argmin, value)`` of the best point visited.

    References:
        [EQ-MEAS-TRC-063]. Classical golden-section search (not read).

    """
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - ratio * (hi - lo)
    d = lo + ratio * (hi - lo)
    fc, fd = func(c), func(d)
    for _ in range(200):
        if hi - lo < tol:
            break
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - ratio * (hi - lo)
            fc = func(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + ratio * (hi - lo)
            fd = func(d)
    return (c, fc) if fc <= fd else (d, fd)


@_equation("EQ-MEAS-TRC-063")
@_scientific_method(
    "uncertis.optimal_checked_age",
    operation="measurement.traceability.optimal_checked_replacement_age",
)
def optimal_checked_age(
    interval: float,
    eta: float,
    beta: float,
    costs: CheckedReplacementCosts,
    *,
    max_age: float | None = None,
) -> OptimalCheckedAge:
    """Find the replacement age that minimizes the cost rate with checks.

    The cost rate of :func:`checked_age_replacement_cost_rate` is evaluated on
    800 ages with ``(T / eta)^beta`` log-spaced between ``1e-12`` and ``50``
    together with the multiples of the interval in that range (when there are
    at most 4000), compared with the rate of running until a failure is
    found, and the best point is refined between its neighbours: the
    multiples of the interval inside that bracket and its ends are compared
    with a golden-section minimum on the cell around the best of them. The
    rate has a kink at every multiple of the interval, so the minimum can be
    at a check (derived here). If the best point is at the upper end of the
    range or no finite age beats run to detection the age is infinite. The
    search finds a global minimum to its resolution; a second local minimum
    between points is not excluded [EQ-MEAS-TRC-063].

    Args:
        interval: Time between checks, non-negative.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-063].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _non_negative(interval, "interval")
    cap = None if max_age is None else _positive(max_age, "max_age")

    def rate(t: float) -> float:
        """Return the cost rate at an age.

        Args:
            t: Replacement age.

        Returns:
            The cost rate of the policy.

        References:
            [EQ-MEAS-TRC-063].

        """
        return checked_age_replacement_cost_rate(t, tau, scale, shape, costs)

    rtf = rate(math.inf)
    n_grid = 800
    lx0, lx1 = math.log(1e-12), math.log(50.0)
    ages = {
        scale * math.exp((lx0 + (lx1 - lx0) * i / (n_grid - 1)) / shape)
        for i in range(n_grid)
    }
    top = max(ages)
    if tau > 0.0 and top / tau <= 4000.0:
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
        if tau > 0.0:
            first = int(lo / tau) + 1
            last = int(hi / tau)
            count = last - first + 1
            if 0 < count <= 2000:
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
    final = rate(chosen)
    fail = 1.0 if math.isinf(chosen) else -math.expm1(-((chosen / scale) ** shape))
    at_check = False
    if tau > 0.0 and not math.isinf(chosen):
        ratio = chosen / tau
        at_check = abs(ratio - round(ratio)) < 1e-9 * max(1.0, ratio)
    return OptimalCheckedAge(
        age=chosen,
        cost_rate=final,
        failure_probability=fail,
        run_to_detection_rate=rtf,
        finite_minimum=finite,
        at_check=at_check,
        capped=capped,
    )


@_equation("EQ-MEAS-TRC-063")
@_scientific_method(
    "uncertis.simulate_checked_age_replacement",
    operation="measurement.traceability.periodic_check_policy_simulation",
)
def simulate_checked_age_replacement(
    age: float,
    interval: float,
    eta: float,
    beta: float,
    costs: CheckedReplacementCosts,
    *,
    n_cycles: int,
    seed: int,
) -> ReplacementSimulation:
    """Simulate the renewal process of replacement with periodic checks.

    Each cycle draws a Weibull time to failure ``X`` by inversion. If the
    first check at or after ``X`` is not after ``T`` the cycle ends there; if
    not it ends at ``T`` (with a failure found if ``X <= T``).

    Args:
        age: Replacement age, positive and finite.
        interval: Time between checks, positive.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs.
        n_cycles: Number of cycles, at least 2.
        seed: Seed of the random source.

    Returns:
        The simulated cost rate with a delta-method standard error.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-063] (a check, never an expected value).

    """
    t = _positive(age, "age")
    tau = _positive(interval, "interval")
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
        if x <= m * tau:
            end = tau * math.ceil(x / tau)
        else:
            end = t
        if x <= t:
            c = costs.replacement_cost + costs.failure_cost
            c += costs.undetected_cost_rate * (end - x)
            fails += 1
        else:
            c = costs.replacement_cost
        sum_c += c
        sum_l += end
        sum_cc += c * c
        sum_ll += end * end
        sum_cl += c * end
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
