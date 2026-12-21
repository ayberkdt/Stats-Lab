"""Covariates and several failure modes for interval-censored out-of-tolerance times.

Two extensions of :mod:`uncertis.measurement.traceability.oot_interval_brownian`, whose
interval-censored Weibull fit has one law for all instruments and one way of
going out of tolerance. A record says that the crossing lies in ``(L, R]``
between two checks (``R = inf``: still in tolerance at ``L``; ``L = R``: an
exactly known time).

Covariates (accelerated failure time):

- :func:`fit_covariate_weibull` is the maximum-likelihood fit of
  ``X_i ~ Weibull(eta_i, beta)`` with ``log eta_i = mu + z_i' gamma`` (a log-linear
  effect of the covariates ``z_i`` on the scale) for interval, exact and right-censored
  records [EQ-MEAS-TRC-050]; entries of ``gamma`` can be held at given values, and with
  every entry held at zero the fit is that of
  :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`;
  :func:`covariate_weibull_loglikelihood` is the log-likelihood itself.

Several failure modes (competing risks):

- :class:`ModeRecord` is an interval record that also names the mode that
  was found when the instrument went out of tolerance (or ``None`` when it
  is not known);
- :func:`fit_competing_weibull` is the maximum-likelihood fit of independent
  latent Weibull times, one law per mode, from cause-specific interval
  likelihoods ``P(L < T <= R, mode = m)`` [EQ-MEAS-TRC-051], with
  :func:`competing_loglikelihood` the log-likelihood;
- :func:`mode_cumulative_incidence` is the probability ``F_m(t)`` that the
  instrument has gone out of tolerance by ``t`` through mode ``m``
  [EQ-MEAS-TRC-052]; a mode that no record shows has zero hazard in the fit
  and the result is the single-mode fit.

Assumptions:
    Independent instruments and checks that do not depend on the unobserved
    crossing; for the covariates a Weibull law with one shape and a scale
    that is log-linear in fixed covariates; for the modes independent latent
    times (the instrument goes out of tolerance at the smallest of them) and
    a mode that is reported without error.

Common pitfalls:
    - The intercept ``mu`` is the log scale at ``z = 0``; with covariates that
      are far from zero it is an extrapolation and strongly correlated with
      the coefficients. Centre the covariates at a typical instrument.
    - Covariate columns that are collinear with each other or with the
      intercept make the information matrix singular; the fit then returns
      ``covariance = None``.
    - A coefficient is a log time ratio: ``exp(gamma_j)`` multiplies every
      quantile of the time to out-of-tolerance for a unit change of ``z_j``.
      It is not a ratio of hazards unless the shape is one.
    - The latent times of the modes are not observable together, so their
      independence cannot be tested from the records; the cause-specific
      hazards are what the data determine. The cumulative incidence of a
      mode is not the probability of failing by that mode if the others were
      removed.
    - A mode with a handful of events has a shape that is hardly determined;
      its scale is much better determined than its shape.
    - A mode that no record shows is reported with ``eta = inf`` and
      ``beta = nan``; it is not a finding that the mode cannot happen.
    - An interval is a recommendation for a person to review; the models say
      nothing about records outside the range of the covariates observed.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [REF-ILAC-G24-2022],
    [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-051],
    [EQ-MEAS-TRC-052].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    _term,
    fit_interval_weibull,
)
from uncertis.measurement.traceability.oot_noisy_replacement import _legendre
from uncertis.numerics.linalg import cholesky, inverse_spd, solve_spd

__all__ = [
    "CompetingWeibullFit",
    "CovariateWeibullFit",
    "ModeRecord",
    "competing_loglikelihood",
    "covariate_weibull_loglikelihood",
    "fit_competing_weibull",
    "fit_covariate_weibull",
    "mode_cumulative_incidence",
]

_BIG = 700.0
_NODES = 16
_TAIL = 37.0

Matrix = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-TRC-050")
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
        [EQ-MEAS-TRC-050]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


# ------------------------------------------------------ shared maximization


@_equation("EQ-MEAS-TRC-050")
def _central_hessian(
    evaluate: Callable[[Sequence[float]], tuple[float, list[float]]],
    theta: Sequence[float],
) -> Matrix:
    """Return the Hessian from central differences of the analytic scores.

    Args:
        evaluate: Maps a parameter vector to ``(log-likelihood, scores)``.
        theta: Parameter vector.

    Returns:
        The symmetrized matrix of central differences of the scores with
        step ``1e-5``.

    References:
        [EQ-MEAS-TRC-050]. Numerical differentiation of the scores.

    """
    p = len(theta)
    h = 1e-5
    rows: list[list[float]] = []
    for j in range(p):
        up = list(theta)
        dn = list(theta)
        up[j] += h
        dn[j] -= h
        gu = evaluate(up)[1]
        gd = evaluate(dn)[1]
        rows.append([(a - b) / (2.0 * h) for a, b in zip(gu, gd, strict=True)])
    return tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(p)) for i in range(p)
    )


@_equation("EQ-MEAS-TRC-050")
@_equation("EQ-MEAS-TRC-051")
def _maximize(
    evaluate: Callable[[Sequence[float]], tuple[float, list[float]]],
    theta0: Sequence[float],
    *,
    max_iter: int = 200,
) -> tuple[list[float], float, list[float], bool]:
    """Maximize a log-likelihood by damped Newton iteration.

    Args:
        evaluate: Maps a parameter vector to ``(log-likelihood, scores)``.
        theta0: Starting vector.
        max_iter: Maximum number of Newton steps.

    Returns:
        ``(theta, log-likelihood, scores, converged)``. The step uses the
        Hessian of :func:`_central_hessian` when minus the Hessian is
        positive definite and a short gradient step otherwise; it is halved
        until the log-likelihood does not fall, and no component moves by more
        than 3 in one step. ``converged`` is true only if the largest score
        is below ``1e-6`` when a step is refused or vanishes, or below
        ``1e-8`` after a step below ``1e-10``; a step that vanishes against
        a region where the log-likelihood cannot be evaluated is not
        convergence.

    References:
        [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-051]. Damped Newton iteration.

    """
    theta = list(theta0)
    ell, grad = evaluate(theta)
    converged = False
    for _ in range(max_iter):
        hess = _central_hessian(evaluate, theta)
        neg = tuple(tuple(-v for v in row) for row in hess)
        try:
            direction = list(solve_spd(neg, tuple(grad)))
        except ValueError:
            norm = math.sqrt(sum(g * g for g in grad))
            scale = 0.1 / (1.0 + norm)
            direction = [scale * g for g in grad]
        big = max(abs(d) for d in direction)
        if big > 3.0:
            direction = [d * 3.0 / big for d in direction]
        step = 1.0
        accepted = False
        new = (ell, grad)
        cand = theta
        for _ in range(60):
            cand = [t + step * d for t, d in zip(theta, direction, strict=True)]
            new = evaluate(cand)
            if math.isfinite(new[0]) and new[0] >= ell - 1e-13 * (1.0 + abs(ell)):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max(abs(g) for g in grad) < 1e-6
            break
        moved = max(abs(step * d) for d in direction)
        theta = cand
        ell, grad = new
        scale_t = 1.0 + sum(abs(t) for t in theta)
        if moved < 1e-13 * scale_t:
            converged = max(abs(g) for g in grad) < 1e-6
            break
        if moved < 1e-10 and max(abs(g) for g in grad) < 1e-8:
            converged = True
            break
    return theta, ell, grad, converged


@_equation("EQ-MEAS-TRC-050")
def _covariance(hess: Matrix) -> Matrix | None:
    """Return minus the inverse Hessian, or ``None`` if it is not positive.

    Args:
        hess: Hessian of the log-likelihood at the maximum.

    Returns:
        The inverse observed information, or ``None`` when minus the Hessian
        is not positive definite or nearly singular (a Cholesky pivot below
        ``1e-10`` of its diagonal element).

    References:
        [EQ-MEAS-TRC-050]. Observed information.

    """
    neg = tuple(tuple(-v for v in row) for row in hess)
    try:
        lower = cholesky(neg)
        for i, row in enumerate(lower):
            if row[i] * row[i] < 1e-10 * neg[i][i]:
                return None
        return tuple(tuple(r) for r in inverse_spd(neg))
    except ValueError:
        return None


# ------------------------------------------------------ covariates (AFT)


@_equation("EQ-MEAS-TRC-050")
def _prepare(
    records: Sequence[IntervalOotRecord],
    covariates: Sequence[Sequence[float]],
) -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, ...]],
]:
    """Validate and unpack records and covariates.

    Args:
        records: Interval records.
        covariates: One covariate vector per record, all of the same length.

    Returns:
        ``(bounds, z)`` with ``(lower, upper, log lower, log upper)`` per
        record and the covariate vectors as float tuples.

    Raises:
        ValueError: If there are no records, the lengths differ, a covariate
            vector is empty or ragged or has a non-finite entry.

    References:
        [EQ-MEAS-TRC-050]. No mathematical equation is evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    if len(covariates) != len(records):
        raise ValueError("one covariate vector per record is required")
    z = [
        tuple(require_finite_real(v, name="covariate") for v in row)
        for row in covariates
    ]
    k = len(z[0])
    if k < 1 or any(len(row) != k for row in z):
        raise ValueError("covariate vectors must be non-empty and of equal length")
    bounds = [
        (
            r.lower,
            r.upper,
            math.log(r.lower) if r.lower > 0.0 else -math.inf,
            math.log(r.upper) if not math.isinf(r.upper) else math.inf,
        )
        for r in records
    ]
    return bounds, z


@_equation("EQ-MEAS-TRC-050")
def _aft_eval(
    bounds: Sequence[tuple[float, float, float, float]],
    z: Sequence[tuple[float, ...]],
    theta: Sequence[float],
) -> tuple[float, list[float]]:
    """Return the log-likelihood and scores in ``(mu, gamma, rho)``.

    Args:
        bounds: Record bounds with their logarithms.
        z: Covariate vectors.
        theta: ``(mu, gamma_1, ..., gamma_k, rho)`` with ``rho = log beta``.

    Returns:
        ``(ell, scores)``; for a record with ``mu_i = mu + z_i' gamma`` the
        scores are ``d ell_i / d mu_i`` times ``(1, z_i)`` and
        ``d ell_i / d rho`` (derived here from the scores of
        :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`).

    References:
        [EQ-MEAS-TRC-050].

    """
    k = len(theta) - 2
    beta = math.exp(theta[-1])
    ell = 0.0
    g = [0.0] * (k + 2)
    for (lo, hi, log_lo, log_hi), row in zip(bounds, z, strict=True):
        mu_i = theta[0] + sum(c * v for c, v in zip(theta[1 : 1 + k], row, strict=True))
        a, d_mu, d_rho = _term(lo, hi, log_lo, log_hi, mu_i, beta)
        ell += a
        g[0] += d_mu
        for j in range(k):
            g[1 + j] += d_mu * row[j]
        g[-1] += d_rho
    return ell, g


@_equation("EQ-MEAS-TRC-050")
@_scientific_method(
    "uncertis.covariate_weibull_loglikelihood",
    operation="measurement.traceability.covariate_weibull_likelihood",
)
def covariate_weibull_loglikelihood(
    records: Sequence[IntervalOotRecord],
    covariates: Sequence[Sequence[float]],
    eta: float,
    beta: float,
    coefficients: Sequence[float],
) -> float:
    """Return the log-likelihood of the accelerated-failure-time Weibull model.

    Record ``i`` has the scale ``eta_i = eta exp(z_i' gamma)`` and the shape
    ``beta``: ``log(S(L) - S(R))`` for an interval, ``log f(t)`` for an exact
    time and ``log S(L)`` for a right-censored record, with
    ``S(t) = exp(-(t / eta_i)^beta)`` [EQ-MEAS-TRC-050].

    Args:
        records: Interval records.
        covariates: One covariate vector per record.
        eta: Positive scale at ``z = 0``.
        beta: Positive shape.
        coefficients: The coefficients ``gamma``, one per covariate.

    Returns:
        The log-likelihood; with all coefficients zero it equals
        :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`.

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-050].

    """
    bounds, z = _prepare(records, covariates)
    gam = [require_finite_real(c, name="coefficient") for c in coefficients]
    if len(gam) != len(z[0]):
        raise ValueError("one coefficient per covariate is required")
    theta = [math.log(_positive(eta, "eta")), *gam, math.log(_positive(beta, "beta"))]
    return _aft_eval(bounds, z, theta)[0]


@dataclass(frozen=True)
class CovariateWeibullFit:
    """Maximum-likelihood fit of the accelerated-failure-time Weibull model.

    Args:
        eta: Scale at ``z = 0`` (``exp(mu)``).
        beta: Shape.
        coefficients: The coefficients ``gamma`` (log time ratios).
        loglik: Log-likelihood at the maximum.
        covariance: Inverse observed information over the free parameters
            embedded in ``(mu, gamma_1, ..., gamma_k, log beta)`` with zero
            rows and columns for held coefficients, or ``None`` when it is
            not positive definite.
        free: For each coefficient whether it was estimated.
        n_exact: Records with an exactly known time.
        n_interval: Records with a finite interval.
        n_censored: Right-censored records.
        gradient_norm: Largest absolute score over the free parameters.
        converged: Whether the Newton iteration converged.

    References:
        [EQ-MEAS-TRC-050]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    coefficients: tuple[float, ...]
    loglik: float
    covariance: Matrix | None
    free: tuple[bool, ...]
    n_exact: int
    n_interval: int
    n_censored: int
    gradient_norm: float
    converged: bool

    @_equation("EQ-MEAS-TRC-050")
    def standard_errors(self) -> tuple[float, ...] | None:
        """Return the asymptotic standard errors of the coefficients.

        Returns:
            One standard error per coefficient, zero for a held one, or
            ``None`` when the covariance is not available.

        References:
            [EQ-MEAS-TRC-050]. Square roots of the diagonal of the inverse
            observed information.

        """
        if self.covariance is None:
            return None
        k = len(self.coefficients)
        return tuple(
            math.sqrt(max(self.covariance[1 + j][1 + j], 0.0)) for j in range(k)
        )

    @_equation("EQ-MEAS-TRC-050")
    def scale(self, covariate: Sequence[float]) -> float:
        """Return the scale ``eta exp(z' gamma)`` for a covariate vector.

        Args:
            covariate: One value per coefficient.

        Returns:
            The Weibull scale of an instrument with these covariates.

        Raises:
            ValueError: If the length is wrong or a value is not finite.

        References:
            [EQ-MEAS-TRC-050].

        """
        z = [require_finite_real(v, name="covariate") for v in covariate]
        if len(z) != len(self.coefficients):
            raise ValueError("one value per coefficient is required")
        return self.eta * math.exp(
            sum(c * v for c, v in zip(self.coefficients, z, strict=True))
        )

    @_equation("EQ-MEAS-TRC-050")
    def survival(self, time: float, covariate: Sequence[float]) -> float:
        """Return the in-tolerance probability ``S(t | z)``.

        Args:
            time: Non-negative time since adjustment.
            covariate: One value per coefficient.

        Returns:
            ``exp(-(t / eta_z)^beta)``.

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-050].

        """
        t = require_finite_real(time, name="time")
        if t < 0.0:
            raise ValueError("time must be non-negative")
        return math.exp(-((t / self.scale(covariate)) ** self.beta))


@_equation("EQ-MEAS-TRC-050")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_covariate_weibull",
    operation="measurement.traceability.covariate_weibull_fit",
)
def fit_covariate_weibull(
    records: Sequence[IntervalOotRecord],
    covariates: Sequence[Sequence[float]],
    *,
    fixed: Sequence[float | None] | None = None,
) -> CovariateWeibullFit:
    """Fit the accelerated-failure-time Weibull model to interval records.

    The log-likelihood of :func:`covariate_weibull_loglikelihood` is
    maximized in ``(mu, gamma, log beta)`` by damped Newton iteration on the
    analytic scores (derived here) with the Hessian from central differences
    of the scores, started from the fit without covariates and zero
    coefficients [EQ-MEAS-TRC-050].

    Args:
        records: Interval records, at least one with a finite upper bound.
        covariates: One covariate vector per record.
        fixed: Optionally one entry per coefficient: a number holds that
            coefficient at the value, ``None`` estimates it. All entries zero
            gives the fit without covariates.

    Returns:
        The fit; the likelihood-ratio statistic for held coefficients is
        twice the difference of the log-likelihoods of two fits.

    Raises:
        ValueError: If the data are inconsistent, no record has a finite upper
            bound, or ``fixed`` has the wrong length.

    References:
        [EQ-MEAS-TRC-050]; the interval-censored likelihood is the standard
        one ([REF-KLEIN-MOESCHBERGER-2003], not re-read), the scores and the
        iteration are derived here.

    """
    bounds, z = _prepare(records, covariates)
    k = len(z[0])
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
    free_idx = [0] + [1 + j for j in range(k) if held[j] is None] + [k + 1]
    full0 = [math.log(base.eta)] + [0.0 if v is None else v for v in held]
    full0.append(math.log(base.beta))

    def expand(sub: Sequence[float]) -> list[float]:
        """Return the full parameter vector from the free parameters.

        Args:
            sub: Values of the free parameters.

        Returns:
            ``(mu, gamma, rho)`` with the held coefficients filled in.

        References:
            [EQ-MEAS-TRC-050]. No mathematical equation is evaluated.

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
            [EQ-MEAS-TRC-050].

        """
        ell, g = _aft_eval(bounds, z, expand(sub))
        return ell, [g[i] for i in free_idx]

    sub0 = [full0[i] for i in free_idx]
    sub, ell, grad, converged = _maximize(evaluate, sub0)
    full = expand(sub)
    cov_sub = _covariance(_central_hessian(evaluate, sub))
    cov: Matrix | None = None
    if cov_sub is not None:
        m = k + 2
        rows = [[0.0] * m for _ in range(m)]
        for a, ia in enumerate(free_idx):
            for b, ib in enumerate(free_idx):
                rows[ia][ib] = cov_sub[a][b]
        cov = tuple(tuple(r) for r in rows)
    return CovariateWeibullFit(
        eta=math.exp(full[0]),
        beta=math.exp(full[-1]),
        coefficients=tuple(full[1 : 1 + k]),
        loglik=ell,
        covariance=cov,
        free=tuple(v is None for v in held),
        n_exact=n_exact,
        n_interval=n_int,
        n_censored=n_cens,
        gradient_norm=max(abs(g) for g in grad),
        converged=converged,
    )


# ------------------------------------------------------ several failure modes


@dataclass(frozen=True)
class ModeRecord:
    """Interval record that also names the failure mode that was found.

    Args:
        lower: Last check at which the instrument was in tolerance (``0``
            when it was out of tolerance at the first check).
        upper: Check at which it was found out of tolerance, ``inf`` when it
            was still in tolerance at ``lower``, or equal to ``lower`` for an
            exactly known time.
        mode: Index (from zero) of the mode that was found, or ``None`` when
            the mode is not known or the record is right censored.

    Raises:
        ValueError: If the bounds are invalid as for
            :class:`uncertis.measurement.traceability.oot_interval_brownian.IntervalOotRecord`,
            the mode is negative, or a right-censored record names a mode.

    References:
        [EQ-MEAS-TRC-051]. No mathematical equation is evaluated.

    """

    lower: float
    upper: float
    mode: int | None = None

    @_equation("EQ-MEAS-TRC-051")
    def __post_init__(self) -> None:
        """Validate the bounds and the mode.

        Raises:
            ValueError: If the record is invalid.

        References:
            [EQ-MEAS-TRC-051]. No mathematical equation is evaluated.

        """
        checked = IntervalOotRecord(self.lower, self.upper)
        object.__setattr__(self, "lower", checked.lower)
        object.__setattr__(self, "upper", checked.upper)
        if self.mode is not None:
            if isinstance(self.mode, bool) or not isinstance(self.mode, int):
                raise ValueError("mode must be an integer or None")
            if self.mode < 0:
                raise ValueError("mode must be non-negative")
            if math.isinf(self.upper):
                raise ValueError("a right-censored record cannot name a mode")


@_equation("EQ-MEAS-TRC-051")
def _active(
    etas: Sequence[float], betas: Sequence[float]
) -> tuple[list[int], list[float], list[float]]:
    """Return the modes with a positive hazard and their ``(mu, rho)``.

    Args:
        etas: Scale of every mode; ``inf`` marks zero hazard.
        betas: Shape of every mode (ignored for zero hazard).

    Returns:
        ``(modes, mu, rho)`` for the modes with a finite scale.

    Raises:
        ValueError: If the lengths differ, there is no mode, a finite scale or
            its shape is not positive.

    References:
        [EQ-MEAS-TRC-051]. No mathematical equation is evaluated.

    """
    if len(etas) != len(betas) or not etas:
        raise ValueError("etas and betas must match and be non-empty")
    modes: list[int] = []
    mu: list[float] = []
    rho: list[float] = []
    for m, (e, b) in enumerate(zip(etas, betas, strict=True)):
        if math.isinf(e) and e > 0.0:
            continue
        modes.append(m)
        mu.append(math.log(_positive(e, "eta")))
        rho.append(math.log(_positive(b, "beta")))
    return modes, mu, rho


@_equation("EQ-MEAS-TRC-051")
def _hazard_parts(
    x: float, mu: Sequence[float], beta: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Return ``w_j = x - mu_j`` and ``a_j = exp(beta_j w_j)`` at ``t = e^x``.

    Args:
        x: Natural log of the time.
        mu: Log scales of the active modes.
        beta: Shapes of the active modes.

    Returns:
        ``(w, a)``; ``a_j`` is the cumulative hazard ``(t / eta_j)^beta_j`` of
        mode ``j`` (the exponent is capped at 700).

    References:
        [EQ-MEAS-TRC-051].

    """
    w = [x - m for m in mu]
    a = [math.exp(min(b * v, _BIG)) for b, v in zip(beta, w, strict=True)]
    return w, a


@_equation("EQ-MEAS-TRC-051")
def _chaz_grad(
    w: Sequence[float], a: Sequence[float], beta: Sequence[float], sign: float
) -> list[float]:
    """Return ``sign`` times the scores of ``-H`` in ``(mu, rho)``.

    Args:
        w: ``x - mu_j`` per active mode.
        a: ``a_j`` per active mode.
        beta: Shapes.
        sign: Multiplier.

    Returns:
        ``sign * (beta_j a_j for mu_j, -beta_j w_j a_j for rho_j)``, the
        derivatives of ``-sign H`` with ``H = sum a_j``.

    References:
        [EQ-MEAS-TRC-051].

    """
    k = len(a)
    out = [0.0] * (2 * k)
    for j in range(k):
        out[j] = sign * beta[j] * a[j]
        out[k + j] = -sign * beta[j] * w[j] * a[j]
    return out


@_equation("EQ-MEAS-TRC-052")
def _panels(
    x_lo: float, x_hi: float, step: float, cap: float
) -> list[tuple[float, float]]:
    """Return panels from ``x_hi`` downwards with geometrically growing width.

    Args:
        x_lo: Lower end.
        x_hi: Upper end.
        step: First panel width.
        cap: Largest panel width.

    Returns:
        Panels ``(a, b)`` covering ``[x_lo, x_hi]``; the width starts at
        ``step`` for two panels and then doubles up to ``cap``.

    References:
        [EQ-MEAS-TRC-052]. No mathematical equation is evaluated.

    """
    panels: list[tuple[float, float]] = []
    top = x_hi
    width = step
    count = 0
    while top > x_lo:
        bottom = max(x_lo, top - width)
        if top - bottom < 1e-14 * (1.0 + abs(top)):
            break
        panels.append((bottom, top))
        top = bottom
        count += 1
        if count >= 2:
            width = min(width * 2.0, cap)
    return panels


@_equation("EQ-MEAS-TRC-051")
@_equation("EQ-MEAS-TRC-052")
def _mode_mass(
    lo: float,
    hi: float,
    m: int,
    mu: Sequence[float],
    beta: Sequence[float],
) -> tuple[float, list[float]]:
    """Return ``integral_L^R h_m S dt`` and its scores by Gauss-Legendre rules.

    The integral is taken in ``x = log t``, where the integrand
    ``beta_m exp(beta_m (x - mu_m)) exp(-H)`` is smooth; for ``L = 0`` it
    starts at ``log R - 37 / beta_m`` (a mass below ``e^-37`` of the
    power-law part). Panels start at width ``1 / max beta`` and grow by
    doubling up to ``4 / beta_m``. The scores are the integrals of the
    integrand times the scores of its logarithm (derived here).

    Args:
        lo: Lower bound ``L`` (zero allowed).
        hi: Finite upper bound ``R``.
        m: Index of the mode among the active modes.
        mu: Log scales of the active modes.
        beta: Shapes of the active modes.

    Returns:
        ``(I, dI)`` with ``dI`` the derivatives of ``I`` in
        ``(mu_1..mu_K, rho_1..rho_K)`` (``rho = log beta``).

    References:
        [EQ-MEAS-TRC-051], [EQ-MEAS-TRC-052].

    """
    k = len(mu)
    x_hi = math.log(hi)
    x_lo = math.log(lo) if lo > 0.0 else x_hi - _TAIL / beta[m]
    nodes, weights = _legendre(_NODES)
    total = 0.0
    grad = [0.0] * (2 * k)
    for left, right in _panels(x_lo, x_hi, 1.0 / max(beta), 4.0 / beta[m]):
        half = 0.5 * (right - left)
        mid = 0.5 * (right + left)
        for node, wt in zip(nodes, weights, strict=True):
            x = mid + half * node
            w, a = _hazard_parts(x, mu, beta)
            log_g = math.log(beta[m]) + beta[m] * w[m] - sum(a)
            g = wt * half * math.exp(log_g)
            total += g
            for j in range(k):
                grad[j] += g * beta[j] * a[j]
                grad[k + j] -= g * beta[j] * w[j] * a[j]
            grad[m] -= g * beta[m]
            grad[k + m] += g * (1.0 + beta[m] * w[m])
    return total, grad


@_equation("EQ-MEAS-TRC-051")
def _competing_term(
    lo: float,
    hi: float,
    mode: int | None,
    mu: Sequence[float],
    beta: Sequence[float],
) -> tuple[float, list[float]]:
    """Return the log-likelihood of one record and its scores.

    Args:
        lo: Lower bound.
        hi: Upper bound (may be ``inf``).
        mode: Index of the mode among the active modes, or ``None``.
        mu: Log scales of the active modes.
        beta: Shapes of the active modes.

    Returns:
        ``(ell, scores)`` in ``(mu_1..mu_K, rho_1..rho_K)``. Right censored:
        ``-H(L)``. Exact time: ``log h_m(t) - H(t)`` (``log sum_j h_j(t) -
        H(t)`` when the mode is unknown). Interval with unknown mode:
        ``-H(L) + log(1 - exp(-D))``, ``D = H(R) - H(L)``. Interval with a
        known mode: ``log integral_L^R h_m S dt`` (derived here).

    References:
        [EQ-MEAS-TRC-051].

    """
    k = len(mu)
    if lo == hi:
        x = math.log(lo)
        w, a = _hazard_parts(x, mu, beta)
        grad = _chaz_grad(w, a, beta, 1.0)
        log_h = [math.log(b) - x + b * v for b, v in zip(beta, w, strict=True)]
        if mode is not None:
            grad[mode] -= beta[mode]
            grad[k + mode] += 1.0 + beta[mode] * w[mode]
            return log_h[mode] - sum(a), grad
        top = max(log_h)
        shares = [math.exp(v - top) for v in log_h]
        norm = sum(shares)
        for j in range(k):
            pj = shares[j] / norm
            grad[j] -= pj * beta[j]
            grad[k + j] += pj * (1.0 + beta[j] * w[j])
        return top + math.log(norm) - sum(a), grad
    if math.isinf(hi):
        w, a = _hazard_parts(math.log(lo), mu, beta)
        return -sum(a), _chaz_grad(w, a, beta, 1.0)
    if mode is not None:
        mass, dmass = _mode_mass(lo, hi, mode, mu, beta)
        if mass <= 0.0:
            return -math.inf, [0.0] * (2 * k)
        return math.log(mass), [v / mass for v in dmass]
    x_r = math.log(hi)
    w_r, a_r = _hazard_parts(x_r, mu, beta)
    if lo > 0.0:
        x_l = math.log(lo)
        w_l, a_l = _hazard_parts(x_l, mu, beta)
        delta = sum(
            al * math.expm1(min(b * (x_r - x_l), _BIG))
            for al, b in zip(a_l, beta, strict=True)
        )
    else:
        w_l = [0.0] * k
        a_l = [0.0] * k
        delta = sum(a_r)
    if delta <= 0.0:
        return -math.inf, [0.0] * (2 * k)
    log_mass = math.log(-math.expm1(-delta)) if delta < _BIG else 0.0
    ell = -sum(a_l) + log_mass
    inv = 1.0 / math.expm1(min(delta, _BIG))
    grad = _chaz_grad(w_l, a_l, beta, 1.0)
    for j in range(k):
        d_mu = -beta[j] * (a_r[j] - a_l[j])
        d_rho = beta[j] * (w_r[j] * a_r[j] - w_l[j] * a_l[j])
        grad[j] += d_mu * inv
        grad[k + j] += d_rho * inv
    return ell, grad


@_equation("EQ-MEAS-TRC-051")
def _competing_eval(
    groups: Sequence[tuple[float, float, int | None, int]],
    theta: Sequence[float],
) -> tuple[float, list[float]]:
    """Return the log-likelihood and scores over grouped records.

    Args:
        groups: ``(lower, upper, active mode index or None, count)``.
        theta: ``(mu_1..mu_K, rho_1..rho_K)``.

    Returns:
        ``(ell, scores)`` summed with the counts.

    References:
        [EQ-MEAS-TRC-051].

    """
    k = len(theta) // 2
    mu = list(theta[:k])
    beta = [math.exp(r) for r in theta[k:]]
    ell = 0.0
    grad = [0.0] * (2 * k)
    for lo, hi, mode, n in groups:
        a, g = _competing_term(lo, hi, mode, mu, beta)
        if a == -math.inf:
            return -math.inf, [0.0] * (2 * k)
        ell += n * a
        for i in range(2 * k):
            grad[i] += n * g[i]
    return ell, grad


@_equation("EQ-MEAS-TRC-051")
def _group_modes(
    records: Sequence[ModeRecord], position: dict[int, int]
) -> list[tuple[float, float, int | None, int]]:
    """Group identical records and map modes to active positions.

    Args:
        records: Mode records.
        position: Map from mode index to its place among the active modes.

    Returns:
        ``(lower, upper, position or None, count)``.

    Raises:
        ValueError: If there are no records.
        KeyError: If a record names a mode that has no hazard.

    References:
        [EQ-MEAS-TRC-051]. No mathematical equation is evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    counts: dict[tuple[float, float, int | None], int] = {}
    for r in records:
        mode = None if r.mode is None else position[r.mode]
        key = (r.lower, r.upper, mode)
        counts[key] = counts.get(key, 0) + 1
    return [
        (lo, hi, m, n)
        for (lo, hi, m), n in sorted(
            counts.items(),
            key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2]),
        )
    ]


@_equation("EQ-MEAS-TRC-051")
@_scientific_method(
    "uncertis.competing_loglikelihood",
    operation="measurement.traceability.competing_mode_likelihood",
)
def competing_loglikelihood(
    records: Sequence[ModeRecord],
    etas: Sequence[float],
    betas: Sequence[float],
) -> float:
    """Return the log-likelihood of independent latent Weibull modes.

    With ``H(t) = sum_j (t / eta_j)^beta_j``, ``S = exp(-H)`` and the hazard
    ``h_m(t) = (beta_m / t)(t / eta_m)^beta_m`` of mode ``m``, a record
    contributes ``log integral_L^R h_m S dt`` for an interval with known mode
    ``m``, ``log(S(L) - S(R))`` for an interval of unknown mode,
    ``log (h_m S)(t)`` (``log (h S)(t)`` if unknown) for an exact time and
    ``log S(L)`` for a right-censored record [EQ-MEAS-TRC-051]. A scale of
    ``inf`` is a mode with zero hazard.

    Args:
        records: Mode records.
        etas: Scale of each mode (``inf`` for zero hazard).
        betas: Shape of each mode.

    Returns:
        The log-likelihood; ``-inf`` if a record names a mode of zero hazard.

    Raises:
        ValueError: If a parameter is invalid, a record names a mode outside
            the list, or there are no records.

    References:
        [EQ-MEAS-TRC-051].

    """
    modes, mu, rho = _active(etas, betas)
    n_modes = len(etas)
    for r in records:
        if r.mode is not None and r.mode >= n_modes:
            raise ValueError("a record names a mode outside the list")
    position = {m: i for i, m in enumerate(modes)}
    if any(r.mode is not None and r.mode not in position for r in records):
        return -math.inf
    groups = _group_modes(records, position)
    return _competing_eval(groups, [*mu, *rho])[0]


@dataclass(frozen=True)
class CompetingWeibullFit:
    """Maximum-likelihood fit of independent latent Weibull failure modes.

    Args:
        etas: Scale of each mode; ``inf`` for a mode that no record shows.
        betas: Shape of each mode; ``nan`` for a mode that no record shows.
        loglik: Log-likelihood at the maximum.
        active: Indices of the modes with a fitted law, in the order of the
            covariance.
        covariance: Inverse observed information in
            ``(log eta_j for j in active, log beta_j for j in active)``, or
            ``None`` when it is not positive definite.
        n_events: Number of records that name each mode (exact or interval).
        n_unknown: Records of finite upper bound whose mode is unknown.
        n_censored: Right-censored records.
        gradient_norm: Largest absolute score at the solution.
        converged: Whether the Newton iteration converged.

    References:
        [EQ-MEAS-TRC-051]. No mathematical equation is evaluated.

    """

    etas: tuple[float, ...]
    betas: tuple[float, ...]
    loglik: float
    active: tuple[int, ...]
    covariance: Matrix | None
    n_events: tuple[int, ...]
    n_unknown: int
    n_censored: int
    gradient_norm: float
    converged: bool

    @_equation("EQ-MEAS-TRC-052")
    def survival(self, time: float) -> float:
        """Return the in-tolerance probability ``S(t) = exp(-H(t))``.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            The probability that no mode has occurred by ``time``.

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-052].

        """
        t = require_finite_real(time, name="time")
        if t < 0.0:
            raise ValueError("time must be non-negative")
        return math.exp(-sum((t / self.etas[m]) ** self.betas[m] for m in self.active))

    @_equation("EQ-MEAS-TRC-052")
    def cumulative_incidence(self, mode: int, time: float) -> float:
        """Return the probability of going out of tolerance by ``time`` via a mode.

        Args:
            mode: Index of the mode.
            time: Non-negative time since adjustment.

        Returns:
            ``F_m(t) = integral_0^t h_m S ds``; zero for a mode without hazard.

        Raises:
            ValueError: If the mode or the time is invalid.

        References:
            [EQ-MEAS-TRC-052].

        """
        return mode_cumulative_incidence(mode, time, self.etas, self.betas)


@_equation("EQ-MEAS-TRC-052")
@_scientific_method(
    "uncertis.mode_cumulative_incidence",
    operation="measurement.traceability.cause_specific_incidence",
)
def mode_cumulative_incidence(
    mode: int,
    time: float,
    etas: Sequence[float],
    betas: Sequence[float],
) -> float:
    """Return the cumulative incidence ``F_m(t)`` of one failure mode.

    ``F_m(t) = P(T <= t, mode = m) = integral_0^t h_m(s) S(s) ds`` with
    ``S = exp(-sum_j (s / eta_j)^beta_j)`` for independent latent Weibull
    times; the integral is Gauss-Legendre in ``log s`` [EQ-MEAS-TRC-052]. The
    sum over the modes is ``1 - S(t)``.

    Args:
        mode: Index of the mode.
        time: Positive time.
        etas: Scale of each mode (``inf`` for zero hazard).
        betas: Shape of each mode.

    Returns:
        ``F_m(t)``; zero when the mode has zero hazard.

    Raises:
        ValueError: If a parameter is invalid, the mode is outside the list
            or the time is negative or not finite.

    References:
        [EQ-MEAS-TRC-052]; derived here, with the closed form for a common
        shape as an independent check.

    """
    t = require_finite_real(time, name="time")
    if t < 0.0:
        raise ValueError("time must be non-negative")
    modes, mu, rho = _active(etas, betas)
    if isinstance(mode, bool) or not 0 <= mode < len(etas):
        raise ValueError("mode is outside the list")
    if mode not in modes or t == 0.0:
        return 0.0
    beta = [math.exp(r) for r in rho]
    return _mode_mass(0.0, t, modes.index(mode), mu, beta)[0]


@_equation("EQ-MEAS-TRC-030")
@_equation("EQ-MEAS-TRC-051")
def _competing_start(records: Sequence[ModeRecord], mode: int) -> tuple[float, float]:
    """Return a starting ``(log eta, beta)`` for one mode.

    Args:
        records: Mode records.
        mode: Mode index.

    Returns:
        The interval-censored Weibull fit that treats the records of the
        mode as intervals and every other record as censored at its lower
        bound, or ``(log mean time, 1)`` if that fit does not exist.

    References:
        [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-051].

    """
    proxy: list[IntervalOotRecord] = []
    for r in records:
        if r.mode == mode or (r.mode is None and not math.isinf(r.upper)):
            proxy.append(IntervalOotRecord(r.lower, r.upper))
        elif r.lower > 0.0:
            proxy.append(IntervalOotRecord(r.lower, math.inf))
    try:
        fit = fit_interval_weibull(proxy)
        return math.log(fit.eta), fit.beta
    except ValueError:
        times = [
            (r.lower + r.upper) / 2.0 if not math.isinf(r.upper) else r.lower
            for r in records
        ]
        events = max(1, sum(1 for r in records if r.mode == mode))
        return math.log(max(sum(times), 1e-300) / events), 1.0


@_equation("EQ-MEAS-TRC-051")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_competing_weibull",
    operation="measurement.traceability.competing_mode_fit",
)
def fit_competing_weibull(
    records: Sequence[ModeRecord], n_modes: int
) -> CompetingWeibullFit:
    """Fit independent latent Weibull laws to cause-specific interval records.

    The log-likelihood of :func:`competing_loglikelihood` is maximized in
    ``(log eta_m, log beta_m)`` of the modes that at least one record names
    by damped Newton iteration on the analytic scores (derived here) with the
    Hessian from central differences of the scores. A mode that no record
    names has zero hazard in the fit (``eta = inf``, ``beta = nan``); with
    one mode left the fit is that of
    :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`
    for the records of the mode and the censored rest [EQ-MEAS-TRC-051].

    Args:
        records: Mode records; at least one with a finite upper bound.
        n_modes: Number of modes (at least one).

    Returns:
        The fit.

    Raises:
        ValueError: If there are no records, a record names a mode outside
            ``range(n_modes)``, or no record has a finite upper bound.

    References:
        [EQ-MEAS-TRC-051]; the cause-specific interval likelihood and its
        scores are derived here ([REF-KLEIN-MOESCHBERGER-2003] gives the
        competing-risks likelihood in the same form, not re-read).

    """
    if not records:
        raise ValueError("at least one record is required")
    if isinstance(n_modes, bool) or not isinstance(n_modes, int) or n_modes < 1:
        raise ValueError("n_modes must be a positive integer")
    if any(r.mode is not None and r.mode >= n_modes for r in records):
        raise ValueError("a record names a mode outside range(n_modes)")
    n_events = [0] * n_modes
    for r in records:
        if r.mode is not None:
            n_events[r.mode] += 1
    n_unknown = sum(1 for r in records if r.mode is None and not math.isinf(r.upper))
    n_cens = sum(1 for r in records if math.isinf(r.upper))
    if sum(n_events) + n_unknown < 1:
        raise ValueError("at least one record with a finite upper bound is required")
    active = [m for m in range(n_modes) if n_events[m] > 0]
    if not active:
        raise ValueError("at least one record must name a mode")
    position = {m: i for i, m in enumerate(active)}
    groups = _group_modes(records, position)
    theta0: list[float] = []
    rho0: list[float] = []
    for m in active:
        mu_m, beta_m = _competing_start(records, m)
        theta0.append(mu_m)
        rho0.append(math.log(beta_m))
    theta0.extend(rho0)

    def evaluate(theta: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores of the active modes.

        Args:
            theta: ``(mu, rho)`` of the active modes.

        Returns:
            ``(ell, scores)``.

        References:
            [EQ-MEAS-TRC-051].

        """
        return _competing_eval(groups, theta)

    theta, ell, grad, converged = _maximize(evaluate, theta0)
    k = len(active)
    cov = _covariance(_central_hessian(evaluate, theta))
    etas = [math.inf] * n_modes
    betas = [math.nan] * n_modes
    for i, m in enumerate(active):
        etas[m] = math.exp(theta[i])
        betas[m] = math.exp(theta[k + i])
    return CompetingWeibullFit(
        etas=tuple(etas),
        betas=tuple(betas),
        loglik=ell,
        active=tuple(active),
        covariance=cov,
        n_events=tuple(n_events),
        n_unknown=n_unknown,
        n_censored=n_cens,
        gradient_norm=max(abs(g) for g in grad),
        converged=converged,
    )
