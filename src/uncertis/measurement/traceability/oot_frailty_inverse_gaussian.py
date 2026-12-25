"""Inverse Gaussian shared frailty for interval-censored records.

A companion of :mod:`uncertis.measurement.traceability.oot_frailty_imperfect`, which
keeps the shared frailty of a group (a lot, a laboratory, a site) gamma. Here the
frailty ``Z`` has an inverse Gaussian law of mean one and variance ``theta`` (density
``(2 pi theta z^3)^(-1/2) exp(-(z - 1)^2 / (2 theta z))``); given ``Z`` the times of a
group are independent Weibull with the cumulative hazard ``Z (t / eta)^beta``. A record
says that the crossing lies in ``(L, R]`` (``R = inf``: still in tolerance at ``L``;
``L = R``: an exactly known time).

What is derived here (and checked), what is classical and not read, and what
each test checks:

- The Laplace transform ``E exp(-s Z) = exp((1 - sqrt(1 + 2 theta s)) /
  theta)`` of the inverse Gaussian law is classical and was not read; the
  tests check it against a numerical integral of the density, and the
  derived formulas of the next point against integrals of
  ``z^k exp(-s z)`` times the density [EQ-MEAS-TRC-120].
- Derived here: ``E[Z^k exp(-s Z)] = (-1)^k phi^(k)(s) = phi(s) p_k(u)`` with
  ``u = (1 + 2 theta s)^(-1/2)`` and a polynomial ``p_k`` with positive
  coefficients, ``p_k(u) = sum_m a_(k,m) theta^m u^(k+m)`` and
  ``a_(k,m) = (k + m - 1)! / (m! (k - m - 1)! 2^m)`` (``p_0 = 1``), which
  follows from the recursion ``p_(k+1) = u p_k + theta u^3 p_k'``. The
  closed form is checked against that recursion and against the integrals.
  The derivative in ``s`` is ``-E[Z^(k+1) exp(-s Z)]``, and the derivative in
  ``theta`` is ``phi (2 s^2 / (w (1 + w)^2) p_k + d p_k / d theta)`` with
  ``w = sqrt(1 + 2 theta s)``.
- Derived here: the marginal likelihood of a group by the same
  difference-of-exponentials expansion as the gamma module (``2^m`` signed
  terms for ``m`` finite intervals) with ``E[Z^k exp(-s Z)]`` in place of the
  gamma Laplace transform, and the analytic scores in ``(log eta, log beta,
  log theta)`` [EQ-MEAS-TRC-121]. The tests compare the likelihood with the
  integral over the frailty of the product of the conditional record terms,
  the single-record closed forms, the interval-censored Weibull likelihood
  for ``theta -> 0`` and the scores with central differences.
- :func:`fit_inverse_gaussian_frailty` maximizes the likelihood from three
  starts, reports the boundary ``theta = 0`` as in the gamma module and
  reports convergence only when every score is small, the information is
  positive definite and the variance is not within 1e-3 (in the log) of an
  edge of the search range [EQ-MEAS-TRC-122]. It says how many starts agree.
- :func:`compare_frailty_laws` fits the gamma and the inverse Gaussian
  frailty to the same records and reports the log-likelihoods and the
  marginal survival of a new instrument under each, without a test between
  the two non-nested laws [EQ-MEAS-TRC-123].
- :func:`fit_gamma_frailty_covariate` is the gamma frailty whose variance
  depends on a covariate of the group, ``log theta_g = a + b x_g``; its
  scores are those of the gamma module, with ``d / d a = sum_g s_g`` and
  ``d / d b = sum_g x_g s_g`` for the score ``s_g`` of ``log theta_g``
  (chain rule, derived here) [EQ-MEAS-TRC-124].

Assumptions:
    Independent groups; within a group the times are conditionally
    independent given a frailty that does not depend on the checks; a
    frailty of mean one, so that ``eta`` and ``beta`` are conditional on a
    frailty of one; for the covariate model a variance that depends on a
    known covariate of the group only.

Common pitfalls:
    - The variance is only identified from groups with at least two records;
      a variance at the boundary ``theta = 0`` is reported as such
      (``at_boundary``) and is not a failure of the fit.
    - The two laws have the same mean and variance, so the two fits and their
      survival curves are close for a small ``theta``; the likelihood
      difference of :func:`compare_frailty_laws` is descriptive. The two
      models are not nested; a parametric bootstrap null distribution is
      given by :func:`uncertis.measurement.frailty_law_bootstrap_test`.
    - A group of records with finite intervals expands into ``2^m`` terms of
      alternating sign and loses digits. A group with more than sixteen finite
      intervals (a hard cap on the expansion), or whose terms cancel by more
      than nine digits, is refused. The second rule is the one that bites: on
      checks every 0.5 up to 4 with ``eta = 2`` and ``beta = 1.8`` a group
      of 8 records is evaluated (error against the integral over the frailty
      at most 2.8e-8 absolute in 40 seeded groups) and a group of 10 is mostly
      refused (36 of 40), so the practical limit is about 8 to 9 interval
      records per group. :func:`compare_frailty_laws` also runs the gamma fit,
      whose own guard (seven digits) refuses groups of about 7 or more.
    - A fit reports ``converged = False`` when a score is not small, the
      information is not positive definite, or the variance sits at an edge
      of the search range ``[1e-5, 1e3]``; the ``notes`` say which.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-120], [EQ-MEAS-TRC-121],
    [EQ-MEAS-TRC-122], [EQ-MEAS-TRC-123], [EQ-MEAS-TRC-124].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import non_negative_real as _non_negative
from uncertis.core._checks import positive_real as _positive
from uncertis.measurement.traceability.oot_covariates_modes import (
    _central_hessian,
    _covariance,
)
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    FrailtyWeibullFit,
    _Cancellation,
    _group_value,
    _prepare,
    _Prepared,
    fit_frailty_weibull,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    IntervalWeibullFit,
    _group,
    _loglik_grad,
    fit_interval_weibull,
)
from uncertis.numerics.linalg import solve_spd

__all__ = [
    "FrailtyLawComparison",
    "GammaFrailtyCovariateFit",
    "InverseGaussianFrailtyFit",
    "compare_frailty_laws",
    "fit_gamma_frailty_covariate",
    "fit_inverse_gaussian_frailty",
    "gamma_frailty_covariate_loglikelihood",
    "gamma_frailty_covariate_scores",
    "inverse_gaussian_frailty_density",
    "inverse_gaussian_frailty_loglikelihood",
    "inverse_gaussian_frailty_moment",
    "inverse_gaussian_frailty_scores",
]

_BIG = 700.0
_LAMBDA_LOW = math.log(1e-5)
_LAMBDA_HIGH = math.log(1e3)
_EDGE = 1e-3
_CANCELLATION = 1e-9
_SCORE_TOLERANCE = 1e-6
_AGREE = 1e-6
_SLOPE_THETA = 1e-5
_LN2 = math.log(2.0)

Matrix = tuple[tuple[float, ...], ...]


# ------------------------------------------- the inverse Gaussian law


@lru_cache(maxsize=512)
@_equation("EQ-MEAS-TRC-120")
def _log_coefficients(k: int) -> tuple[float, ...]:
    """Return ``log a_(k,m)`` for ``m = 0 .. k - 1`` (``(0,)`` for ``k = 0``).

    Args:
        k: Order of the moment, non-negative.

    Returns:
        ``log[(k + m - 1)! / (m! (k - m - 1)! 2^m)]``, the coefficients of the
        polynomial of [EQ-MEAS-TRC-120]; for ``k = 0`` the single value
        ``0`` (the polynomial is one).

    References:
        [EQ-MEAS-TRC-120].

    """
    if k == 0:
        return (0.0,)
    return tuple(
        math.lgamma(k + m) - math.lgamma(m + 1.0) - math.lgamma(k - m) - m * _LN2
        for m in range(k)
    )


@_equation("EQ-MEAS-TRC-120")
def _logsumexp(values: Sequence[float]) -> float:
    """Return ``log sum exp`` of a non-empty sequence.

    Args:
        values: Finite numbers.

    Returns:
        The logarithm of the sum of the exponentials, without overflow.

    References:
        [EQ-MEAS-TRC-120]. No mathematical equation is evaluated.

    """
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


@_equation("EQ-MEAS-TRC-120")
def _log_poly(k: int, theta: float, ln_u: float) -> tuple[float, float]:
    """Return ``log p_k(u)`` and the mean of ``m`` under its terms.

    Args:
        k: Order, non-negative.
        theta: Variance, positive.
        ln_u: ``log u``, with ``u = (1 + 2 theta s)^(-1/2)``.

    Returns:
        ``(log p_k, E_w[m])`` where the weights ``w_m`` are the terms
        ``a_(k,m) theta^m u^(k+m)`` divided by their sum.

    References:
        [EQ-MEAS-TRC-120].

    """
    la = _log_coefficients(k)
    ln_theta = math.log(theta)
    logs = [la[m] + m * ln_theta + (k + m) * ln_u for m in range(len(la))]
    lp = _logsumexp(logs)
    mean_m = sum(m * math.exp(v - lp) for m, v in enumerate(logs))
    return lp, mean_m


@_equation("EQ-MEAS-TRC-120")
def _pieces(k: int, theta: float, s: float) -> tuple[float, float, float]:
    """Return ``log M_k``, ``M_(k+1) / M_k`` and ``d log M_k / d theta``.

    ``M_k(s) = E[Z^k exp(-s Z)]`` for the inverse Gaussian frailty of mean one
    and variance ``theta``.

    Args:
        k: Order, non-negative.
        theta: Variance, positive.
        s: Non-negative argument.

    Returns:
        ``(log M_k, M_(k+1) / M_k, d log M_k / d theta)``; for an argument so
        large that ``2 theta s`` overflows, ``(-inf, 0, 0)``.

    References:
        [EQ-MEAS-TRC-120].

    """
    x = 2.0 * theta * s
    if not math.isfinite(x) or x > 1e300:
        return -math.inf, 0.0, 0.0
    w = math.sqrt(1.0 + x)
    ln_u = -0.5 * math.log1p(x)
    log_phi = -2.0 * s / (1.0 + w)
    d_log_phi = 2.0 * s * s / (w * (1.0 + w) ** 2)
    if k == 0:
        return log_phi, 1.0 / w, d_log_phi
    lp_k, mean_m = _log_poly(k, theta, ln_u)
    lp_next, _ = _log_poly(k + 1, theta, ln_u)
    d_log_p = mean_m / theta - (k + mean_m) * s / (w * w)
    return log_phi + lp_k, math.exp(lp_next - lp_k), d_log_phi + d_log_p


@_equation("EQ-MEAS-TRC-120")
@_scientific_method(
    "uncertis.inverse_gaussian_frailty_moment",
    operation="stats.distribution.frailty_laplace_moment",
)
def inverse_gaussian_frailty_moment(s: float, theta: float, order: int = 0) -> float:
    """Return ``E[Z^k exp(-s Z)]`` for an inverse Gaussian ``Z``.

    ``Z`` has mean one and variance ``theta``. With ``order = 0`` this is the
    Laplace transform ``exp((1 - sqrt(1 + 2 theta s)) / theta)`` (classical,
    not read); for ``order = k`` it is ``(-1)^k`` times its ``k``-th
    derivative, evaluated by the positive polynomial derived here (see
    :mod:`uncertis.measurement.traceability.oot_frailty_inverse_gaussian`).

    Args:
        s: Non-negative argument of the Laplace transform.
        theta: Positive variance of the frailty.
        order: Non-negative integer power ``k`` of the frailty.

    Returns:
        The expectation (it can underflow to zero for a large ``s``).

    Raises:
        ValueError: If ``s`` is negative, ``theta`` is not positive or
            ``order`` is not a non-negative integer.

    References:
        [EQ-MEAS-TRC-120].

    """
    arg = _non_negative(s, "s")
    var = _positive(theta, "theta")
    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise ValueError("order must be a non-negative integer")
    log_m = _pieces(order, var, arg)[0]
    return math.exp(log_m)


@_equation("EQ-MEAS-TRC-120")
@_scientific_method(
    "uncertis.inverse_gaussian_frailty_density",
    operation="stats.distribution.frailty_law_density",
)
def inverse_gaussian_frailty_density(z: float, theta: float) -> float:
    """Return the density of the inverse Gaussian law of mean one.

    Args:
        z: Point, non-negative (the density is zero at and below zero).
        theta: Positive variance.

    Returns:
        ``(2 pi theta z^3)^(-1/2) exp(-(z - 1)^2 / (2 theta z))`` (classical,
        not read; its integral, mean and variance are checked numerically in
        the tests).

    Raises:
        ValueError: If ``z`` is negative or not finite or ``theta`` is not
            positive.

    References:
        [EQ-MEAS-TRC-120].

    """
    x = _non_negative(z, "z")
    var = _positive(theta, "theta")
    if x == 0.0:
        return 0.0
    return math.exp(
        -0.5 * (math.log(2.0 * math.pi * var) + 3.0 * math.log(x))
        - (x - 2.0 + 1.0 / x) / (2.0 * var)
    )


# ----------------------------------------------------- the likelihood


@_equation("EQ-MEAS-TRC-070")
@_equation("EQ-MEAS-TRC-121")
def _signed_sums(
    prep: _Prepared, mu: float, beta: float
) -> tuple[list[float], list[float], list[float], float, float, float]:
    """Return the sums of the signed expansion of one group.

    Args:
        prep: The prepared group.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        ``(s, r, sign, log_h, d log_h / d mu, d log_h / d rho)`` with one
        ``s_S``, ``r_S = sum w H`` and sign ``(-1)^|S|`` per subset ``S`` of
        the finite intervals, as in the gamma module [EQ-MEAS-TRC-070].

    References:
        [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-121].

    """
    s0 = r0 = log_h = g_mu_h = g_rho_h = 0.0
    log_beta = math.log(beta)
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
    return s_list, r_list, signs, log_h, g_mu_h, g_rho_h


@_equation("EQ-MEAS-TRC-120")
@_equation("EQ-MEAS-TRC-121")
def _group_value_ig(
    prep: _Prepared, mu: float, beta: float, theta: float
) -> tuple[float, float, float, float]:
    """Return the marginal log-likelihood of one group and its scores.

    With ``M_k(s) = E[Z^k exp(-s Z)]`` the marginal likelihood of a group with
    ``k`` exact times is ``prod h(t_i) sum_S (-1)^|S| M_k(s_S)`` (derived
    here, as in the gamma module with another Laplace transform). Because
    every term of ``s_S`` is a cumulative hazard, ``d s / d mu = -beta s`` and
    ``d s / d rho = beta r``, and ``d M_k / d s = -M_(k+1)``.

    Args:
        prep: The prepared group.
        mu: ``log eta``.
        beta: Shape.
        theta: Frailty variance, positive.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho, d ell / d log theta)``.

    Raises:
        _Cancellation: If the alternating sum has lost more than nine digits.

    References:
        [EQ-MEAS-TRC-120], [EQ-MEAS-TRC-121].

    """
    s_list, r_list, signs, log_h, g_mu_h, g_rho_h = _signed_sums(prep, mu, beta)
    k = len(prep.exact)
    parts = [_pieces(k, theta, s) for s in s_list]
    top = max(p[0] for p in parts)
    if not math.isfinite(top):
        raise _Cancellation("the likelihood of a group underflows")
    mags = [math.exp(p[0] - top) for p in parts]
    total = math.fsum(sg * m for sg, m in zip(signs, mags, strict=True))
    if total <= _CANCELLATION * math.fsum(mags):
        raise _Cancellation(
            "the terms of a group cancel by more than nine digits; use wider "
            "intervals or fewer interval records in the group"
        )
    t_mu = math.fsum(
        sg * m * p[1] * s
        for sg, m, p, s in zip(signs, mags, parts, s_list, strict=True)
    )
    t_rho = math.fsum(
        sg * m * p[1] * r
        for sg, m, p, r in zip(signs, mags, parts, r_list, strict=True)
    )
    t_th = math.fsum(sg * m * p[2] for sg, m, p in zip(signs, mags, parts, strict=True))
    ell = log_h + top + math.log(total)
    g_mu = g_mu_h + beta * t_mu / total
    g_rho = g_rho_h - beta * t_rho / total
    g_lam = theta * t_th / total
    return ell, g_mu, g_rho, g_lam


@_equation("EQ-MEAS-TRC-121")
def _total_ig(
    preps: Sequence[_Prepared], mu: float, beta: float, theta: float
) -> tuple[float, float, float, float]:
    """Return the summed log-likelihood of the groups and its scores.

    Args:
        preps: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Frailty variance, non-negative; for zero the ordinary
            interval-censored likelihood of all the records is used and the
            score in ``log theta`` is returned as zero.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho, d ell / d log theta)``.

    References:
        [EQ-MEAS-TRC-121].

    """
    if theta == 0.0:
        flat = [rec for p in preps for rec in p.records]
        ell, g_mu, g_rho = _loglik_grad(_group(flat), mu, beta)
        return ell, g_mu, g_rho, 0.0
    ell = g_mu = g_rho = g_lam = 0.0
    for prep in preps:
        a, b, c, d = _group_value_ig(prep, mu, beta, theta)
        ell += a
        g_mu += b
        g_rho += c
        g_lam += d
    return ell, g_mu, g_rho, g_lam


@_equation("EQ-MEAS-TRC-030")
@_equation("EQ-MEAS-TRC-121")
@_scientific_method(
    "uncertis.inverse_gaussian_frailty_loglikelihood",
    operation="measurement.traceability.frailty_marginal_loglikelihood",
)
def inverse_gaussian_frailty_loglikelihood(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
) -> float:
    """Return the marginal log-likelihood with a shared inverse Gaussian frailty.

    Instruments of one group have, given an inverse Gaussian frailty ``Z`` of
    mean one and variance ``theta``, independent Weibull times with the
    cumulative hazard ``Z (t / eta)^beta``. The log-likelihood is the sum over
    groups of the log of ``E[prod_i term_i(Z)]``, evaluated by the signed
    expansion of the interval terms (derived here, see
    :func:`_group_value_ig`). For ``theta = 0`` it is the interval-censored
    log-likelihood of all the records.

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
            cancel by more than nine digits (about 10 or more interval
            records on checks every 0.5; see the module pitfalls).

    References:
        [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-121].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    var = _non_negative(theta, "theta")
    preps = _prepare(groups)
    return _total_ig(preps, math.log(scale), shape, var)[0]


@_equation("EQ-MEAS-TRC-121")
@_scientific_method(
    "uncertis.inverse_gaussian_frailty_scores",
    operation="measurement.traceability.frailty_likelihood_scores",
)
def inverse_gaussian_frailty_scores(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
) -> tuple[float, float, float]:
    """Return the scores of the marginal log-likelihood in log parameters.

    The derivatives are taken with respect to ``(log eta, log beta,
    log theta)`` (derived here, see :func:`_group_value_ig`).

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.
        theta: Positive frailty variance.

    Returns:
        The three scores.

    Raises:
        ValueError: As :func:`inverse_gaussian_frailty_loglikelihood`, and if
            ``theta`` is not positive.

    References:
        [EQ-MEAS-TRC-121].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    var = _positive(theta, "theta")
    preps = _prepare(groups)
    _, g_mu, g_rho, g_lam = _total_ig(preps, math.log(scale), shape, var)
    return g_mu, g_rho, g_lam


# ----------------------------------------------------------- the fit


@_equation("EQ-MEAS-TRC-122")
def _ascend(
    evaluate: Callable[[Sequence[float]], tuple[float, list[float]]],
    start: Sequence[float],
    *,
    max_iter: int = 80,
) -> tuple[list[float], float, list[float], bool]:
    """Maximize a log-likelihood by Newton iteration with a ridge.

    At each step minus the central-difference Hessian of the scores gets a ridge ``c I``
    (``c = 0`` if it is already positive definite, else ``1e-3, 1e-2, ...`` until it
    is), the step is limited to 3 in every component and halved until the log-likelihood
    does not fall (a fall of at most ``1e-11`` relative is accepted when the largest
    score shrinks, because near the maximum the log-likelihood is only known to about
    that precision). Unlike the iteration of
    :mod:`uncertis.measurement.traceability.oot_covariates_modes` it keeps an ascent
    direction where the log-likelihood is not concave, which is what a start at a small
    variance needs.

    Args:
        evaluate: Maps a parameter vector to ``(log-likelihood, scores)``.
        start: Starting vector.
        max_iter: Maximum number of steps.

    Returns:
        ``(x, ell, scores, stopped)`` where ``stopped`` says that the
        iteration ended because no step improved the log-likelihood or the
        step vanished, not because it ran out of steps. Whether the result
        is a maximum is decided by the caller from the scores.

    References:
        [EQ-MEAS-TRC-122]. Newton iteration with a ridge (classical, not
        read).

    """
    x = list(start)
    ell, grad = evaluate(x)
    stopped = False
    for _ in range(max_iter):
        if max(abs(g) for g in grad) < 1e-9:
            stopped = True
            break
        hess = _central_hessian(evaluate, x)
        direction: list[float] | None = None
        ridge = 0.0
        for _try in range(12):
            neg = tuple(
                tuple(-hess[i][j] + (ridge if i == j else 0.0) for j in range(len(x)))
                for i in range(len(x))
            )
            try:
                direction = list(solve_spd(neg, tuple(grad)))
                break
            except ValueError:
                ridge = 1e-3 if ridge == 0.0 else ridge * 10.0
        if direction is None:
            direction = [0.1 * g / (1.0 + abs(g)) for g in grad]
        big = max(abs(d) for d in direction)
        if big > 3.0:
            direction = [d * 3.0 / big for d in direction]
        step = 1.0
        accepted = False
        cand = x
        new = (ell, grad)
        for _half in range(50):
            cand = [a + step * d for a, d in zip(x, direction, strict=True)]
            new = evaluate(cand)
            if math.isfinite(new[0]) and (
                new[0] >= ell
                or (
                    new[0] >= ell - 1e-11 * (1.0 + abs(ell))
                    and max(abs(g) for g in new[1]) < max(abs(g) for g in grad)
                )
            ):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            stopped = True
            break
        moved = max(abs(step * d) for d in direction)
        x = cand
        ell, grad = new
        if moved < 1e-13 * (1.0 + sum(abs(a) for a in x)):
            stopped = True
            break
    return x, ell, grad, stopped


@_equation("EQ-MEAS-TRC-122")
def _multistart(
    evaluate: Callable[[Sequence[float]], tuple[float, list[float]]],
    starts: Sequence[Sequence[float]],
) -> tuple[tuple[list[float], float, list[float], bool], int, int]:
    """Run the damped Newton iteration from several starts.

    Args:
        evaluate: Maps a parameter vector to ``(log-likelihood, scores)``.
        starts: Starting vectors.

    Returns:
        ``(best, n_run, n_agree)``: the run with the largest log-likelihood,
        the number of starts that gave a finite log-likelihood and the number
        of those whose log-likelihood is within ``1e-6`` of the best.

    Raises:
        ValueError: If no start has a finite log-likelihood.

    References:
        [EQ-MEAS-TRC-122].

    """
    results: list[tuple[list[float], float, list[float], bool]] = []
    for start in starts:
        if not math.isfinite(evaluate(start)[0]):
            continue
        cand = _ascend(evaluate, start)
        if math.isfinite(cand[1]):
            results.append(cand)
    if not results:
        raise ValueError("the likelihood cannot be evaluated at the start")
    best = max(results, key=lambda c: c[1])
    n_agree = sum(1 for c in results if abs(c[1] - best[1]) <= _AGREE)
    return best, len(results), n_agree


@dataclass(frozen=True)
class InverseGaussianFrailtyFit:
    """Maximum-likelihood Weibull fit with a shared inverse Gaussian frailty.

    Args:
        eta: Conditional Weibull scale (given a frailty of one).
        beta: Conditional shape.
        theta: Frailty variance; ``0`` at the boundary.
        loglik: Marginal log-likelihood at the solution.
        covariance: Inverse observed information in ``(log eta, log beta,
            log theta)`` (``2 x 2`` in ``(log eta, log beta)`` when ``theta``
            is held or at the boundary), or ``None`` when it is not positive
            definite.
        loglik_no_frailty: Log-likelihood of the fit without frailty.
        at_boundary: Whether the maximum is at ``theta = 0``.
        theta_held: Whether ``theta`` was given and not estimated.
        n_groups: Number of groups.
        n_records: Number of records.
        gradient_norm: Largest absolute score at the solution (in the
            parameters that were estimated).
        converged: ``True`` only if every score is below ``1e-6``, the
            information is positive definite and the variance is not within
            1e-3 (in the log) of an edge of the search range; at the boundary
            also if the slope of the log-likelihood in ``theta`` at zero could
            be evaluated and is not positive.
        n_starts: Number of starts that gave a finite log-likelihood.
        n_agree: Number of those starts that reached the best log-likelihood
            within ``1e-6``.
        boundary_slope: At the boundary, ``d ell / d theta`` at ``theta =
            1e-5`` with the other parameters of the fit without frailty
            (the one-sided slope at zero up to ``O(1e-5)``), else ``None``.
        notes: Plain statements about the fit that a user should read.

    References:
        [EQ-MEAS-TRC-122]. No mathematical equation is evaluated.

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
    n_starts: int
    n_agree: int
    boundary_slope: float | None
    notes: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-TRC-122")
    def lr_statistic(self) -> float:
        """Return twice the log-likelihood gain over the model without frailty.

        Returns:
            ``2 (loglik - loglik_no_frailty)``, never negative.

        References:
            [EQ-MEAS-TRC-122]. No mathematical equation is evaluated.

        """
        return max(2.0 * (self.loglik - self.loglik_no_frailty), 0.0)

    @_equation("EQ-MEAS-TRC-121")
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
            [EQ-MEAS-TRC-121].

        """
        t = _non_negative(time, "time")
        z = _non_negative(frailty, "frailty")
        return math.exp(-z * (t / self.eta) ** self.beta)

    @_equation("EQ-MEAS-TRC-120")
    def survival(self, time: float) -> float:
        """Return the marginal in-tolerance probability of a new instrument.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``exp((1 - sqrt(1 + 2 theta H(t))) / theta)`` with ``H = (t /
            eta)^beta``, and ``exp(-H)`` for ``theta = 0`` (the Laplace
            transform at ``H``, derived in [EQ-MEAS-TRC-120]).

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-120].

        """
        t = _non_negative(time, "time")
        h = (t / self.eta) ** self.beta
        if self.theta == 0.0:
            return math.exp(-h)
        return math.exp(-2.0 * h / (1.0 + math.sqrt(1.0 + 2.0 * self.theta * h)))


@_equation("EQ-MEAS-TRC-121")
def _flat(preps: Sequence[_Prepared]) -> list[IntervalOotRecord]:
    """Return all the records of the prepared groups.

    Args:
        preps: Prepared groups.

    Returns:
        The records in group order.

    References:
        [EQ-MEAS-TRC-121]. No mathematical equation is evaluated.

    """
    return [rec for p in preps for rec in p.records]


@_equation("EQ-MEAS-TRC-122")
def _boundary_fit(
    base: IntervalWeibullFit,
    preps: Sequence[_Prepared],
    held: bool,
    slope: float | None,
    n_starts: int,
    n_agree: int,
) -> InverseGaussianFrailtyFit:
    """Return the solution ``theta = 0`` from the ordinary fit.

    Args:
        base: The fit of the interval-censored Weibull model.
        preps: Prepared groups.
        held: Whether ``theta = 0`` was requested.
        slope: The boundary slope, or ``None``.
        n_starts: Number of starts run.
        n_agree: Number of starts that agree with the best.

    Returns:
        A fit with ``theta = 0``; ``converged`` needs the ordinary fit to
        have converged and, if the boundary was reached by the search, a
        slope that is not positive.

    References:
        [EQ-MEAS-TRC-122].

    """
    cov: Matrix | None = None
    if base.covariance is not None:
        cov = tuple(tuple(r) for r in base.covariance)
    notes: list[str] = []
    ok = base.converged
    if not base.converged:
        notes.append("the fit without frailty did not converge")
    if not held:
        notes.append(
            "the maximum is at the boundary theta = 0: the data show no shared "
            "frailty; the parameters are those of the fit without frailty"
        )
        if slope is None:
            ok = False
            notes.append(
                "the slope of the log-likelihood in theta at zero could not be "
                "evaluated, treat the boundary as unconfirmed"
            )
        elif slope > 0.0:
            ok = False
            notes.append(
                "the slope of the log-likelihood in theta at zero is positive: "
                "a variance larger than zero may fit better, treat the boundary "
                "as unconfirmed"
            )
    return InverseGaussianFrailtyFit(
        eta=base.eta,
        beta=base.beta,
        theta=0.0,
        loglik=base.loglik,
        covariance=cov,
        loglik_no_frailty=base.loglik,
        at_boundary=not held,
        theta_held=held,
        n_groups=len(preps),
        n_records=sum(len(p.records) for p in preps),
        gradient_norm=base.gradient_norm,
        converged=ok,
        n_starts=n_starts,
        n_agree=n_agree,
        boundary_slope=slope,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-TRC-122")
def _boundary_slope(
    preps: Sequence[_Prepared], base: IntervalWeibullFit
) -> float | None:
    """Return the slope in ``theta`` at ``1e-5`` with the other parameters held.

    Args:
        preps: Prepared groups.
        base: The fit without frailty.

    Returns:
        ``(d ell / d log theta) / theta`` at ``theta = 1e-5`` and the
        parameters of ``base`` (the one-sided derivative at ``theta = 0``
        up to ``O(1e-5)``), or ``None`` if the groups cancel there.

    References:
        [EQ-MEAS-TRC-122].

    """
    try:
        g_lam = _total_ig(preps, math.log(base.eta), base.beta, _SLOPE_THETA)[3]
    except _Cancellation:
        return None
    return g_lam / _SLOPE_THETA


@_equation("EQ-MEAS-TRC-121")
@_equation("EQ-MEAS-TRC-122")
@_scientific_method(
    "uncertis.fit_inverse_gaussian_frailty",
    operation="measurement.traceability.frailty_likelihood_fit",
)
def fit_inverse_gaussian_frailty(
    groups: Sequence[Sequence[IntervalOotRecord]],
    *,
    theta: float | None = None,
) -> InverseGaussianFrailtyFit:
    """Fit a Weibull law with a shared inverse Gaussian frailty.

    The marginal log-likelihood of
    :func:`inverse_gaussian_frailty_loglikelihood` is maximized in ``(log eta,
    log beta, log theta)`` by Newton iteration with a ridge
    (:func:`_ascend`) on the analytic scores, from the fit without frailty
    and three values of
    ``theta`` (0.02, 0.3 and 1.5); the best of the runs is reported and
    ``n_agree`` says how many reached it. The variance is searched in
    ``[1e-5, 1e3]``. If no interior point beats the fit without frailty the
    maximum is reported at the boundary ``theta = 0`` with the parameters of
    :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`
    and the slope in ``theta`` at zero. With ``theta`` given it is held and
    only ``(log eta, log beta)`` are estimated (``theta = 0`` is the fit
    without frailty).

    The flag ``converged`` is decided here from the scores, the information
    and the edges of the search range, not from the stopping rule of the
    iteration: a step that stalls because it is cut by the range does not
    count.

    Args:
        groups: One sequence of interval records per group.
        theta: Held frailty variance, non-negative, or ``None`` to estimate it.

    Returns:
        The fit; ``covariance`` is the inverse observed information.

    Raises:
        ValueError: If the groups are invalid, ``theta`` is negative, or the
            terms of a group cancel by more than nine digits at every start.

    References:
        [EQ-MEAS-TRC-121], [EQ-MEAS-TRC-122].

    """
    preps = _prepare(groups)
    held = None if theta is None else _non_negative(theta, "theta")
    base = fit_interval_weibull(_flat(preps))
    if held == 0.0:
        return _boundary_fit(base, preps, True, None, 1, 1)
    mu0 = math.log(base.eta)
    rho0 = math.log(base.beta)
    n_records = sum(len(p.records) for p in preps)

    if held is not None:
        fixed = held

        def evaluate_held(v: Sequence[float]) -> tuple[float, list[float]]:
            """Return the log-likelihood and scores in ``(mu, rho)``.

            Args:
                v: ``(log eta, log beta)``.

            Returns:
                ``(ell, scores)``; ``-inf`` when a group cancels.

            References:
                [EQ-MEAS-TRC-122].

            """
            try:
                ell, a, b, _ = _total_ig(preps, v[0], math.exp(v[1]), fixed)
            except _Cancellation:
                return -math.inf, [0.0, 0.0]
            return ell, [a, b]

        (sol, ell, grad, _), n_run, n_agree = _multistart(evaluate_held, [[mu0, rho0]])
        cov = _covariance(_central_hessian(evaluate_held, sol))
        norm = max(abs(g) for g in grad)
        notes: list[str] = []
        ok = norm < _SCORE_TOLERANCE and cov is not None
        if norm >= _SCORE_TOLERANCE:
            notes.append("a score is not below 1e-6: the iteration did not converge")
        if cov is None:
            notes.append("the observed information is not positive definite")
        notes.append(
            "one start (the fit without frailty) for the two parameters at a "
            "held theta: a local maximum is not excluded by a second start"
        )
        return InverseGaussianFrailtyFit(
            eta=math.exp(sol[0]),
            beta=math.exp(sol[1]),
            theta=fixed,
            loglik=ell,
            covariance=cov,
            loglik_no_frailty=base.loglik,
            at_boundary=False,
            theta_held=True,
            n_groups=len(preps),
            n_records=n_records,
            gradient_norm=norm,
            converged=ok,
            n_starts=n_run,
            n_agree=n_agree,
            boundary_slope=None,
            notes=tuple(notes),
        )

    def evaluate_full(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho, lambda)``.

        Args:
            v: ``(log eta, log beta, log theta)``.

        Returns:
            ``(ell, scores)``; ``-inf`` outside the search range or when a
            group cancels.

        References:
            [EQ-MEAS-TRC-122].

        """
        if not _LAMBDA_LOW <= v[2] <= _LAMBDA_HIGH:
            return -math.inf, [0.0, 0.0, 0.0]
        try:
            ell, a, b, c = _total_ig(preps, v[0], math.exp(v[1]), math.exp(v[2]))
        except _Cancellation:
            return -math.inf, [0.0, 0.0, 0.0]
        return ell, [a, b, c]

    starts = [[mu0, rho0, math.log(t0)] for t0 in (0.02, 0.3, 1.5)]
    (sol, ell, grad, _), n_run, n_agree = _multistart(evaluate_full, starts)
    slope = _boundary_slope(preps, base)
    interior = ell > base.loglik + 1e-9 and _LAMBDA_LOW + _EDGE < sol[2]
    if not interior:
        return _boundary_fit(base, preps, False, slope, n_run, n_agree)
    cov = _covariance(_central_hessian(evaluate_full, sol))
    norm = max(abs(g) for g in grad)
    notes = []
    ok = True
    if norm >= _SCORE_TOLERANCE:
        ok = False
        notes.append("a score is not below 1e-6: the iteration did not converge")
    if cov is None:
        ok = False
        notes.append("the observed information is not positive definite")
    if sol[2] > _LAMBDA_HIGH - _EDGE:
        ok = False
        notes.append("theta is at the upper edge 1e3 of the search range")
    if n_agree < n_run:
        notes.append(
            f"{n_run - n_agree} of {n_run} starts ended at a smaller "
            "log-likelihood than the one reported"
        )
    return InverseGaussianFrailtyFit(
        eta=math.exp(sol[0]),
        beta=math.exp(sol[1]),
        theta=math.exp(sol[2]),
        loglik=ell,
        covariance=cov,
        loglik_no_frailty=base.loglik,
        at_boundary=False,
        theta_held=False,
        n_groups=len(preps),
        n_records=n_records,
        gradient_norm=norm,
        converged=ok,
        n_starts=n_run,
        n_agree=n_agree,
        boundary_slope=None,
        notes=tuple(notes),
    )


# -------------------------------------------- the two laws compared


@dataclass(frozen=True)
class FrailtyLawComparison:
    """The gamma and the inverse Gaussian frailty fitted to the same records.

    Args:
        gamma: The fit of
            :func:`uncertis.measurement.traceability.oot_frailty_imperfect.fit_frailty_weibull`.
        inverse_gaussian: The fit of :func:`fit_inverse_gaussian_frailty`.
        loglik_none: Log-likelihood without frailty.
        loglik_gamma: Log-likelihood of the gamma fit.
        loglik_inverse_gaussian: Log-likelihood of the inverse Gaussian fit.
        loglik_difference: ``loglik_inverse_gaussian - loglik_gamma``,
            descriptive only: the two models have the same number of
            estimated parameters and are not nested; a parametric bootstrap
            null distribution is given by
            :func:`uncertis.measurement.frailty_law_bootstrap_test`.
        times: The times at which the survival was evaluated.
        survival_none: Survival of a new instrument without frailty.
        survival_gamma: Marginal survival of a new instrument, gamma law.
        survival_inverse_gaussian: The same, inverse Gaussian law.
        notes: Plain statements, such as a boundary or a fit that did not
            converge.

    References:
        [EQ-MEAS-TRC-123]. No mathematical equation is evaluated.

    """

    gamma: FrailtyWeibullFit
    inverse_gaussian: InverseGaussianFrailtyFit
    loglik_none: float
    loglik_gamma: float
    loglik_inverse_gaussian: float
    loglik_difference: float
    times: tuple[float, ...]
    survival_none: tuple[float, ...]
    survival_gamma: tuple[float, ...]
    survival_inverse_gaussian: tuple[float, ...]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-TRC-123")
@_scientific_method(
    "uncertis.compare_frailty_laws", operation="stats.inference.frailty_law_comparison"
)
def compare_frailty_laws(
    groups: Sequence[Sequence[IntervalOotRecord]],
    times: Sequence[float] = (),
) -> FrailtyLawComparison:
    """Fit both frailty laws to the same records and compare them.

    Both laws have mean one and variance ``theta``; the gamma law is fitted by
    :func:`uncertis.measurement.traceability.oot_frailty_imperfect.fit_frailty_weibull`
    and the inverse Gaussian law by :func:`fit_inverse_gaussian_frailty`. The comparison
    lists the log-likelihoods, their difference and the marginal survival of a new
    instrument under each law and without frailty. It does not test one law against the
    other: the models are not nested.

    Args:
        groups: One sequence of interval records per group.
        times: Times at which to evaluate the survival curves.

    Returns:
        The two fits and the comparison.

    Raises:
        ValueError: If a time is negative or not finite, or a fit fails.

    References:
        [EQ-MEAS-TRC-123].

    """
    grid = tuple(_non_negative(t, "time") for t in times)
    gamma_fit = fit_frailty_weibull(groups)
    ig_fit = fit_inverse_gaussian_frailty(groups)
    notes: list[str] = []
    if gamma_fit.at_boundary and ig_fit.at_boundary:
        notes.append("both laws are at the boundary theta = 0: the fits coincide")
    elif gamma_fit.at_boundary != ig_fit.at_boundary:
        notes.append("only one of the two laws has an interior maximum")
    if (
        not gamma_fit.converged
        or gamma_fit.gradient_norm >= _SCORE_TOLERANCE
        or (gamma_fit.covariance is None and not gamma_fit.at_boundary)
    ):
        notes.append(
            "the gamma fit did not converge (a score is not below 1e-6 or the "
            "information is not positive definite)"
        )
    if not ig_fit.converged:
        notes.append("the inverse Gaussian fit did not converge")
    notes.append(
        "the log-likelihood difference is descriptive: the laws are not nested "
        "and no test between them is made"
    )
    base = fit_interval_weibull([rec for g in groups for rec in g])
    surv_none = tuple(base.survival(t) for t in grid)
    return FrailtyLawComparison(
        gamma=gamma_fit,
        inverse_gaussian=ig_fit,
        loglik_none=gamma_fit.loglik_no_frailty,
        loglik_gamma=gamma_fit.loglik,
        loglik_inverse_gaussian=ig_fit.loglik,
        loglik_difference=ig_fit.loglik - gamma_fit.loglik,
        times=grid,
        survival_none=surv_none,
        survival_gamma=tuple(gamma_fit.survival(t) for t in grid),
        survival_inverse_gaussian=tuple(ig_fit.survival(t) for t in grid),
        notes=tuple(notes),
    )


# ------------------------- gamma frailty with a covariate-dependent variance


@_equation("EQ-MEAS-TRC-124")
def _covariates(covariates: Sequence[float], n_groups: int) -> tuple[float, ...]:
    """Validate the group covariates.

    Args:
        covariates: One finite number per group.
        n_groups: Number of groups.

    Returns:
        The covariates as floats.

    Raises:
        ValueError: If the length differs from the number of groups or a
            value is not finite.

    References:
        [EQ-MEAS-TRC-124]. No mathematical equation is evaluated.

    """
    if len(covariates) != n_groups:
        raise ValueError("one covariate per group is required")
    return tuple(require_finite_real(x, name="covariate") for x in covariates)


@_equation("EQ-MEAS-TRC-124")
def _total_cov(
    preps: Sequence[_Prepared],
    xs: Sequence[float],
    mu: float,
    beta: float,
    a: float,
    b: float,
) -> tuple[float, float, float, float, float]:
    """Return the log-likelihood and scores of the covariate-variance model.

    Args:
        preps: Prepared groups.
        xs: Group covariates.
        mu: ``log eta``.
        beta: Shape.
        a: Intercept of ``log theta_g``.
        b: Slope of ``log theta_g``.

    Returns:
        ``(ell, d/d mu, d/d rho, d/d a, d/d b)``; the last two are the sums
        of the score in ``log theta_g`` of each group and of that score times
        ``x_g`` (chain rule, derived here).

    Raises:
        _Cancellation: If a group cancels.
        ValueError: If ``log theta_g`` is outside the search range.

    References:
        [EQ-MEAS-TRC-124].

    """
    ell = g_mu = g_rho = g_a = g_b = 0.0
    for prep, x in zip(preps, xs, strict=True):
        lam = a + b * x
        if not _LAMBDA_LOW <= lam <= _LAMBDA_HIGH:
            raise ValueError("log theta_g is outside the search range")
        v, gm, gr, gl = _group_value(prep, mu, beta, math.exp(lam))
        ell += v
        g_mu += gm
        g_rho += gr
        g_a += gl
        g_b += gl * x
    return ell, g_mu, g_rho, g_a, g_b


@_equation("EQ-MEAS-TRC-070")
@_equation("EQ-MEAS-TRC-124")
@_scientific_method(
    "uncertis.gamma_frailty_covariate_loglikelihood",
    operation="measurement.traceability.frailty_marginal_loglikelihood",
)
def gamma_frailty_covariate_loglikelihood(
    groups: Sequence[Sequence[IntervalOotRecord]],
    covariates: Sequence[float],
    eta: float,
    beta: float,
    a: float,
    b: float,
) -> float:
    """Return the marginal log-likelihood with a covariate-dependent variance.

    Group ``g`` has a gamma frailty of mean one and variance ``theta_g =
    exp(a + b x_g)``; the log-likelihood is the sum over groups of the gamma
    group log-likelihood of
    :func:`~uncertis.measurement.frailty_weibull_loglikelihood` at ``theta_g``.
    With ``b = 0`` it is that
    function at ``theta = exp(a)``.

    Args:
        groups: One sequence of interval records per group.
        covariates: One finite covariate ``x_g`` per group.
        eta: Positive scale.
        beta: Positive shape.
        a: Intercept of ``log theta_g``.
        b: Slope of ``log theta_g``.

    Returns:
        The marginal log-likelihood.

    Raises:
        ValueError: If a parameter or covariate is invalid, ``log theta_g``
            leaves ``[log 1e-5, log 1e3]``, or a group cancels.

    References:
        [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-124].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    a0 = require_finite_real(a, name="a")
    b0 = require_finite_real(b, name="b")
    preps = _prepare(groups)
    xs = _covariates(covariates, len(preps))
    return _total_cov(preps, xs, math.log(scale), shape, a0, b0)[0]


@_equation("EQ-MEAS-TRC-124")
@_scientific_method(
    "uncertis.gamma_frailty_covariate_scores",
    operation="measurement.traceability.frailty_likelihood_scores",
)
def gamma_frailty_covariate_scores(
    groups: Sequence[Sequence[IntervalOotRecord]],
    covariates: Sequence[float],
    eta: float,
    beta: float,
    a: float,
    b: float,
) -> tuple[float, float, float, float]:
    """Return the scores in ``(log eta, log beta, a, b)``.

    Args:
        groups: One sequence of interval records per group.
        covariates: One finite covariate ``x_g`` per group.
        eta: Positive scale.
        beta: Positive shape.
        a: Intercept of ``log theta_g``.
        b: Slope of ``log theta_g``.

    Returns:
        The four scores (derived here, see :func:`_total_cov`).

    Raises:
        ValueError: As :func:`gamma_frailty_covariate_loglikelihood`.

    References:
        [EQ-MEAS-TRC-124].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    a0 = require_finite_real(a, name="a")
    b0 = require_finite_real(b, name="b")
    preps = _prepare(groups)
    xs = _covariates(covariates, len(preps))
    _, g_mu, g_rho, g_a, g_b = _total_cov(preps, xs, math.log(scale), shape, a0, b0)
    return g_mu, g_rho, g_a, g_b


@dataclass(frozen=True)
class GammaFrailtyCovariateFit:
    """Fit of a gamma frailty whose log variance is ``a + b x_g``.

    Args:
        eta: Conditional Weibull scale.
        beta: Conditional shape.
        a: Intercept of ``log theta_g`` (``nan`` at the boundary).
        b: Slope of ``log theta_g`` (``nan`` at the boundary; the held value
            when ``b`` was held).
        loglik: Marginal log-likelihood at the solution.
        covariance: Inverse observed information in ``(log eta, log beta, a,
            b)`` (``(log eta, log beta, a)`` when ``b`` is held), or ``None``
            when it is not positive definite or at the boundary.
        loglik_no_frailty: Log-likelihood of the fit without frailty.
        loglik_b_zero: Log-likelihood of the fit with a common variance
            (``b = 0``); when that fit is at the boundary it is the
            log-likelihood without frailty, which is its maximum; ``None``
            only if ``b`` was held.
        at_boundary: Whether no interior point beats the fit without frailty,
            in which case the parameters are those of that fit.
        b_held: Whether ``b`` was given and not estimated.
        n_groups: Number of groups.
        n_records: Number of records.
        gradient_norm: Largest absolute score at the solution.
        converged: ``True`` only if every score is below ``1e-6``, the
            information is positive definite and no group variance is at an
            edge of the search range.
        n_starts: Number of starts with a finite log-likelihood.
        n_agree: Number of those that reached the best log-likelihood within
            ``1e-6``.
        notes: Plain statements about the fit.

    References:
        [EQ-MEAS-TRC-124]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    a: float
    b: float
    loglik: float
    covariance: Matrix | None
    loglik_no_frailty: float
    loglik_b_zero: float | None
    at_boundary: bool
    b_held: bool
    n_groups: int
    n_records: int
    gradient_norm: float
    converged: bool
    n_starts: int
    n_agree: int
    notes: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-TRC-124")
    def lr_statistic_slope(self) -> float | None:
        """Return twice the log-likelihood gain of a slope over a common variance.

        Returns:
            ``2 (loglik - loglik_b_zero)`` (never negative), to be compared
            with the chi-square law with one degree of freedom (classical,
            not read); ``None`` if ``b`` was held. If the common-variance fit
            is at the boundary its log-likelihood is that without frailty.

        References:
            [EQ-MEAS-TRC-124]. No mathematical equation is evaluated.

        """
        if self.loglik_b_zero is None:
            return None
        return max(2.0 * (self.loglik - self.loglik_b_zero), 0.0)

    @_equation("EQ-MEAS-TRC-124")
    def variance(self, x: float) -> float:
        """Return the frailty variance of a group with covariate ``x``.

        Args:
            x: Covariate value.

        Returns:
            ``exp(a + b x)``, and ``0`` at the boundary.

        Raises:
            ValueError: If ``x`` is not finite.

        References:
            [EQ-MEAS-TRC-124].

        """
        v = require_finite_real(x, name="x")
        if self.at_boundary:
            return 0.0
        return math.exp(self.a + self.b * v)

    @_equation("EQ-MEAS-TRC-070")
    def survival(self, time: float, x: float) -> float:
        """Return the marginal in-tolerance probability of a new instrument.

        Args:
            time: Non-negative time since adjustment.
            x: Covariate of its group.

        Returns:
            ``(1 + theta H(t))^(-1 / theta)`` with ``theta = variance(x)``
            (``exp(-H)`` for zero variance).

        Raises:
            ValueError: If the time is negative or an argument is not finite.

        References:
            [EQ-MEAS-TRC-070].

        """
        t = _non_negative(time, "time")
        theta = self.variance(x)
        h = (t / self.eta) ** self.beta
        if theta == 0.0:
            return math.exp(-h)
        return math.exp(-math.log1p(theta * h) / theta)


@_equation("EQ-MEAS-TRC-124")
@_scientific_method(
    "uncertis.fit_gamma_frailty_covariate",
    operation="measurement.traceability.frailty_likelihood_fit",
)
def fit_gamma_frailty_covariate(
    groups: Sequence[Sequence[IntervalOotRecord]],
    covariates: Sequence[float],
    *,
    b: float | None = None,
) -> GammaFrailtyCovariateFit:
    """Fit a gamma frailty whose log variance is ``a + b x_g``.

    The likelihood is that of
    :func:`gamma_frailty_covariate_loglikelihood`, maximized in ``(log eta,
    log beta, a, b)`` by Newton iteration with a ridge
    (:func:`_ascend`) on the analytic scores, from four starts ``(a, b)`` =
    ``(log 0.3, 0)``, ``(log 0.02, 0)``, ``(log 0.1, 0.5)`` and
    ``(log 0.1, -0.5)``; the best run is reported and ``n_agree`` counts
    the runs that reach it. A group variance is searched in ``[1e-5, 1e3]``.
    If no interior point beats the
    fit without frailty it is reported at the boundary. With ``b`` given it
    is held (``b = 0`` is the common-variance gamma fit). Unless ``b`` is held
    the fit with ``b = 0`` is also computed, for the likelihood-ratio
    statistic of the slope. Centre or scale the covariate so that ``a`` is
    the log variance at a typical group.

    Args:
        groups: One sequence of interval records per group.
        covariates: One finite covariate per group.
        b: Held slope, or ``None`` to estimate it.

    Returns:
        The fit; ``converged`` is decided from the scores, the information
        and the edges of the search range, as in
        :func:`fit_inverse_gaussian_frailty`.

    Raises:
        ValueError: If the groups or covariates are invalid or the
            likelihood cannot be evaluated at any start.

    References:
        [EQ-MEAS-TRC-124].

    """
    preps = _prepare(groups)
    xs = _covariates(covariates, len(preps))
    held = None if b is None else require_finite_real(b, name="b")
    base = fit_interval_weibull(_flat(preps))
    mu0 = math.log(base.eta)
    rho0 = math.log(base.beta)
    n_records = sum(len(p.records) for p in preps)

    def evaluate_full(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho, a, b)``.

        Args:
            v: ``(log eta, log beta, a, b)``.

        Returns:
            ``(ell, scores)``; ``-inf`` if a group variance leaves the search
            range or a group cancels.

        References:
            [EQ-MEAS-TRC-124].

        """
        try:
            ell, g1, g2, g3, g4 = _total_cov(
                preps, xs, v[0], math.exp(v[1]), v[2], v[3]
            )
        except (_Cancellation, ValueError):
            return -math.inf, [0.0, 0.0, 0.0, 0.0]
        return ell, [g1, g2, g3, g4]

    def evaluate_held(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho, a)``.

        Args:
            v: ``(log eta, log beta, a)``.

        Returns:
            ``(ell, scores)`` with the slope held.

        References:
            [EQ-MEAS-TRC-124].

        """
        ell, scores = evaluate_full([v[0], v[1], v[2], held if held is not None else 0])
        return ell, scores[:3]

    if held is not None:
        starts3 = [[mu0, rho0, math.log(t0)] for t0 in (0.3, 0.02)]
        best, n_run, n_agree = _multistart(evaluate_held, starts3)
        sol, ell, grad, _ = best
        dim = 3
        evaluate_best = evaluate_held
    else:
        starts4 = [
            [mu0, rho0, math.log(0.3), 0.0],
            [mu0, rho0, math.log(0.02), 0.0],
            [mu0, rho0, math.log(0.1), 0.5],
            [mu0, rho0, math.log(0.1), -0.5],
        ]
        best, n_run, n_agree = _multistart(evaluate_full, starts4)
        sol, ell, grad, _ = best
        dim = 4
        evaluate_best = evaluate_full
    if not ell > base.loglik + 1e-9:
        return GammaFrailtyCovariateFit(
            eta=base.eta,
            beta=base.beta,
            a=math.nan,
            b=math.nan if held is None else held,
            loglik=base.loglik,
            covariance=None,
            loglik_no_frailty=base.loglik,
            loglik_b_zero=base.loglik if held is None else None,
            at_boundary=True,
            b_held=held is not None,
            n_groups=len(preps),
            n_records=n_records,
            gradient_norm=base.gradient_norm,
            converged=base.converged,
            n_starts=n_run,
            n_agree=n_agree,
            notes=(
                "no interior point beats the fit without frailty: the data show "
                "no shared frailty; the parameters are those of that fit",
            ),
        )
    cov = _covariance(_central_hessian(evaluate_best, sol))
    norm = max(abs(g) for g in grad)
    notes: list[str] = []
    ok = True
    if norm >= _SCORE_TOLERANCE:
        ok = False
        notes.append("a score is not below 1e-6: the iteration did not converge")
    if cov is None:
        ok = False
        notes.append("the observed information is not positive definite")
    a_hat = sol[2]
    b_hat = sol[3] if dim == 4 else (held if held is not None else 0.0)
    edge = [
        a_hat + b_hat * x
        for x in xs
        if not _LAMBDA_LOW + _EDGE < a_hat + b_hat * x < _LAMBDA_HIGH - _EDGE
    ]
    if edge:
        ok = False
        notes.append(
            f"{len(edge)} group variances are at an edge of the search range "
            "[1e-5, 1e3]: the step was cut by the range"
        )
    if n_agree < n_run:
        notes.append(
            f"{n_run - n_agree} of {n_run} starts ended at a smaller "
            "log-likelihood than the one reported"
        )
    ll_zero: float | None = None
    if held is None:
        common = fit_gamma_frailty_covariate(groups, covariates, b=0.0)
        ll_zero = common.loglik
    return GammaFrailtyCovariateFit(
        eta=math.exp(sol[0]),
        beta=math.exp(sol[1]),
        a=a_hat,
        b=b_hat,
        loglik=ell,
        covariance=cov,
        loglik_no_frailty=base.loglik,
        loglik_b_zero=ll_zero,
        at_boundary=False,
        b_held=held is not None,
        n_groups=len(preps),
        n_records=n_records,
        gradient_norm=norm,
        converged=ok,
        n_starts=n_run,
        n_agree=n_agree,
        notes=tuple(notes),
    )
