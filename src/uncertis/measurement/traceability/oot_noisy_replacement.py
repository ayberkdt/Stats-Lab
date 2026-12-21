"""Brownian drift read with noise, and age replacement for a Weibull time.

Two models that :mod:`uncertis.measurement.traceability.oot_interval_brownian` and
:mod:`uncertis.measurement.traceability.oot_survival` leave open.

The error of an instrument is a Brownian motion with drift,
``e(t) = e(0) + mu t + sigma W(t)``, but a calibration reads it with white
noise, ``y_k = e(t_k) + eps_k``, ``Var(eps_k) = r``. The noise-free fit
:func:`uncertis.measurement.traceability.oot_interval_brownian.fit_brownian_drift` then
overstates the diffusion. Here:

- :func:`noisy_brownian_loglikelihood` is the log-likelihood of the
  increments of the readings from the innovations of a Kalman filter
  [EQ-MEAS-TRC-040]; with ``r = 0`` it equals
  :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_loglikelihood`;
- :func:`noisy_brownian_filter` is the filtered state (mean and variance of
  the error at the last reading of each history);
- :func:`fit_noisy_brownian` is the maximum-likelihood drift, diffusion and
  noise variance, the drift and the diffusion in closed form given the ratio
  of the variances and the ratio by a one-dimensional search
  [EQ-MEAS-TRC-041];
- :func:`filtered_stay_probability` is the probability of staying inside the
  tolerance for a horizon given the filtered state and its uncertainty,
  the two-barrier probability of
  :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_stay_probability`
  averaged over the state posterior [EQ-MEAS-TRC-042].

When an instrument is adjusted or replaced at an age ``T`` or when it is
found out of tolerance, whichever comes first, the replacement times are
renewal points:

- :func:`age_replacement_cost_rate` is the long-run cost per unit time with
  a downtime and a failure-consequence cost [EQ-MEAS-TRC-043];
- :func:`optimal_replacement_age` is the age that minimizes it, by a grid and
  a root of the derivative [EQ-MEAS-TRC-044];
- :func:`simulate_age_replacement` simulates the renewal process and gives
  the cost rate with a standard error, for checking.

Assumptions:
    Independent instruments; for the Brownian model one constant drift rate
    and diffusion, independent white reading noise of one variance, a flat
    prior on the error at the first reading of each history, and parameters
    that are treated as known when the filtered state is used. For the
    replacement model one Weibull law of the time to out-of-tolerance, an
    out-of-tolerance state that is found at once, a replacement that restores
    the as-adjusted state, and costs and downtimes that do not change with
    the age.

Common pitfalls:
    - With noise, the variance rate and the noise variance are only weakly
      separated by a few increments: the profile likelihood of the variance
      ratio is flat, the estimate of the noise variance is often zero (a
      boundary estimate, reported as such) and its sampling spread is large.
    - The filtered stay probability is conditional on the fitted parameters,
      so it is too confident for short histories; a first-order standard
      error and an average over the asymptotic law of the parameters are in
      :mod:`uncertis.measurement.traceability.oot_stay_uncertainty_break`.
    - A filtered state that is partly outside the tolerance contributes zero
      for that part: the probability is that of staying inside all the time,
      starting from a state that may already be outside.
    - With a failure rate that does not increase (shape at most one) a
      replacement before the failure cannot lower the cost rate, and the
      optimal age is infinite; with downtime the same can happen for a larger
      shape. The result says so instead of returning the grid edge.
    - A replacement age is a recommendation for a person to review.

References:
    [REF-KALMAN-1960], [EQ-MEAS-TRC-024], [EQ-MEAS-TRC-031],
    [EQ-MEAS-TRC-032], [EQ-MEAS-TRC-040], [EQ-MEAS-TRC-041],
    [EQ-MEAS-TRC-042], [EQ-MEAS-TRC-043], [EQ-MEAS-TRC-044].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.drift_nonlinear import DriftHistory
from uncertis.measurement.traceability.oot_interval_brownian import (
    brownian_stay_probability,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import Gamma

__all__ = [
    "AgeReplacementCosts",
    "FilteredState",
    "NoisyBrownianFit",
    "OptimalReplacementAge",
    "ReplacementSimulation",
    "age_replacement_cost_rate",
    "filtered_stay_probability",
    "fit_noisy_brownian",
    "noisy_brownian_filter",
    "noisy_brownian_loglikelihood",
    "optimal_replacement_age",
    "simulate_age_replacement",
]


@_equation("EQ-MEAS-TRC-040")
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
        [EQ-MEAS-TRC-040]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-TRC-040")
def _non_negative(value: float, name: str) -> float:
    """Validate a finite non-negative number.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is negative or not finite.

    References:
        [EQ-MEAS-TRC-040]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return x


# ------------------------------------------------------- Kalman innovations


@dataclass(frozen=True)
class FilteredState:
    """Filtered state of the error at the last reading of one history.

    Args:
        time: Time of the last reading.
        mean: Posterior mean of the error at that time.
        variance: Posterior variance of the error at that time.
        label: Label of the history.

    References:
        [EQ-MEAS-TRC-040]. No mathematical equation is evaluated.

    """

    time: float
    mean: float
    variance: float
    label: str = ""


@_equation("EQ-MEAS-TRC-040")
def _scaled_run(
    times: Sequence[float],
    readings: Sequence[float],
    start: float,
    drift: float,
    ratio: float,
) -> tuple[list[float], list[float], float, float]:
    """Run the filter in units of the variance rate.

    Args:
        times: Strictly increasing reading times.
        readings: Readings (the first one initializes the state).
        start: Initial state mean.
        drift: Drift rate.
        ratio: Noise variance divided by the variance rate, ``q = r / s2``.

    Returns:
        The innovations ``v_k`` and their scaled variances ``S_k / s2`` for
        ``k = 1 .. n``, and the final scaled state variance and mean.

    Raises:
        ValueError: If the times are not strictly increasing.

    References:
        [EQ-MEAS-TRC-040]. Kalman recursion with the state variance divided
        by the variance rate.

    """
    mean = start
    var = ratio
    innov: list[float] = []
    scaled: list[float] = []
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        if dt <= 0.0:
            raise ValueError("reading times must be strictly increasing")
        pred_mean = mean + drift * dt
        pred_var = var + dt
        s = pred_var + ratio
        v = readings[k] - pred_mean
        gain = pred_var / s
        mean = pred_mean + gain * v
        var = ratio * pred_var / s
        innov.append(v)
        scaled.append(s)
    return innov, scaled, var, mean


@_equation("EQ-MEAS-TRC-040")
def _validated(histories: Sequence[DriftHistory]) -> None:
    """Check that histories exist, each with two readings.

    Args:
        histories: Histories to check.

    Raises:
        ValueError: If there are none or a history has fewer than two
            readings.

    References:
        [EQ-MEAS-TRC-040]. No mathematical equation is evaluated.

    """
    if not histories:
        raise ValueError("at least one history is required")
    for h in histories:
        if len(h.times) < 2:
            raise ValueError("every history needs at least two readings")


@_equation("EQ-MEAS-TRC-040")
@_scientific_method(
    "uncertis.noisy_brownian_loglikelihood",
    operation="stats.inference.noisy_loglikelihood",
)
def noisy_brownian_loglikelihood(
    histories: Sequence[DriftHistory],
    drift: float,
    sigma2: float,
    noise_variance: float,
) -> float:
    """Return the log-likelihood of noisy readings of a Brownian error.

    The likelihood is that of the increments ``y_k - y_0`` of every history
    (a flat prior on the error at the first reading), obtained as the sum of
    ``-(log(2 pi S_k) + v_k^2 / S_k) / 2`` over the innovations ``v_k`` and
    their variances ``S_k`` of a Kalman filter started at the first reading
    with variance ``r`` (derived here). With ``r = 0`` it is
    :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_loglikelihood`.

    Args:
        histories: Histories with at least two readings each.
        drift: Drift rate ``mu``.
        sigma2: Positive variance rate ``sigma^2``.
        noise_variance: Non-negative variance ``r`` of the reading noise.

    Returns:
        The log-likelihood.

    Raises:
        ValueError: If a variance is invalid or a history is invalid.

    References:
        [EQ-MEAS-TRC-040].

    """
    mu = require_finite_real(drift, name="drift")
    s2 = _positive(sigma2, "sigma2")
    r = _non_negative(noise_variance, "noise_variance")
    _validated(histories)
    total = 0.0
    for h in histories:
        innov, scaled, _, _ = _scaled_run(
            h.times, h.deviations, h.deviations[0], mu, r / s2
        )
        for v, sk in zip(innov, scaled, strict=True):
            total -= 0.5 * (math.log(2.0 * math.pi * s2 * sk) + v * v / (s2 * sk))
    return total


@_equation("EQ-MEAS-TRC-040")
@_scientific_method(
    "uncertis.noisy_brownian_filter", operation="stats.filtering.state_estimate"
)
def noisy_brownian_filter(
    histories: Sequence[DriftHistory],
    drift: float,
    sigma2: float,
    noise_variance: float,
) -> tuple[FilteredState, ...]:
    """Return the filtered state at the last reading of every history.

    Args:
        histories: Histories with at least two readings each.
        drift: Drift rate ``mu``.
        sigma2: Positive variance rate ``sigma^2``.
        noise_variance: Non-negative variance of the reading noise.

    Returns:
        One state per history: the mean and variance of the error at the
        last reading given all its readings, for the given parameters and a
        flat prior on the error at the first reading.

    Raises:
        ValueError: If a variance is invalid or a history is invalid.

    References:
        [EQ-MEAS-TRC-040].

    """
    mu = require_finite_real(drift, name="drift")
    s2 = _positive(sigma2, "sigma2")
    r = _non_negative(noise_variance, "noise_variance")
    _validated(histories)
    out: list[FilteredState] = []
    for h in histories:
        _, _, var, mean = _scaled_run(
            h.times, h.deviations, h.deviations[0], mu, r / s2
        )
        out.append(FilteredState(h.times[-1], mean, var * s2, h.label))
    return tuple(out)


@_equation("EQ-MEAS-TRC-041")
def _profile(
    histories: Sequence[DriftHistory], ratio: float
) -> tuple[float, float, float, float]:
    """Return drift, variance rate and profile log-likelihood at a ratio.

    Args:
        histories: Histories with at least two readings each.
        ratio: Non-negative ``q = r / s2``.

    Returns:
        The generalized-least-squares drift, the variance rate ``s2``
        maximizing the likelihood given the ratio and the drift, the
        resulting log-likelihood, and the precision ``sum b_k^2 / S_k'`` of
        the drift in units of the variance rate.

    Raises:
        ValueError: If the residuals vanish (no scatter).

    References:
        [EQ-MEAS-TRC-041]. The innovations are linear in the drift, so the
        drift is a weighted least-squares solution and the variance rate a
        weighted mean square.

    """
    num = 0.0
    den = 0.0
    parts: list[tuple[list[float], list[float], list[float]]] = []
    for h in histories:
        va, scaled, _, _ = _scaled_run(
            h.times, h.deviations, h.deviations[0], 0.0, ratio
        )
        zeros = [0.0] * len(h.times)
        vb, _, _, _ = _scaled_run(h.times, zeros, 0.0, 1.0, ratio)
        for a, b, sk in zip(va, vb, scaled, strict=True):
            num += a * b / sk
            den += b * b / sk
        parts.append((va, vb, scaled))
    mu = -num / den
    ssq = 0.0
    log_s = 0.0
    n = 0
    for va, vb, scaled in parts:
        for a, b, sk in zip(va, vb, scaled, strict=True):
            ssq += (a + mu * b) ** 2 / sk
            log_s += math.log(sk)
            n += 1
    s2 = ssq / n
    if s2 <= 0.0:
        raise ValueError("the increments have no scatter about a straight line")
    loglik = -0.5 * log_s - 0.5 * n * math.log(2.0 * math.pi * s2) - 0.5 * n
    return mu, s2, loglik, den


@dataclass(frozen=True)
class NoisyBrownianFit:
    """Maximum-likelihood fit of a Brownian error read with noise.

    Args:
        drift: Drift rate ``mu``.
        sigma2: Variance rate ``sigma^2``.
        sigma: Diffusion, ``sqrt(sigma2)``.
        noise_variance: Variance ``r`` of the reading noise.
        loglik: Log-likelihood at the maximum.
        n_increments: Number of increments.
        se_drift: Standard error of the drift given the variance ratio.
        boundary: ``"noise_zero"`` when the estimate of the noise variance
            is zero, ``"search_limit"`` when the likelihood still rises at
            the upper end of the search (the data show no random-walk
            component), ``"fixed"`` when the noise variance was given, else
            the empty string.
        states: Filtered state of every history at the fitted parameters.

    References:
        [EQ-MEAS-TRC-041]. No mathematical equation is evaluated.

    """

    drift: float
    sigma2: float
    sigma: float
    noise_variance: float
    loglik: float
    n_increments: int
    se_drift: float
    boundary: str
    states: tuple[FilteredState, ...]


_GRID_LOG_MIN = -8.0
_GRID_LOG_MAX = 6.0
_GRID_STEP = 0.25


@_equation("EQ-MEAS-TRC-041")
@_scientific_method(
    "uncertis.fit_noisy_brownian", operation="stats.estimation.maximum_likelihood_fit"
)
def fit_noisy_brownian(
    histories: Sequence[DriftHistory], *, noise_variance: float | None = None
) -> NoisyBrownianFit:
    """Fit drift, diffusion and noise variance by maximum likelihood.

    Given the ratio ``q = r / sigma^2`` the innovations are linear in the
    drift, so the drift is a weighted least-squares solution and
    ``sigma^2`` a weighted mean square; the profile log-likelihood in
    ``log q`` is scanned on a grid from ``1e-8`` to ``1e6``, compared with
    ``q = 0`` and refined by golden-section search (derived here).

    Args:
        histories: Histories with at least two readings each, at least two
            increments in all.
        noise_variance: If given (zero allowed), the noise variance is fixed
            and only the drift and the diffusion are estimated; with zero
            the result is the noise-free fit.

    Returns:
        The fit with the filtered states.

    Raises:
        ValueError: If the data are invalid or have no scatter.

    References:
        [EQ-MEAS-TRC-041].

    """
    _validated(histories)
    n = sum(len(h.times) - 1 for h in histories)
    if n < 2:
        raise ValueError("at least two increments are required")
    boundary = ""
    if noise_variance is not None:
        r_fixed = _non_negative(noise_variance, "noise_variance")
        boundary = "fixed"
        mu, s2, loglik, prec = _fit_fixed_noise(histories, r_fixed)
        r = r_fixed
    else:
        best_q, boundary = _search_ratio(histories)
        mu, s2, loglik, prec = _profile(histories, best_q)
        r = best_q * s2
    states = noisy_brownian_filter(histories, mu, s2, r)
    return NoisyBrownianFit(
        drift=mu,
        sigma2=s2,
        sigma=math.sqrt(s2),
        noise_variance=r,
        loglik=loglik,
        n_increments=n,
        se_drift=math.sqrt(s2 / prec),
        boundary=boundary,
        states=states,
    )


@_equation("EQ-MEAS-TRC-041")
def _fit_fixed_noise(
    histories: Sequence[DriftHistory], noise: float
) -> tuple[float, float, float, float]:
    """Maximize the likelihood over the drift and the variance rate.

    Args:
        histories: Histories with at least two readings each.
        noise: Fixed non-negative noise variance ``r``.

    Returns:
        Drift, variance rate, log-likelihood and the precision of the drift
        in units of the variance rate.

    References:
        [EQ-MEAS-TRC-041]. With ``r = 0`` the closed form; otherwise a grid
        and golden-section search on ``log sigma^2`` with the drift of the
        weighted least squares at ``q = r / sigma^2``.

    """
    if noise == 0.0:
        return _profile(histories, 0.0)

    def value(log_s2: float) -> float:
        """Return the log-likelihood at ``sigma^2 = exp(log_s2)``.

        Args:
            log_s2: Logarithm of the variance rate.

        Returns:
            The log-likelihood at the generalized-least-squares drift.

        References:
            [EQ-MEAS-TRC-041].

        """
        s2 = math.exp(log_s2)
        mu = _profile(histories, noise / s2)[0]
        return noisy_brownian_loglikelihood(histories, mu, s2, noise)

    centre = math.log(noise)
    xs = [centre - 14.0 + 0.25 * i for i in range(113)]
    ys = [value(x) for x in xs]
    i_best = max(range(len(xs)), key=lambda i: ys[i])
    if i_best in (0, len(xs) - 1):
        raise ValueError("the variance rate is not identified for this noise")
    lo, hi = xs[i_best - 1], xs[i_best + 1]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = value(c), value(d)
    for _ in range(90):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = value(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = value(d)
    s2 = math.exp(0.5 * (lo + hi))
    mu, _, _, prec = _profile(histories, noise / s2)
    return mu, s2, noisy_brownian_loglikelihood(histories, mu, s2, noise), prec


@_equation("EQ-MEAS-TRC-041")
def _search_ratio(histories: Sequence[DriftHistory]) -> tuple[float, str]:
    """Maximize the profile log-likelihood over the variance ratio.

    Args:
        histories: Histories with at least two readings each.

    Returns:
        The maximizing ratio ``q`` and the boundary label.

    References:
        [EQ-MEAS-TRC-041]. Grid scan on ``log q`` and golden-section search.

    """

    def value(log_q: float) -> float:
        """Return the profile log-likelihood at ``q = exp(log_q)``.

        Args:
            log_q: Logarithm of the variance ratio.

        Returns:
            The profile log-likelihood.

        References:
            [EQ-MEAS-TRC-041].

        """
        return _profile(histories, math.exp(log_q))[2]

    n_grid = int(round((_GRID_LOG_MAX - _GRID_LOG_MIN) / _GRID_STEP)) + 1
    xs = [_GRID_LOG_MIN + i * _GRID_STEP for i in range(n_grid)]
    ys = [value(x) for x in xs]
    zero = _profile(histories, 0.0)[2]
    i_best = max(range(n_grid), key=lambda i: ys[i])
    if i_best == n_grid - 1:
        return math.exp(xs[-1]), "search_limit"
    if i_best == 0:
        return (0.0, "noise_zero") if zero >= ys[0] else (math.exp(xs[0]), "")
    lo, hi = xs[i_best - 1], xs[i_best + 1]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = value(c), value(d)
    for _ in range(90):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = value(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = value(d)
    return math.exp(0.5 * (lo + hi)), ""


# ------------------------------------------------- stay probability averaged


@lru_cache(maxsize=8)
@_equation("EQ-MEAS-TRC-042")
def _legendre(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss-Legendre nodes and weights on ``(-1, 1)``.

    Args:
        n: Number of nodes.

    Returns:
        Nodes and weights from Newton iteration on the Legendre polynomial.

    References:
        [EQ-MEAS-TRC-042]. Gauss-Legendre quadrature (classical rule).

    """
    nodes: list[float] = []
    weights: list[float] = []
    for i in range(n):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


@_equation("EQ-MEAS-TRC-042")
@_scientific_method(
    "uncertis.filtered_stay_probability", operation="stats.reliability.stay_probability"
)
def filtered_stay_probability(
    horizon: float,
    drift: float,
    sigma: float,
    lower: float,
    upper: float,
    state_mean: float,
    state_variance: float,
    *,
    order: int = 16,
) -> float:
    """Return the probability of staying inside the limits for a horizon.

    The error at the last reading is ``N(state_mean, state_variance)``
    (the filtered state) and then evolves as a Brownian motion with drift;
    the result is the integral over ``lower < x < upper`` of the stay
    probability ``S(horizon; x)`` of
    :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_stay_probability`
    times the density of the state (derived here); a state outside the
    limits contributes zero. The integral is composite Gauss-Legendre on
    panels that are refined geometrically towards both limits and placed at
    multiples of the state standard deviation.

    Args:
        horizon: Non-negative time from the last reading.
        drift: Drift rate.
        sigma: Positive diffusion.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit, larger than ``lower``.
        state_mean: Filtered mean of the error.
        state_variance: Non-negative filtered variance of the error.
        order: Number of Gauss-Legendre nodes per panel, 4 to 64.

    Returns:
        The probability, between zero and one. With zero variance it is
        ``S`` at the mean (zero if the mean is outside the band); with zero
        horizon it is the probability that the state is inside the band.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-042].

    """
    h = _non_negative(horizon, "horizon")
    mu = require_finite_real(drift, name="drift")
    sig = _positive(sigma, "sigma")
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    if hi <= lo:
        raise ValueError("upper must exceed lower")
    m = require_finite_real(state_mean, name="state_mean")
    var = _non_negative(state_variance, "state_variance")
    if not 4 <= order <= 64:
        raise ValueError("order must lie between 4 and 64")
    if var == 0.0:
        if not lo < m < hi:
            return 0.0
        return brownian_stay_probability(h, mu, sig, lo, hi, m)
    sd = math.sqrt(var)
    norm = NormalDist(m, sd)
    if h == 0.0:
        return norm.cdf(hi) - norm.cdf(lo)
    w = hi - lo
    cuts = {lo, hi}
    for j in range(1, 16):
        cuts.add(lo + w * 0.5**j)
        cuts.add(hi - w * 0.5**j)
    for k in (-8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8):
        x = m + k * sd
        if lo < x < hi:
            cuts.add(x)
    edges = sorted(cuts)
    nodes, weights = _legendre(order)
    total = 0.0
    inv = 1.0 / (sd * math.sqrt(2.0 * math.pi))
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b <= m - 9.0 * sd or a >= m + 9.0 * sd:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        acc = 0.0
        for t, wt in zip(nodes, weights, strict=True):
            x = mid + half * t
            dens = inv * math.exp(-0.5 * ((x - m) / sd) ** 2)
            if dens > 0.0:
                acc += wt * dens * brownian_stay_probability(h, mu, sig, lo, hi, x)
        total += half * acc
    return min(1.0, max(0.0, total))


# ------------------------------------------------------ age replacement


@dataclass(frozen=True)
class AgeReplacementCosts:
    """Costs and downtimes of an age-replacement policy.

    Args:
        replacement_cost: Cost ``c_r`` paid at every renewal (adjustment or
            replacement), positive.
        failure_cost: Extra cost ``c_o`` of a failure (the consequence of
            using the instrument out of tolerance until it is found),
            non-negative.
        downtime_preventive: Time ``d_p`` out of service for a preventive
            replacement, non-negative.
        downtime_failure: Time ``d_f`` out of service for a replacement after
            a failure, non-negative.
        downtime_cost_rate: Cost ``c_d`` per unit time of downtime,
            non-negative.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-TRC-043]. No mathematical equation is evaluated.

    """

    replacement_cost: float
    failure_cost: float = 0.0
    downtime_preventive: float = 0.0
    downtime_failure: float = 0.0
    downtime_cost_rate: float = 0.0

    @_equation("EQ-MEAS-TRC-043")
    def __post_init__(self) -> None:
        """Validate the costs.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-TRC-043]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self,
            "replacement_cost",
            _positive(self.replacement_cost, "replacement_cost"),
        )
        for name in (
            "failure_cost",
            "downtime_preventive",
            "downtime_failure",
            "downtime_cost_rate",
        ):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))


@_equation("EQ-MEAS-TRC-043")
def _cycle(
    age: float, eta: float, beta: float, costs: AgeReplacementCosts
) -> tuple[float, float, float]:
    """Return the expected cost and length of one cycle and ``F(age)``.

    Args:
        age: Replacement age, positive and finite.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs.

    Returns:
        ``(A, L, F)``: expected cost of a cycle, expected length of a cycle
        and the failure probability by the age.

    References:
        [EQ-MEAS-TRC-043].

    """
    x = (age / eta) ** beta
    surv = math.exp(-x)
    fail = -math.expm1(-x)
    mean_min = eta * math.gamma(1.0 + 1.0 / beta) * Gamma(1.0 / beta).cdf(x)
    cost = (
        costs.replacement_cost
        + costs.failure_cost * fail
        + costs.downtime_cost_rate
        * (costs.downtime_preventive * surv + costs.downtime_failure * fail)
    )
    length = mean_min + costs.downtime_preventive * surv + costs.downtime_failure * fail
    return cost, length, fail


@_equation("EQ-MEAS-TRC-043")
@_scientific_method(
    "uncertis.age_replacement_cost_rate",
    operation="engineering.maintenance.replacement_cost_rate",
)
def age_replacement_cost_rate(
    age: float, eta: float, beta: float, costs: AgeReplacementCosts
) -> float:
    """Return the long-run cost per unit time of age replacement.

    An instrument is replaced at age ``T`` or at its failure, whichever comes
    first. With the time to failure ``X`` Weibull, ``S(T) = P(X > T)`` and
    ``F = 1 - S``, a cycle costs on average
    ``A(T) = c_r + c_o F + c_d (d_p S + d_f F)`` and lasts on average
    ``L(T) = E[min(X, T)] + d_p S + d_f F``, and the cost rate is
    ``A / L`` (renewal-reward theorem, a classical result that was not read
    here and is checked by simulation).

    Args:
        age: Replacement age ``T``, positive; ``math.inf`` means run to
            failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-043].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if age == math.inf:
        mean = scale * math.gamma(1.0 + 1.0 / shape)
        a = costs.replacement_cost + costs.failure_cost
        a += costs.downtime_cost_rate * costs.downtime_failure
        return a / (mean + costs.downtime_failure)
    t = _positive(age, "age")
    cost, length, _ = _cycle(t, scale, shape, costs)
    return cost / length


@dataclass(frozen=True)
class OptimalReplacementAge:
    """Replacement age that minimizes the long-run cost rate.

    Args:
        age: The recommended age (``inf`` for run to failure).
        cost_rate: Cost rate at that age.
        failure_probability: Probability ``F(age)`` of a failure before it.
        run_to_failure_rate: Cost rate without preventive replacement.
        finite_minimum: Whether a finite age beats run to failure.
        capped: Whether the policy maximum replaced the minimizer.

    References:
        [EQ-MEAS-TRC-044]. No mathematical equation is evaluated.

    """

    age: float
    cost_rate: float
    failure_probability: float
    run_to_failure_rate: float
    finite_minimum: bool
    capped: bool


@_equation("EQ-MEAS-TRC-044")
def _stationary(
    age: float, eta: float, beta: float, costs: AgeReplacementCosts
) -> float:
    """Return the numerator of the derivative of the cost rate.

    Args:
        age: Replacement age.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs.

    Returns:
        ``G(T) = f (a L - A delta) - A S`` where ``a = c_o + c_d (d_f -
        d_p)``, ``delta = d_f - d_p``; ``C'(T) = G / L^2``.

    References:
        [EQ-MEAS-TRC-044].

    """
    cost, length, _ = _cycle(age, eta, beta, costs)
    x = float((age / eta) ** beta)
    surv = math.exp(-x)
    dens = beta / age * x * surv
    delta = costs.downtime_failure - costs.downtime_preventive
    a = costs.failure_cost + costs.downtime_cost_rate * delta
    return dens * (a * length - cost * delta) - cost * surv


@_equation("EQ-MEAS-TRC-044")
@_scientific_method(
    "uncertis.optimal_replacement_age",
    operation="engineering.maintenance.replacement_policy_optimum",
)
def optimal_replacement_age(
    eta: float,
    beta: float,
    costs: AgeReplacementCosts,
    *,
    max_age: float | None = None,
) -> OptimalReplacementAge:
    """Find the replacement age that minimizes the long-run cost rate.

    The cost rate is scanned on a grid of 800 values of ``(T / eta)^beta``
    between ``1e-12`` and ``50`` (log spaced), compared with the
    run-to-failure rate, and the best grid cell is refined by the root of the
    numerator of the derivative (derived here). If the best value is at the
    upper end of the grid or no finite age beats run to failure, the age is
    infinite.

    Args:
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-044].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    cap = None if max_age is None else _positive(max_age, "max_age")
    rtf = age_replacement_cost_rate(math.inf, scale, shape, costs)
    n_grid = 800
    lx0, lx1 = math.log(1e-12), math.log(50.0)
    ages = [
        scale * math.exp((lx0 + (lx1 - lx0) * i / (n_grid - 1)) / shape)
        for i in range(n_grid)
    ]
    rates = [age_replacement_cost_rate(a, scale, shape, costs) for a in ages]
    i_best = min(range(n_grid), key=lambda i: rates[i])
    best_age = ages[i_best]
    finite = i_best < n_grid - 1 and rates[i_best] < rtf
    if finite and 0 < i_best:
        lo, hi = ages[i_best - 1], ages[i_best + 1]
        g_lo = _stationary(lo, scale, shape, costs)
        g_hi = _stationary(hi, scale, shape, costs)
        if g_lo < 0.0 < g_hi:
            best_age = brent_root(
                lambda t: _stationary(t, scale, shape, costs),
                lo,
                hi,
                tolerance=1e-13 * hi,
            ).root
    chosen = best_age if finite else math.inf
    capped = False
    if cap is not None and chosen > cap:
        chosen = cap
        capped = True
    rate = age_replacement_cost_rate(chosen, scale, shape, costs)
    fail = 1.0 if chosen == math.inf else -math.expm1(-((chosen / scale) ** shape))
    return OptimalReplacementAge(
        age=chosen,
        cost_rate=rate,
        failure_probability=fail,
        run_to_failure_rate=rtf,
        finite_minimum=finite,
        capped=capped,
    )


@dataclass(frozen=True)
class ReplacementSimulation:
    """Result of a simulated age-replacement renewal process.

    Args:
        cost_rate: Total cost divided by total time.
        standard_error: Standard error of the ratio (delta method on the
            per-cycle sums).
        failure_fraction: Fraction of cycles that ended in a failure.
        n_cycles: Number of cycles.

    References:
        [EQ-MEAS-TRC-043]. No mathematical equation is evaluated.

    """

    cost_rate: float
    standard_error: float
    failure_fraction: float
    n_cycles: int


@_equation("EQ-MEAS-TRC-043")
@_scientific_method(
    "uncertis.simulate_age_replacement",
    operation="measurement.traceability.replacement_cost_simulation",
)
def simulate_age_replacement(
    age: float,
    eta: float,
    beta: float,
    costs: AgeReplacementCosts,
    *,
    n_cycles: int,
    seed: int,
) -> ReplacementSimulation:
    """Simulate the renewal process of age replacement.

    Each cycle draws a Weibull time to failure by inversion; if it is below
    ``age`` the cycle costs ``c_r + c_o + c_d d_f`` and lasts ``X + d_f``,
    otherwise it costs ``c_r + c_d d_p`` and lasts ``age + d_p``.

    Args:
        age: Replacement age, positive (finite).
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        n_cycles: Number of cycles, at least 2.
        seed: Seed of the random source.

    Returns:
        The simulated cost rate with a standard error.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-043] (a check, never an expected value).

    """
    t = _positive(age, "age")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if n_cycles < 2:
        raise ValueError("n_cycles must be at least 2")
    rng = random.Random(seed)
    cost_f = costs.replacement_cost + costs.failure_cost
    cost_f += costs.downtime_cost_rate * costs.downtime_failure
    cost_p = (
        costs.replacement_cost + costs.downtime_cost_rate * costs.downtime_preventive
    )
    sum_c = 0.0
    sum_l = 0.0
    sum_cc = 0.0
    sum_ll = 0.0
    sum_cl = 0.0
    fails = 0
    for _ in range(n_cycles):
        x = scale * (-math.log(1.0 - rng.random())) ** (1.0 / shape)
        if x < t:
            c, length = cost_f, x + costs.downtime_failure
            fails += 1
        else:
            c, length = cost_p, t + costs.downtime_preventive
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
