"""Profile-likelihood interval of the reversion time and an unknown noise variance.

:mod:`uncertis.measurement.estimation.bias_reversion_estimate` fits the level ``mu``,
the reversion time ``tau`` and the stationary standard deviation ``sigma`` of a
mean-reverting sensor bias from readings of a known reference, with the noise variance
``R`` of a reading as a known input and Wald intervals on the log scale. This module
adds two things the Wald route cannot give, both derived here.

Profile likelihood of the reversion time [EQ-MEAS-FUS-120]. With ``z_k = y_k -
r_k = mu + d_k + e_k`` the Kalman recursion of [EQ-MEAS-FUS-102] gives the
innovations ``v_k(mu) = a_k - mu x_k`` that are linear in the level: ``a_k`` is
the innovation of the readings ``z`` with ``mu = 0`` and ``x_k`` the innovation
of a record of ones, both with the innovation variances ``S_k`` of the model
(which do not depend on ``mu`` or on the readings). The log-likelihood is
therefore a quadratic in ``mu``, ``l(mu) = -(1/2) [n log 2 pi + sum log S_k +
sum a_k^2 / S_k - 2 mu sum a_k x_k / S_k + mu^2 sum x_k^2 / S_k]``, and its
maximum over ``mu`` is closed (the generalised least squares level
``sum a_k x_k / S_k`` over ``sum x_k^2 / S_k``, with variance ``1 /
sum x_k^2 / S_k``). The remaining maximization over ``log sigma`` is one
dimensional but the function of ``log sigma`` need not be unimodal (the
``sigma -> 0`` limit, a white-noise record, is a second maximum): it is
evaluated on a grid (step 0.5 about the sample deviation, coarser beyond
three units, extended upward while the best point is the last), and every grid
local maximum within 2 of the best grid value is refined by golden-section
search and three finite-difference Newton steps; the best result is kept.
A peak narrower than a grid cell and more than 2 below the best grid value
can still be missed. The profile at ``tau`` is the maximum over ``mu``
and ``sigma`` with ``tau`` held, so the maximum of the profile over ``tau``
is the full maximum of
:func:`~uncertis.measurement.estimation.bias_reversion_estimate.fit_bias_reversion`.

Likelihood-ratio interval [EQ-MEAS-FUS-121]. The interval is ``{tau : 2
(l_max - l_p(tau)) <= q}`` with ``q`` the level quantile of the chi-square law
with one degree of freedom, computed as the square of the normal quantile at
``(1 + level) / 2`` (an identity, since a squared standard normal variable has
that law). Each end is the root of ``2 (l_max - l_p(tau)) - q`` found by
geometric steps of a factor four away from the estimate until the profile has
fallen by ``q / 2`` and then Brent's method on the logarithm of ``tau``. The
search stops at the limits ``lower_limit`` (default ``0.02`` times the
smallest gap) and ``upper_limit`` (default ``1000`` times the record span; the
estimate is clipped into the two limits): if the profile has not fallen by ``q
/ 2`` there, the end is reported as open (``0`` or ``inf`` with a flag), which
is what a record short compared with ``tau`` produces. The end is the first
point of the factor-four grid whose deviance exceeds ``q`` and the root inside
the cell before it; a crossing that happens and reverses between two grid
points is not detected, and if a cell holds several roots Brent's method may
return any of them. The excess at each closed end is checked
(``ends_verified``). No claim is made here that the interval has the nominal coverage:
that is checked by seeded simulation, next to the Wald interval, in
:func:`reversion_interval_study`.

Unknown noise variance [EQ-MEAS-FUS-122], [EQ-MEAS-FUS-123]. The log-likelihood
of the same recursion is evaluated for any ``R >= 0`` (the existing function
refuses ``R = 0``); at a positive ``R`` it equals
:func:`~uncertis.measurement.estimation.bias_reversion_estimate.reversion_log_likelihood`.
``R`` and ``sigma`` are separate parameters only through the correlation of
neighbouring readings: when ``tau`` is small against the gaps every reading
is an independent ``N(mu, sigma^2 + R)`` draw and the likelihood depends on
``sigma^2 + R`` alone, so the information matrix is singular. The fit does not
always say so: a nearly singular information matrix can still be positive
definite, so ``identified`` also requires a condition number of the
information (largest over smallest eigenvalue) of at most ``1e3``, a
threshold chosen here and not derived. The fit maximizes the likelihood over ``(log
tau, log sigma, log R)`` (the level profiled out in closed form) by
Nelder-Mead from the best of a grid of starts and, separately, over ``(log
tau, log sigma)`` with ``R = 0``; when the interior maximum is not larger than
the boundary maximum by more than ``1e-8`` the estimate is the boundary
``R = 0`` and ``boundary`` is true (its interval is ``nan``). The intervals
are Wald intervals on the log scale from the central-difference Hessian of
the profile log-likelihood in ``(log tau, log sigma, log R)`` (the
log-likelihood with the level maximized out; its Hessian is the Schur
complement of the full information, whose inverse is the covariance of the
three covariance parameters). The level has the standard error ``1 /
sqrt(sum x_k^2 / S_k)`` given the covariance parameters, which ignores their
estimation. Coverage of these intervals is reported by simulation, not
asserted to be nominal.

What is derived and what is classical. The closed-form level, the profile, the
likelihood-ratio interval with open ends, the identification statement and the
Schur-complement covariance are derived here. Maximum likelihood, the
likelihood-ratio interval, Brent's root finder, golden-section search and
Nelder-Mead are classical; the first two were not read for this module and
nothing here relies on a published result about them (every property is
checked in the tests against a dense Gaussian likelihood, brute-force
maximization or seeded simulation).

Not provided: several sensors, a trending bias, an unknown reference, a
non-stationary start, a confidence interval of ``R`` at the boundary, a
likelihood-ratio interval of ``sigma`` or ``R`` and a bootstrap correction of
the likelihood-ratio threshold.

References:
    [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-121], [EQ-MEAS-FUS-122],
    [EQ-MEAS-FUS-123], [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-104],
    [EQ-MEAS-FUS-014].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.estimation.bias_reversion_estimate import (
    ReversionFit,
    fit_bias_reversion,
    simulate_bias_readings,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.linalg.dense import Matrix, symmetric_eigen
from uncertis.numerics.optimize import brent_root, central_hessian, minimize_nelder_mead

__all__ = [
    "NoiseReversionFit",
    "NoiseReversionStudy",
    "ReversionIntervalStudy",
    "ReversionProfileInterval",
    "ReversionProfilePoint",
    "fit_bias_reversion_unknown_noise",
    "noisy_reversion_log_likelihood",
    "noisy_reversion_study",
    "reversion_interval_study",
    "reversion_profile_interval",
    "reversion_profile_log_likelihood",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_GRID_OFFSETS = (
    (-6.0, -5.0, -4.0) + tuple(-3.0 + 0.5 * k for k in range(13)) + (4.0, 5.0)
)
_GRID_EXTENSIONS = 12
_REFINE_MARGIN = 2.0
_MAX_CONDITION = 1e3
_END_TOLERANCE = 1e-4
_BOUNDARY_GAIN = 1e-8
_MIN_READINGS = 5


@_equation("EQ-MEAS-FUS-102")
def _record(
    times: Sequence[float],
    readings: Sequence[float],
    reference: Sequence[float] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate a record and return its gaps and residuals.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings.
        reference: Known reference values (zero when ``None``).

    Returns:
        The gaps ``t_k - t_(k-1)`` and the residuals ``y_k - r_k``.

    Raises:
        ValueError: If the lengths disagree, fewer than five readings are
            given, a value is not finite or the times do not increase.

    References:
        [EQ-MEAS-FUS-102]. No mathematical equation is evaluated.

    """
    t = tuple(require_finite_real(v, name="times") for v in times)
    y = tuple(require_finite_real(v, name="readings") for v in readings)
    if len(t) != len(y):
        raise ValueError("times and readings must have one length")
    if len(t) < _MIN_READINGS:
        raise ValueError(f"at least {_MIN_READINGS} readings are required")
    if reference is None:
        ref = (0.0,) * len(y)
    else:
        ref = tuple(require_finite_real(v, name="reference") for v in reference)
        if len(ref) != len(y):
            raise ValueError("reference must have one value per reading")
    gaps = tuple(t[i + 1] - t[i] for i in range(len(t) - 1))
    if any(g <= 0.0 for g in gaps):
        raise ValueError("times must be strictly increasing")
    return gaps, tuple(a - b for a, b in zip(y, ref, strict=True))


@_equation("EQ-MEAS-FUS-102")
def _positive(value: float, name: str) -> float:
    """Return ``value`` if it is finite and positive.

    Args:
        value: The candidate.
        name: Name used in the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not finite and positive.

    References:
        [EQ-MEAS-FUS-102]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


@_equation("EQ-MEAS-FUS-122")
def _nonnegative(value: float, name: str) -> float:
    """Return ``value`` if it is finite and not negative.

    Args:
        value: The candidate.
        name: Name used in the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is negative or not finite.

    References:
        [EQ-MEAS-FUS-122]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v < 0.0:
        raise ValueError(f"{name} must not be negative")
    return v


@_equation("EQ-MEAS-FUS-121")
def _level_probability(value: float) -> float:
    """Return a confidence level in the open unit interval.

    Args:
        value: The candidate.

    Returns:
        The level as a float.

    Raises:
        ValueError: If it is not in ``(0, 1)``.

    References:
        [EQ-MEAS-FUS-121]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name="confidence")
    if not 0.0 < v < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return v


@_equation("EQ-MEAS-FUS-102")
def _transitions(gaps: Sequence[float], tau: float) -> tuple[tuple[float, float], ...]:
    """Return ``(phi, 1 - phi^2)`` for every gap.

    Args:
        gaps: Intervals between readings.
        tau: ``tau > 0``.

    Returns:
        ``(exp(-dt / tau), -expm1(-2 dt / tau))`` per gap; they do not depend
        on ``sigma`` or ``R``, so a search over ``sigma`` computes them once.

    References:
        [EQ-MEAS-FUS-102]. The exact transition of the deviation.

    """
    return tuple((math.exp(-dt / tau), -math.expm1(-2.0 * dt / tau)) for dt in gaps)


@_equation("EQ-MEAS-FUS-014")
@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-120")
def _passes(
    gaps: Sequence[float],
    z: Sequence[float],
    noise_variance: float,
    variance: float,
    tau: float,
    transitions: Sequence[tuple[float, float]] | None = None,
) -> tuple[float, float, float, float]:
    """Run the Kalman recursion on the readings and on a record of ones.

    The state is the deviation ``d`` in its stationary law at the first
    reading. The innovation variances do not depend on the readings or on
    the level, so the innovations of ``z - mu`` are ``a_k - mu x_k``, with
    ``a_k`` those of ``z`` and ``x_k`` those of a record of ones.

    Args:
        gaps: Intervals between readings.
        z: Residual record ``y_k - r_k``.
        noise_variance: ``R >= 0``.
        variance: ``sigma^2 > 0``.
        tau: ``tau > 0``.
        transitions: Output of :func:`_transitions` for the same gaps and
            ``tau`` (computed when ``None``).

    Returns:
        ``(sum log S_k, sum a_k^2 / S_k, sum a_k x_k / S_k, sum x_k^2 / S_k)``.

    References:
        [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-014].

    """
    trans = _transitions(gaps, tau) if transitions is None else transitions
    mean = 0.0
    ones = 0.0
    var = variance
    log_s = 0.0
    see = 0.0
    sxe = 0.0
    sxx = 0.0
    for k, zk in enumerate(z):
        if k > 0:
            phi, decay = trans[k - 1]
            mean *= phi
            ones *= phi
            var = variance * decay + phi * phi * var
        a = zk - mean
        x = 1.0 - ones
        s = var + noise_variance
        log_s += math.log(s)
        see += a * a / s
        sxe += a * x / s
        sxx += x * x / s
        gain = var / s
        mean += gain * a
        ones += gain * x
        var = var * noise_variance / s
    return log_s, see, sxe, sxx


@_equation("EQ-MEAS-FUS-120")
def _profile_value(moments: tuple[float, float, float, float], n: int) -> float:
    """Return the log-likelihood maximized over the level.

    Args:
        moments: The output of :func:`_passes`.
        n: Number of readings.

    Returns:
        ``-(1/2) [n log 2 pi + sum log S + sum a^2 / S - (sum a x / S)^2 /
        sum x^2 / S]``.

    References:
        [EQ-MEAS-FUS-120].

    """
    log_s, see, sxe, sxx = moments
    return -0.5 * (n * _LOG_TWO_PI + log_s + see - sxe * sxe / sxx)


@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-120")
def _level_value(
    moments: tuple[float, float, float, float], n: int, level: float
) -> float:
    """Return the log-likelihood at a given level.

    Args:
        moments: The output of :func:`_passes`.
        n: Number of readings.
        level: ``mu``.

    Returns:
        ``-(1/2) [n log 2 pi + sum log S + sum a^2 / S - 2 mu sum a x / S +
        mu^2 sum x^2 / S]``.

    References:
        [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-102].

    """
    log_s, see, sxe, sxx = moments
    return -0.5 * (
        n * _LOG_TWO_PI + log_s + see - 2.0 * level * sxe + level * level * sxx
    )


@_equation("EQ-MEAS-FUS-104")
def _spread(z: Sequence[float]) -> float:
    """Return the sample variance of the residuals.

    Args:
        z: Residual record.

    Returns:
        The sample variance, at least ``1e-300``.

    Raises:
        ValueError: If the residuals are all equal.

    References:
        [EQ-MEAS-FUS-104]. No mathematical equation is evaluated.

    """
    n = len(z)
    centre = math.fsum(z) / n
    value = math.fsum((v - centre) ** 2 for v in z) / (n - 1)
    if value <= 0.0:
        raise ValueError("the readings must not all be equal")
    return max(value, 1e-300)


@dataclass(frozen=True)
class ReversionProfilePoint:
    """Profile log-likelihood of the reversion time at one value.

    Attributes:
        reversion_time: The value ``tau`` at which the profile is evaluated.
        log_likelihood: ``max over (mu, sigma)`` of the log-likelihood.
        level: The maximizing level (the generalised least squares level).
        stationary_sd: The maximizing ``sigma``.
        level_variance: ``1 / sum x_k^2 / S_k``, the variance of the level at
            the maximizing covariance parameters.
        sd_at_lower_edge: Whether the maximum over ``sigma`` is at the lower
            edge of the search (the bias is negligible against the noise at
            this ``tau``).
        sd_at_upper_edge: Whether the maximum over ``sigma`` is still at the
            upper edge after the grid was extended twelve times by one unit
            of ``log sigma`` (the value is then a lower bound).

    References:
        [EQ-MEAS-FUS-120].

    """

    reversion_time: float
    log_likelihood: float
    level: float
    stationary_sd: float
    level_variance: float
    sd_at_lower_edge: bool
    sd_at_upper_edge: bool = False


@_equation("EQ-MEAS-FUS-120")
def _golden_newton(
    function: Callable[[float], float], low: float, high: float
) -> tuple[float, float]:
    """Maximize a smooth function on an interval that holds one maximum.

    Golden-section search down to a bracket of width 0.04, then three Newton
    steps with central differences (spacings 0.02, 0.005 and 0.001).

    Args:
        function: The function to maximize.
        low: Lower end of the interval.
        high: Upper end of the interval.

    Returns:
        The maximizing argument and the value there.

    References:
        [EQ-MEAS-FUS-120]. Golden-section search is classical and not read.

    """
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = low, high
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    fc, fd = function(c), function(d)
    while b - a > 0.04:
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = function(d)
    x, fx = (c, fc) if fc >= fd else (d, fd)
    for h in (0.02, 0.005, 0.001):
        lower, upper = function(x - h), function(x + h)
        curvature = (upper - 2.0 * fx + lower) / (h * h)
        if curvature >= 0.0:
            break
        step = -(upper - lower) / (2.0 * h) / curvature
        step = max(-0.1, min(0.1, step))
        trial = x + step
        value = function(trial)
        if value >= fx:
            x, fx = trial, value
    return x, fx


@_equation("EQ-MEAS-FUS-120")
def _profile_at(
    gaps: Sequence[float],
    z: Sequence[float],
    noise_variance: float,
    tau: float,
    centre: float,
) -> ReversionProfilePoint:
    """Return the profile log-likelihood at one reversion time.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        noise_variance: ``R > 0``.
        tau: ``tau > 0``.
        centre: ``log`` of the sample standard deviation of ``z``, the centre
            of the search over ``log sigma``.

    Returns:
        The :class:`ReversionProfilePoint`.

    References:
        [EQ-MEAS-FUS-120].

    """
    n = len(z)
    trans = _transitions(gaps, tau)

    def value(log_sd: float) -> float:
        """Return the level-profiled log-likelihood at ``log sigma``.

        Args:
            log_sd: ``log sigma``.

        Returns:
            The log-likelihood maximized over the level.

        References:
            [EQ-MEAS-FUS-120].

        """
        return _profile_value(
            _passes(gaps, z, noise_variance, math.exp(2.0 * log_sd), tau, trans), n
        )

    grid = [centre + o for o in _GRID_OFFSETS]
    values = [value(g) for g in grid]
    extended = 0
    while (
        max(range(len(grid)), key=lambda i: values[i]) == len(grid) - 1
        and extended < _GRID_EXTENSIONS
    ):
        grid.append(grid[-1] + 1.0)
        values.append(value(grid[-1]))
        extended += 1
    top = max(values)
    last = len(grid) - 1
    log_sd, best_value = grid[0], values[0]
    for i, v in enumerate(values):
        left = values[i - 1] if i > 0 else -math.inf
        right = values[i + 1] if i < last else -math.inf
        if v < left or v < right or v < top - _REFINE_MARGIN:
            continue
        x, fx = _golden_newton(value, grid[max(i - 1, 0)], grid[min(i + 1, last)])
        if fx > best_value:
            log_sd, best_value = x, fx
    for g, v in zip(grid, values, strict=True):
        if v > best_value:
            log_sd, best_value = g, v
    moments = _passes(gaps, z, noise_variance, math.exp(2.0 * log_sd), tau, trans)
    return ReversionProfilePoint(
        reversion_time=tau,
        log_likelihood=_profile_value(moments, n),
        level=moments[2] / moments[3],
        stationary_sd=math.exp(log_sd),
        level_variance=1.0 / moments[3],
        sd_at_lower_edge=log_sd <= grid[0] + 0.1,
        sd_at_upper_edge=extended == _GRID_EXTENSIONS and log_sd >= grid[-1] - 0.1,
    )


@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-120")
@_scientific_method(
    "uncertis.reversion_profile_log_likelihood",
    operation="measurement.estimation.profile_likelihood",
)
def reversion_profile_log_likelihood(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    reversion_time: float,
    *,
    reference: Sequence[float] | None = None,
) -> ReversionProfilePoint:
    """Return the profile log-likelihood of the reversion time at ``tau``.

    The level and the stationary standard deviation are maximized for the
    given ``tau``: the level in closed form, the standard deviation by a
    search over its logarithm.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R > 0``, the known error variance of a reading.
        reversion_time: ``tau > 0`` at which the profile is evaluated.
        reference: Known reference values ``r_k`` (zero when ``None``).

    Returns:
        The :class:`ReversionProfilePoint`.

    Raises:
        ValueError: If the record is invalid (fewer than five readings, equal
            readings, times not increasing) or a parameter is not finite and
            positive.

    Equation:
        [EQ-MEAS-FUS-120].

    References:
        [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-102].

    """
    gaps, z = _record(times, readings, reference)
    r = _positive(noise_variance, "noise_variance")
    tau = _positive(reversion_time, "reversion_time")
    return _profile_at(gaps, z, r, tau, 0.5 * math.log(_spread(z)))


@dataclass(frozen=True)
class ReversionProfileInterval:
    """Likelihood-ratio interval of the reversion time.

    Attributes:
        confidence: Confidence level.
        threshold: ``q``, the chi-square quantile with one degree of freedom
            (the square of the normal quantile at ``(1 + level) / 2``).
        reversion_time: The estimate ``tau_hat`` of the full fit.
        log_likelihood_max: The full maximum of the log-likelihood.
        lower: Lower end (``0.0`` when open).
        upper: Upper end (``inf`` when open).
        lower_open: Whether the profile did not fall by ``q / 2`` down to
            ``lower_limit``.
        upper_open: Whether it did not fall by ``q / 2`` up to
            ``upper_limit``.
        lower_limit: Smallest ``tau`` searched.
        upper_limit: Largest ``tau`` searched.
        evaluations: Number of profile evaluations used.
        maximum_confirmed: Whether no evaluated profile value exceeded the
            maximum of the fit by more than ``1e-7`` (false means the fit
            was not the global maximum).
        ends_verified: Whether the excess ``2 (l_max - l_p) - q`` at each
            closed end is at most ``1e-4`` in absolute value (false means
            Brent's method stopped on a jump of the profile or the bracket
            held no clean crossing; an open end is not tested).

    References:
        [EQ-MEAS-FUS-121].

    """

    confidence: float
    threshold: float
    reversion_time: float
    log_likelihood_max: float
    lower: float
    upper: float
    lower_open: bool
    upper_open: bool
    lower_limit: float
    upper_limit: float
    evaluations: int
    maximum_confirmed: bool
    ends_verified: bool = True


@_equation("EQ-MEAS-FUS-120")
@_equation("EQ-MEAS-FUS-121")
def _interval_from_record(
    gaps: Sequence[float],
    z: Sequence[float],
    noise_variance: float,
    fit: ReversionFit,
    confidence: float,
    lower_limit: float | None,
    upper_limit: float | None,
) -> ReversionProfileInterval:
    """Build the likelihood-ratio interval from a validated record and a fit.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        noise_variance: ``R > 0``.
        fit: The maximum-likelihood fit of the record.
        confidence: Confidence level.
        lower_limit: Smallest ``tau`` searched (default ``0.02`` smallest gap).
        upper_limit: Largest ``tau`` searched (default ``1000`` span). The
            estimate is clipped into the limits.

    Returns:
        The :class:`ReversionProfileInterval`.

    References:
        [EQ-MEAS-FUS-121], [EQ-MEAS-FUS-120].

    """
    span = math.fsum(gaps)
    low_lim = 0.02 * min(gaps) if lower_limit is None else lower_limit
    up_lim = 1000.0 * span if upper_limit is None else upper_limit
    if low_lim >= up_lim:
        raise ValueError("lower_limit must be below upper_limit")
    centre = 0.5 * math.log(_spread(z))
    count = 0
    seen = -math.inf
    worst_root = 0.0

    def profile(log_tau: float) -> float:
        """Return the profile log-likelihood at ``log tau`` and record it.

        Args:
            log_tau: ``log tau``.

        Returns:
            The profile log-likelihood.

        References:
            [EQ-MEAS-FUS-120].

        """
        nonlocal count, seen
        count += 1
        value = _profile_at(gaps, z, noise_variance, math.exp(log_tau), centre)
        seen = max(seen, value.log_likelihood)
        return value.log_likelihood

    tau_hat = min(max(fit.reversion_time, low_lim), up_lim)
    l_max = max(fit.log_likelihood, profile(math.log(tau_hat)))
    q = NormalDist().inv_cdf(0.5 + confidence / 2.0) ** 2

    def excess(log_tau: float) -> float:
        """Return ``2 (l_max - l_p(tau)) - q``.

        Args:
            log_tau: ``log tau``.

        Returns:
            The excess of the deviance over the threshold.

        References:
            [EQ-MEAS-FUS-121].

        """
        return 2.0 * (l_max - profile(log_tau)) - q

    def end(direction: float) -> tuple[float, bool]:
        """Find one end of the interval or report it open.

        Args:
            direction: ``+1`` for the upper end, ``-1`` for the lower end.

        Returns:
            The end and whether it is open.

        References:
            [EQ-MEAS-FUS-121].

        """
        nonlocal worst_root
        limit = up_lim if direction > 0 else low_lim
        current = tau_hat
        while True:
            if direction > 0:
                nxt = min(current * 4.0, limit)
                done = nxt <= current
            else:
                nxt = max(current / 4.0, limit)
                done = nxt >= current
            if done:
                return (math.inf if direction > 0 else 0.0), True
            if excess(math.log(nxt)) > 0.0:
                ends = sorted((math.log(current), math.log(nxt)))
                root = brent_root(excess, ends[0], ends[1], tolerance=1e-7)
                worst_root = max(worst_root, abs(root.value))
                return math.exp(root.root), False
            current = nxt
            if current == limit:
                return (math.inf if direction > 0 else 0.0), True

    lower, lower_open = end(-1.0)
    upper, upper_open = end(1.0)
    return ReversionProfileInterval(
        confidence=confidence,
        threshold=q,
        reversion_time=fit.reversion_time,
        log_likelihood_max=l_max,
        lower=lower,
        upper=upper,
        lower_open=lower_open,
        upper_open=upper_open,
        lower_limit=low_lim,
        upper_limit=up_lim,
        evaluations=count,
        maximum_confirmed=seen <= l_max + 1e-7,
        ends_verified=worst_root <= _END_TOLERANCE,
    )


@_equation("EQ-MEAS-FUS-104")
@_equation("EQ-MEAS-FUS-120")
@_equation("EQ-MEAS-FUS-121")
@_scientific_method(
    "uncertis.reversion_profile_interval",
    operation="stats.inference.confidence_interval",
)
def reversion_profile_interval(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    *,
    reference: Sequence[float] | None = None,
    confidence: float = 0.95,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
) -> ReversionProfileInterval:
    """Return the likelihood-ratio interval of the reversion time.

    The interval is ``{tau : 2 (l_max - l_p(tau)) <= q}``, with the full
    maximum from
    :func:`~uncertis.measurement.estimation.bias_reversion_estimate.fit_bias_reversion`
    and each end found by a bracketed root search on ``log tau``. An end the
    profile does not reach within the search limits is reported open.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R > 0``, the known error variance of a reading.
        reference: Known reference values ``r_k`` (zero when ``None``).
        confidence: Confidence level in ``(0, 1)``.
        lower_limit: Smallest ``tau`` searched (default ``0.02`` times the
            smallest gap).
        upper_limit: Largest ``tau`` searched (default ``1000`` times the
            record span).

    Returns:
        The :class:`ReversionProfileInterval`.

    Raises:
        ValueError: If the record or an argument is invalid, or a limit is
            not positive or the limits are not ordered.

    Equation:
        [EQ-MEAS-FUS-121].

    References:
        [EQ-MEAS-FUS-121], [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-104].

    """
    gaps, z = _record(times, readings, reference)
    r = _positive(noise_variance, "noise_variance")
    conf = _level_probability(confidence)
    low = None if lower_limit is None else _positive(lower_limit, "lower_limit")
    high = None if upper_limit is None else _positive(upper_limit, "upper_limit")
    if low is not None and high is not None and low >= high:
        raise ValueError("lower_limit must be below upper_limit")
    fit = fit_bias_reversion(times, readings, r, reference=reference, confidence=conf)
    return _interval_from_record(gaps, z, r, fit, conf, low, high)


@dataclass(frozen=True)
class ReversionIntervalStudy:
    """Coverage of the likelihood-ratio and Wald intervals over seeded records.

    Attributes:
        repetitions: Number of simulated records.
        wald_identified: Records whose Wald interval was computed.
        likelihood_coverage: Fraction of the ``repetitions`` records whose
            likelihood-ratio interval contains the true ``tau`` (an open end
            contains everything beyond it).
        likelihood_coverage_identified: The same fraction over the records
            with a Wald interval.
        wald_coverage: Fraction of the ``wald_identified`` records whose Wald
            interval contains the true ``tau``.
        lower_open: Records with an open lower end.
        upper_open: Records with an open upper end.
        maximum_unconfirmed: Records for which the fit was not the global
            maximum of the profile.

    References:
        [EQ-MEAS-FUS-121].

    """

    repetitions: int
    wald_identified: int
    likelihood_coverage: float
    likelihood_coverage_identified: float
    wald_coverage: float
    lower_open: int
    upper_open: int
    maximum_unconfirmed: int


@_equation("EQ-MEAS-FUS-104")
@_equation("EQ-MEAS-FUS-121")
@_scientific_method(
    "uncertis.reversion_interval_study",
    operation="measurement.estimation.reversion_interval_coverage",
)
def reversion_interval_study(
    times: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    repetitions: int,
    seed: int,
    *,
    confidence: float = 0.95,
) -> ReversionIntervalStudy:
    """Compare the coverage of the likelihood-ratio and the Wald interval.

    Args:
        times: Strictly increasing reading times (one design for all records).
        noise_variance: ``R > 0``, known.
        level: True ``mu``.
        reversion_time: True ``tau``.
        stationary_sd: True ``sigma``.
        repetitions: Number of records (at least two).
        seed: Seed; record ``r`` uses ``seed + r``.
        confidence: Confidence level of both intervals.

    Returns:
        The :class:`ReversionIntervalStudy`.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-FUS-121].

    References:
        [EQ-MEAS-FUS-121], [EQ-MEAS-FUS-104].

    """
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ValueError("repetitions must be an integer")
    if repetitions < 2:
        raise ValueError("repetitions must be at least two")
    conf = _level_probability(confidence)
    hits = 0
    hits_identified = 0
    wald_hits = 0
    identified = 0
    lower_open = 0
    upper_open = 0
    unconfirmed = 0
    for rep in range(repetitions):
        y, _ = simulate_bias_readings(
            times, noise_variance, level, reversion_time, stationary_sd, seed + rep
        )
        gaps, z = _record(times, y, None)
        fit = fit_bias_reversion(times, y, noise_variance, confidence=conf)
        ratio = _interval_from_record(gaps, z, noise_variance, fit, conf, None, None)
        inside = ratio.lower <= reversion_time <= ratio.upper
        hits += inside
        lower_open += ratio.lower_open
        upper_open += ratio.upper_open
        unconfirmed += not ratio.maximum_confirmed
        if fit.identified:
            identified += 1
            hits_identified += inside
            low, high = fit.reversion_time_interval
            wald_hits += low <= reversion_time <= high
    return ReversionIntervalStudy(
        repetitions=repetitions,
        wald_identified=identified,
        likelihood_coverage=hits / repetitions,
        likelihood_coverage_identified=(
            hits_identified / identified if identified else math.nan
        ),
        wald_coverage=wald_hits / identified if identified else math.nan,
        lower_open=lower_open,
        upper_open=upper_open,
        maximum_unconfirmed=unconfirmed,
    )


@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-122")
@_scientific_method(
    "uncertis.noisy_reversion_log_likelihood",
    operation="measurement.estimation.bias_reversion_likelihood",
)
def noisy_reversion_log_likelihood(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    *,
    reference: Sequence[float] | None = None,
) -> float:
    """Return the log density of the readings for any noise variance ``R >= 0``.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R >= 0`` (``R = 0`` is allowed here).
        level: ``mu``.
        reversion_time: ``tau > 0``.
        stationary_sd: ``sigma > 0``.
        reference: Known reference values ``r_k`` (zero when ``None``).

    Returns:
        The Gaussian log density of the record with covariance ``sigma^2
        exp(-|t_i - t_j| / tau) + R delta_ij``; at ``R > 0`` equal to
        :func:`~uncertis.measurement.estimation.bias_reversion_estimate.reversion_log_likelihood`.

    Raises:
        ValueError: If the record or a parameter is invalid.

    Equation:
        [EQ-MEAS-FUS-122].

    References:
        [EQ-MEAS-FUS-122], [EQ-MEAS-FUS-102].

    """
    gaps, z = _record(times, readings, reference)
    r = _nonnegative(noise_variance, "noise_variance")
    mu = require_finite_real(level, name="level")
    tau = _positive(reversion_time, "reversion_time")
    sd = _positive(stationary_sd, "stationary_sd")
    moments = _passes(gaps, z, r, sd * sd, tau)
    return _level_value(moments, len(z), mu)


@dataclass(frozen=True)
class NoiseReversionFit:
    """Maximum-likelihood fit with an unknown noise variance.

    Attributes:
        level: Estimated level ``mu``.
        reversion_time: Estimated ``tau``.
        stationary_sd: Estimated ``sigma``.
        noise_variance: Estimated ``R`` (``0.0`` at the boundary).
        log_likelihood: Maximized log density.
        boundary: Whether the estimate is the boundary ``R = 0`` (the
            interior maximum is not larger by more than ``1e-8``).
        identified: Whether the interior maximum was used and the information
            of ``(log tau, log sigma, log R)`` is positive definite with a
            condition number (largest over smallest eigenvalue) of at most
            ``1e3``. At the boundary the information of ``(log tau, log
            sigma)`` decides, by the same rule, whether the intervals of
            those two are computed (``nan`` otherwise).
        converged: Whether Nelder-Mead met its tolerance.
        confidence: Confidence level of the intervals.
        level_sd: ``1 / sqrt(sum x_k^2 / S_k)``, the standard error of the
            level given the covariance parameters.
        level_interval: ``mu_hat +- z level_sd``.
        reversion_time_interval: Wald interval of ``tau`` on the log scale.
        stationary_sd_interval: Wald interval of ``sigma`` on the log scale.
        noise_variance_interval: Wald interval of ``R`` on the log scale
            (``nan`` at the boundary or when not identified).
        covariance: Inverse of the observed information of the free log
            parameters, in the order ``(log tau, log sigma, log R)`` or
            ``(log tau, log sigma)`` at the boundary (``nan`` entries when
            the information is not positive definite or its condition
            number exceeds ``1e3``).
        information_condition: Condition number of the information (``nan``
            when it is not positive definite or could not be computed).
        total_variance: ``sigma^2 + R``, the variance of one reading about
            the level when readings are far apart against ``tau``.

    References:
        [EQ-MEAS-FUS-123].

    """

    level: float
    reversion_time: float
    stationary_sd: float
    noise_variance: float
    log_likelihood: float
    boundary: bool
    identified: bool
    converged: bool
    confidence: float
    level_sd: float
    level_interval: tuple[float, float]
    reversion_time_interval: tuple[float, float]
    stationary_sd_interval: tuple[float, float]
    noise_variance_interval: tuple[float, float]
    covariance: Matrix
    total_variance: float
    information_condition: float = math.nan


@_equation("EQ-MEAS-FUS-122")
def _noise_objective(
    gaps: Sequence[float], z: Sequence[float], boundary: bool
) -> Callable[[Sequence[float]], float]:
    """Return the negative level-profiled log-likelihood in the log parameters.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        boundary: Whether ``R`` is held at zero (two parameters).

    Returns:
        A function of ``(log tau, log sigma, log R)`` or, at the boundary, of
        ``(log tau, log sigma)``; ``+inf`` outside ``|x| <= 40``.

    References:
        [EQ-MEAS-FUS-122].

    """
    n = len(z)

    def objective(x: Sequence[float]) -> float:
        """Return ``-l_p`` at the log parameters.

        Args:
            x: The log parameters.

        Returns:
            The negative profile log-likelihood.

        References:
            [EQ-MEAS-FUS-122].

        """
        if any(abs(v) > 40.0 for v in x):
            return math.inf
        noise = 0.0 if boundary else math.exp(x[2])
        moments = _passes(gaps, z, noise, math.exp(2.0 * x[1]), math.exp(x[0]))
        return -_profile_value(moments, n)

    return objective


@_equation("EQ-MEAS-FUS-122")
def _noise_starts(
    gaps: Sequence[float], z: Sequence[float], boundary: bool
) -> list[tuple[float, ...]]:
    """Return starting points ordered from the best log-likelihood.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        boundary: Whether ``R`` is held at zero.

    Returns:
        Up to two starting points with different reversion times: the
        variance of the readings is split between ``sigma^2`` and ``R`` in
        the shares 0.15, 0.5 and 0.85 (the whole variance goes to ``sigma^2``
        at the boundary) for twelve reversion times ``2^k`` times the median
        gap, ``k = -2 .. 9``.

    References:
        [EQ-MEAS-FUS-122].

    """
    spread = _spread(z)
    median = sorted(gaps)[len(gaps) // 2]
    objective = _noise_objective(gaps, z, boundary)
    shares = (1.0,) if boundary else (0.15, 0.5, 0.85)
    trials: list[tuple[float, tuple[float, ...]]] = []
    for k in range(-2, 10):
        log_tau = math.log(median * 2.0**k)
        for share in shares:
            point: tuple[float, ...] = (log_tau, 0.5 * math.log(share * spread))
            if not boundary:
                point += (math.log((1.0 - share) * spread),)
            trials.append((objective(point), point))
    trials.sort(key=lambda item: item[0])
    chosen: list[tuple[float, ...]] = []
    for _, point in trials:
        if all(abs(point[0] - c[0]) > 1e-9 for c in chosen):
            chosen.append(point)
        if len(chosen) == 2:
            break
    return chosen


@_equation("EQ-MEAS-FUS-122")
def _maximize_noise(
    gaps: Sequence[float], z: Sequence[float], boundary: bool
) -> tuple[tuple[float, ...], float, bool]:
    """Maximize the level-profiled log-likelihood by Nelder-Mead.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        boundary: Whether ``R`` is held at zero.

    Returns:
        The maximizing log parameters, the maximum and the convergence flag.
        Each of the two best starts is run and the better result is restarted
        once.

    References:
        [EQ-MEAS-FUS-122].

    """
    objective = _noise_objective(gaps, z, boundary)
    runs = [
        minimize_nelder_mead(
            objective, start, initial_step=0.25, tolerance=1e-13, max_evaluations=4000
        )
        for start in _noise_starts(gaps, z, boundary)
    ]
    first = min(runs, key=lambda run: run.value)
    again = minimize_nelder_mead(
        objective, first.x, initial_step=0.05, tolerance=1e-14, max_evaluations=4000
    )
    best = again if again.value <= first.value else first
    return best.x, -best.value, best.converged


@_equation("EQ-MEAS-FUS-104")
@_equation("EQ-MEAS-FUS-123")
def _wald(
    centre: float, variance: float, z_value: float, positive: bool
) -> tuple[float, float]:
    """Return a Wald interval, on the log scale when ``positive``.

    Args:
        centre: The estimate (its logarithm when ``positive``).
        variance: Variance of the estimate on the scale used.
        z_value: Normal quantile.
        positive: Whether the interval is exponentiated.

    Returns:
        The interval; ``nan`` ends when the variance is not positive.

    References:
        [EQ-MEAS-FUS-104], [EQ-MEAS-FUS-123].

    """
    if not variance > 0.0:
        return (math.nan, math.nan)
    half = z_value * math.sqrt(variance)
    lo, hi = centre - half, centre + half
    if positive:
        return (math.exp(lo), math.exp(min(hi, 700.0)))
    return (lo, hi)


@_equation("EQ-MEAS-FUS-104")
@_equation("EQ-MEAS-FUS-122")
@_equation("EQ-MEAS-FUS-123")
@_scientific_method(
    "uncertis.fit_bias_reversion_unknown_noise",
    operation="measurement.estimation.bias_reversion_fit",
)
def fit_bias_reversion_unknown_noise(
    times: Sequence[float],
    readings: Sequence[float],
    *,
    reference: Sequence[float] | None = None,
    confidence: float = 0.95,
) -> NoiseReversionFit:
    """Fit the level, reversion time, spread and noise variance of a bias.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        reference: Known reference values ``r_k`` (zero when ``None``).
        confidence: Confidence level of the Wald intervals.

    Returns:
        The :class:`NoiseReversionFit`. When the interior maximum exceeds the
        maximum at ``R = 0`` by at most ``1e-8`` the boundary estimate is
        returned with ``boundary`` true.

    Raises:
        ValueError: If the record is invalid (fewer than five readings, equal
            readings, times not increasing) or the confidence is not in
            ``(0, 1)``.

    Equation:
        [EQ-MEAS-FUS-123], [EQ-MEAS-FUS-122].

    References:
        [EQ-MEAS-FUS-123], [EQ-MEAS-FUS-122], [EQ-MEAS-FUS-104].

    """
    gaps, z = _record(times, readings, reference)
    conf = _level_probability(confidence)
    interior_x, interior_value, interior_ok = _maximize_noise(gaps, z, False)
    edge_x, edge_value, edge_ok = _maximize_noise(gaps, z, True)
    boundary = edge_value >= interior_value - _BOUNDARY_GAIN
    if boundary:
        x, value, ok = edge_x, edge_value, edge_ok
        noise = 0.0
    else:
        x, value, ok = interior_x, interior_value, interior_ok
        noise = math.exp(x[2])
    tau, sd = math.exp(x[0]), math.exp(x[1])
    moments = _passes(gaps, z, noise, sd * sd, tau)
    level = moments[2] / moments[3]
    level_sd = 1.0 / math.sqrt(moments[3])
    objective = _noise_objective(gaps, z, boundary)
    size = len(x)
    nan = math.nan
    condition = nan
    try:
        hessian, _ = central_hessian(objective, x)
        eigenvalues, _vectors = symmetric_eigen(hessian)
        if eigenvalues[0] > 0.0:
            condition = eigenvalues[-1] / eigenvalues[0]
        cov = inverse_spd(hessian)
        positive = (
            all(cov[i][i] > 0.0 for i in range(size)) and condition <= _MAX_CONDITION
        )
    except (ValueError, ArithmeticError):
        positive = False
        cov = tuple((nan,) * size for _ in range(size))
    if not positive:
        cov = tuple((nan,) * size for _ in range(size))
    zq = NormalDist().inv_cdf(0.5 + conf / 2.0)
    var = [cov[i][i] if positive else nan for i in range(size)]
    noise_interval = (nan, nan) if boundary else _wald(x[2], var[2], zq, True)
    return NoiseReversionFit(
        level=level,
        reversion_time=tau,
        stationary_sd=sd,
        noise_variance=noise,
        log_likelihood=value,
        boundary=boundary,
        identified=positive and not boundary and ok,
        converged=ok,
        confidence=conf,
        level_sd=level_sd,
        level_interval=(level - zq * level_sd, level + zq * level_sd),
        reversion_time_interval=_wald(x[0], var[0], zq, True),
        stationary_sd_interval=_wald(x[1], var[1], zq, True),
        noise_variance_interval=noise_interval,
        covariance=cov,
        total_variance=sd * sd + noise,
        information_condition=condition,
    )


@dataclass(frozen=True)
class NoiseReversionStudy:
    """Behaviour of the fit with an unknown noise variance over seeded records.

    Attributes:
        repetitions: Number of simulated records.
        interior: Records whose estimate has ``R > 0``.
        boundary: Records whose estimate is ``R = 0``.
        identified: Records with a positive definite information at an
            interior estimate.
        level_coverage: Fraction of all records whose level interval contains
            ``mu``.
        reversion_time_coverage: Fraction of the identified records whose
            interval contains ``tau``.
        stationary_sd_coverage: The same for ``sigma``.
        noise_variance_coverage: The same for ``R``.
        log_noise_error: Mean of ``log(R_hat / R)`` over the identified
            records.
        log_noise_error_se: Its Monte Carlo standard error.

    References:
        [EQ-MEAS-FUS-123].

    """

    repetitions: int
    interior: int
    boundary: int
    identified: int
    level_coverage: float
    reversion_time_coverage: float
    stationary_sd_coverage: float
    noise_variance_coverage: float
    log_noise_error: float
    log_noise_error_se: float


@_equation("EQ-MEAS-FUS-122")
@_equation("EQ-MEAS-FUS-123")
@_scientific_method(
    "uncertis.noisy_reversion_study",
    operation="measurement.estimation.reversion_simulation_coverage",
)
def noisy_reversion_study(
    times: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    repetitions: int,
    seed: int,
    *,
    confidence: float = 0.95,
) -> NoiseReversionStudy:
    """Fit simulated records with ``R`` unknown and report the coverage.

    Args:
        times: Strictly increasing reading times (one design for all records).
        noise_variance: True ``R > 0``, used to simulate and not to fit.
        level: True ``mu``.
        reversion_time: True ``tau``.
        stationary_sd: True ``sigma``.
        repetitions: Number of records (at least two).
        seed: Seed; record ``r`` uses ``seed + r``.
        confidence: Confidence level of the intervals.

    Returns:
        The :class:`NoiseReversionStudy`.

    Raises:
        ValueError: If an argument is invalid or no record was identified.

    Equation:
        [EQ-MEAS-FUS-123].

    References:
        [EQ-MEAS-FUS-123], [EQ-MEAS-FUS-122].

    """
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ValueError("repetitions must be an integer")
    if repetitions < 2:
        raise ValueError("repetitions must be at least two")
    conf = _level_probability(confidence)
    hits = [0, 0, 0, 0]
    interior = 0
    edge = 0
    errors: list[float] = []
    for rep in range(repetitions):
        y, _ = simulate_bias_readings(
            times, noise_variance, level, reversion_time, stationary_sd, seed + rep
        )
        fit = fit_bias_reversion_unknown_noise(times, y, confidence=conf)
        lo, hi = fit.level_interval
        hits[0] += lo <= level <= hi
        if fit.boundary:
            edge += 1
            continue
        interior += 1
        if not fit.identified:
            continue
        errors.append(math.log(fit.noise_variance / noise_variance))
        for k, (a, b), truth in (
            (1, fit.reversion_time_interval, reversion_time),
            (2, fit.stationary_sd_interval, stationary_sd),
            (3, fit.noise_variance_interval, noise_variance),
        ):
            hits[k] += a <= truth <= b
    count = len(errors)
    if count < 2:
        raise ValueError("fewer than two records were identified")
    mean = math.fsum(errors) / count
    var = math.fsum((v - mean) ** 2 for v in errors) / (count - 1)
    return NoiseReversionStudy(
        repetitions=repetitions,
        interior=interior,
        boundary=edge,
        identified=count,
        level_coverage=hits[0] / repetitions,
        reversion_time_coverage=hits[1] / count,
        stationary_sd_coverage=hits[2] / count,
        noise_variance_coverage=hits[3] / count,
        log_noise_error=mean,
        log_noise_error_se=math.sqrt(var / count),
    )
