"""Maximum-likelihood reversion time of a mean-reverting sensor bias.

:mod:`uncertis.measurement.estimation.bias_dynamics` fuses a sensor whose bias is an
Ornstein-Uhlenbeck process around a level ``mu`` with a reversion time ``tau``
that the caller supplies. This module estimates ``tau``, the level and the
stationary standard deviation ``sigma`` of the bias from readings of a known
reference, that is, from the differences ``z_k = y_k - r_k`` between the
sensor readings ``y_k`` and the known reference values ``r_k``.

Model (derived here). With ``d_k`` the deviation of the bias from its level,
``z_k = mu + d_k + e_k`` with ``e_k ~ N(0, R)`` of known variance and ``d`` a
stationary Ornstein-Uhlenbeck process, ``Cov(d_i, d_j) = sigma^2
exp(-|t_i - t_j| / tau)``. Its exact transition over ``dt`` is
``d_k = phi d_(k-1) + w_k`` with ``phi = exp(-dt / tau)`` and
``Var w_k = sigma^2 (1 - phi^2)`` (the diffusion rate of
:class:`~uncertis.measurement.estimation.bias_dynamics.MeanRevertingBiasModel` is
``q_b = 2 sigma^2 / tau``). The readings are Gaussian with mean ``mu`` and
covariance ``sigma^2 exp(-|t_i - t_j| / tau) + R delta_ij``; their log
density is evaluated by the scalar Kalman filter on ``d`` started in the
stationary law at the first reading [EQ-MEAS-FUS-102], and equals the dense
Gaussian log density.

Score and information (derived here). The log-likelihood is differentiated
through the Kalman recursion by forward-mode dual numbers with respect to
``(mu, log tau, log sigma)`` [EQ-MEAS-FUS-103], so the score is exact (not a
finite difference). The observed information is the negative central
difference Jacobian of that score. The estimate maximizes the log-likelihood
by BFGS from a starting value found on a grid of reversion times
[EQ-MEAS-FUS-104].

Wald intervals (derived here). The covariance of the estimate is the inverse
of the observed information. The level has the interval ``mu_hat +- z se``;
``tau``, ``sigma`` and ``q_b = 2 sigma^2 / tau`` have the intervals
``exp(log estimate +- z se)`` built on the logarithm, with the standard error
of ``log q_b`` from the delta method (``log q_b = log 2 + 2 log sigma -
log tau``) [EQ-MEAS-FUS-104]. A parameter held fixed (the reversion time, the
level) is removed from the maximization and from the information. When the
information matrix is not positive definite (a likelihood that is flat in
some direction, as for a record much shorter than the reversion time) the
intervals are not computed (``nan``) and ``identified`` is false.

Not provided here: several sensors, a trending bias, an unknown reference and
a non-stationary start. An unknown noise variance and a profile-likelihood
interval of the reversion time are in
:mod:`uncertis.measurement.estimation.bias_reversion_profile`.

References:
    [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-103], [EQ-MEAS-FUS-104],
    [EQ-MEAS-FUS-082], [EQ-MEAS-FUS-014].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.estimation.bias_dynamics import MeanRevertingBiasModel
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.numerics.optimize import central_jacobian, minimize_bfgs

__all__ = [
    "ReversionFit",
    "ReversionStudy",
    "bias_reversion_study",
    "fit_bias_reversion",
    "reversion_log_likelihood",
    "reversion_model",
    "reversion_score",
    "simulate_bias_readings",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_NAMES = ("level", "log_reversion_time", "log_stationary_sd")


class _Dual:
    """Value and gradient of a quantity with respect to three parameters.

    Attributes:
        v: The value.
        g: Its partial derivatives with respect to the three parameters.

    References:
        [EQ-MEAS-FUS-103].

    """

    __slots__ = ("g", "v")

    @_equation("EQ-MEAS-FUS-103")
    def __init__(self, v: float, g: tuple[float, float, float]) -> None:
        """Store the value and the gradient.

        Args:
            v: The value.
            g: The three partial derivatives.

        References:
            [EQ-MEAS-FUS-103]. No mathematical equation is evaluated.

        """
        self.v = v
        self.g = g

    @_equation("EQ-MEAS-FUS-103")
    def __add__(self, other: _Dual | float) -> _Dual:
        """Return the sum.

        Args:
            other: A dual number or a constant.

        Returns:
            ``self + other`` with the sum rule.

        References:
            [EQ-MEAS-FUS-103].

        """
        if isinstance(other, _Dual):
            g = (
                self.g[0] + other.g[0],
                self.g[1] + other.g[1],
                self.g[2] + other.g[2],
            )
            return _Dual(self.v + other.v, g)
        return _Dual(self.v + other, self.g)

    __radd__ = __add__

    @_equation("EQ-MEAS-FUS-103")
    def __neg__(self) -> _Dual:
        """Return the negative.

        Returns:
            ``-self``.

        References:
            [EQ-MEAS-FUS-103].

        """
        return _Dual(-self.v, (-self.g[0], -self.g[1], -self.g[2]))

    @_equation("EQ-MEAS-FUS-103")
    def __sub__(self, other: _Dual | float) -> _Dual:
        """Return the difference.

        Args:
            other: A dual number or a constant.

        Returns:
            ``self - other``.

        References:
            [EQ-MEAS-FUS-103].

        """
        return self + (-other)

    @_equation("EQ-MEAS-FUS-103")
    def __rsub__(self, other: float) -> _Dual:
        """Return a constant minus this number.

        Args:
            other: The constant.

        Returns:
            ``other - self``.

        References:
            [EQ-MEAS-FUS-103].

        """
        return (-self) + other

    @_equation("EQ-MEAS-FUS-103")
    def __mul__(self, other: _Dual | float) -> _Dual:
        """Return the product.

        Args:
            other: A dual number or a constant.

        Returns:
            ``self * other`` with the product rule.

        References:
            [EQ-MEAS-FUS-103].

        """
        if isinstance(other, _Dual):
            g = (
                self.g[0] * other.v + self.v * other.g[0],
                self.g[1] * other.v + self.v * other.g[1],
                self.g[2] * other.v + self.v * other.g[2],
            )
            return _Dual(self.v * other.v, g)
        return _Dual(
            self.v * other,
            (self.g[0] * other, self.g[1] * other, self.g[2] * other),
        )

    __rmul__ = __mul__

    @_equation("EQ-MEAS-FUS-103")
    def __truediv__(self, other: _Dual | float) -> _Dual:
        """Return the quotient.

        Args:
            other: A dual number or a constant.

        Returns:
            ``self / other`` with the quotient rule.

        References:
            [EQ-MEAS-FUS-103].

        """
        if isinstance(other, _Dual):
            q = self.v / other.v
            g = (
                (self.g[0] - q * other.g[0]) / other.v,
                (self.g[1] - q * other.g[1]) / other.v,
                (self.g[2] - q * other.g[2]) / other.v,
            )
            return _Dual(q, g)
        return _Dual(
            self.v / other,
            (self.g[0] / other, self.g[1] / other, self.g[2] / other),
        )

    @_equation("EQ-MEAS-FUS-103")
    def __rtruediv__(self, other: float) -> _Dual:
        """Return a constant divided by this number.

        Args:
            other: The constant.

        Returns:
            ``other / self``.

        References:
            [EQ-MEAS-FUS-103].

        """
        q = other / self.v
        s = -q / self.v
        return _Dual(q, (self.g[0] * s, self.g[1] * s, self.g[2] * s))


@_equation("EQ-MEAS-FUS-103")
def _chain(x: _Dual, value: float, slope: float) -> _Dual:
    """Return the dual number of ``F(x)`` given ``F(x.v)`` and ``F'(x.v)``.

    Args:
        x: The argument.
        value: ``F(x.v)``.
        slope: ``F'(x.v)``.

    Returns:
        The number with value ``value`` and gradient ``slope * x.g``.

    References:
        [EQ-MEAS-FUS-103]. The chain rule is applied.

    """
    return _Dual(value, (slope * x.g[0], slope * x.g[1], slope * x.g[2]))


@_equation("EQ-MEAS-FUS-103")
def _exp(x: _Dual | float) -> _Dual | float:
    """Return ``exp(x)`` for a float or a dual number.

    Args:
        x: The argument.

    Returns:
        ``exp(x)``.

    References:
        [EQ-MEAS-FUS-103].

    """
    if isinstance(x, _Dual):
        e = math.exp(x.v)
        return _chain(x, e, e)
    return math.exp(x)


@_equation("EQ-MEAS-FUS-103")
def _expm1(x: _Dual | float) -> _Dual | float:
    """Return ``exp(x) - 1`` for a float or a dual number.

    Args:
        x: The argument.

    Returns:
        ``exp(x) - 1``, accurate near zero.

    References:
        [EQ-MEAS-FUS-103].

    """
    if isinstance(x, _Dual):
        return _chain(x, math.expm1(x.v), math.exp(x.v))
    return math.expm1(x)


@_equation("EQ-MEAS-FUS-103")
def _log(x: _Dual | float) -> _Dual | float:
    """Return ``log(x)`` for a float or a dual number.

    Args:
        x: The positive argument.

    Returns:
        ``log(x)``.

    References:
        [EQ-MEAS-FUS-103].

    """
    if isinstance(x, _Dual):
        return _chain(x, math.log(x.v), 1.0 / x.v)
    return math.log(x)


@_equation("EQ-MEAS-FUS-103")
def _value(x: _Dual | float) -> float:
    """Return the value of a float or a dual number.

    Args:
        x: The number.

    Returns:
        Its value.

    References:
        [EQ-MEAS-FUS-103]. No mathematical equation is evaluated.

    """
    return x.v if isinstance(x, _Dual) else x


@_equation("EQ-MEAS-FUS-014")
@_equation("EQ-MEAS-FUS-102")
def _kalman_loglik(
    gaps: Sequence[float],
    residuals: Sequence[float],
    noise_variance: float,
    level: _Dual | float,
    log_tau: _Dual | float,
    log_sd: _Dual | float,
) -> _Dual | float:
    """Evaluate the log density of the readings by the scalar Kalman filter.

    The same code serves floats and dual numbers, so the likelihood and its
    exact gradient come from one recursion.

    Args:
        gaps: Intervals between successive readings (positive).
        residuals: Readings minus the known reference.
        noise_variance: ``R``.
        level: ``mu``.
        log_tau: ``log tau``.
        log_sd: ``log sigma``.

    Returns:
        ``sum_k -0.5 (log 2 pi + log S_k + v_k^2 / S_k)``.

    References:
        [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-014].

    """
    sigma2 = _exp(2.0 * log_sd)
    rate = _exp(-log_tau)
    mean: _Dual | float = 0.0
    var: _Dual | float = sigma2
    total: _Dual | float = 0.0
    for k, z in enumerate(residuals):
        if k > 0:
            dt = gaps[k - 1]
            phi = _exp(-dt * rate)
            mean = phi * mean
            var = sigma2 * (-_expm1(-2.0 * dt * rate)) + phi * phi * var
        innovation = z - level - mean
        s = var + noise_variance
        total = total - 0.5 * (_LOG_TWO_PI + _log(s) + innovation * innovation / s)
        gain = var / s
        mean = mean + gain * innovation
        var = var * noise_variance / s
    return total


@_equation("EQ-MEAS-FUS-102")
def _checked(
    times: Sequence[float],
    readings: Sequence[float],
    reference: Sequence[float] | None,
    noise_variance: float,
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Validate the record and return the gaps and the residuals.

    Args:
        times: Increasing reading times.
        readings: The sensor readings.
        reference: Known reference values at the times (zero when ``None``).
        noise_variance: ``R``.

    Returns:
        The gaps ``t_k - t_(k-1)``, the residuals ``y_k - r_k`` and ``R``.

    Raises:
        ValueError: If the lengths disagree, fewer than two readings are
            given, the times do not increase, a value is not finite or the
            noise variance is not positive.

    References:
        [EQ-MEAS-FUS-102]. No mathematical equation is evaluated.

    """
    t = tuple(require_finite_real(v, name="times") for v in times)
    y = tuple(require_finite_real(v, name="readings") for v in readings)
    if len(t) != len(y):
        raise ValueError("times and readings must have one length")
    if len(t) < 2:
        raise ValueError("at least two readings are required")
    if reference is None:
        ref = (0.0,) * len(y)
    else:
        ref = tuple(require_finite_real(v, name="reference") for v in reference)
        if len(ref) != len(y):
            raise ValueError("reference must have one value per reading")
    r = require_finite_real(noise_variance, name="noise_variance")
    if r <= 0.0:
        raise ValueError("noise_variance must be positive")
    gaps = tuple(t[i + 1] - t[i] for i in range(len(t) - 1))
    if any(g <= 0.0 for g in gaps):
        raise ValueError("times must be strictly increasing")
    return gaps, tuple(a - b for a, b in zip(y, ref, strict=True)), r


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


@_equation("EQ-MEAS-FUS-014")
@_equation("EQ-MEAS-FUS-102")
@_scientific_method(
    "uncertis.reversion_log_likelihood",
    operation="measurement.estimation.bias_reversion_likelihood",
)
def reversion_log_likelihood(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    *,
    reference: Sequence[float] | None = None,
) -> float:
    """Return the log density of the readings of a mean-reverting bias.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R > 0``, the known variance of a reading's error.
        level: ``mu``, the level the bias reverts to.
        reversion_time: ``tau > 0``.
        stationary_sd: ``sigma > 0``, the stationary standard deviation of
            the bias.
        reference: Known reference values ``r_k`` (zero when ``None``); the
            record is ``y_k - r_k = mu + d_k + e_k``.

    Returns:
        The Gaussian log density of the record under the model, equal to the
        dense Gaussian log density with covariance
        ``sigma^2 exp(-|t_i - t_j| / tau) + R delta_ij``.

    Raises:
        ValueError: If the record is invalid or a parameter is not finite or
            not positive.

    Equation:
        [EQ-MEAS-FUS-102].

    References:
        [EQ-MEAS-FUS-102]; the scalar Kalman recursion of [EQ-MEAS-FUS-014].

    """
    gaps, z, r = _checked(times, readings, reference, noise_variance)
    mu = require_finite_real(level, name="level")
    tau = _positive(reversion_time, "reversion_time")
    sd = _positive(stationary_sd, "stationary_sd")
    return float(_value(_kalman_loglik(gaps, z, r, mu, math.log(tau), math.log(sd))))


@_equation("EQ-MEAS-FUS-103")
@_scientific_method(
    "uncertis.reversion_score",
    operation="measurement.estimation.bias_reversion_likelihood",
)
def reversion_score(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    *,
    reference: Sequence[float] | None = None,
) -> tuple[float, Vector]:
    """Return the log-likelihood and its exact gradient.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R > 0``.
        level: ``mu``.
        reversion_time: ``tau > 0``.
        stationary_sd: ``sigma > 0``.
        reference: Known reference values (zero when ``None``).

    Returns:
        ``(l, (dl/dmu, dl/dlog(tau), dl/dlog(sigma)))``, the gradient by
        forward-mode differentiation of the Kalman recursion.

    Raises:
        ValueError: If the record is invalid or a parameter is not finite or
            not positive.

    Equation:
        [EQ-MEAS-FUS-103].

    References:
        [EQ-MEAS-FUS-103]; derived here.

    """
    gaps, z, r = _checked(times, readings, reference, noise_variance)
    mu = require_finite_real(level, name="level")
    tau = _positive(reversion_time, "reversion_time")
    sd = _positive(stationary_sd, "stationary_sd")
    return _score_at(gaps, z, r, (mu, math.log(tau), math.log(sd)))


@_equation("EQ-MEAS-FUS-103")
def _score_at(
    gaps: Sequence[float],
    residuals: Sequence[float],
    noise_variance: float,
    theta: Sequence[float],
) -> tuple[float, Vector]:
    """Return the log-likelihood and the gradient at ``theta``.

    Args:
        gaps: Intervals between readings.
        residuals: Readings minus the reference.
        noise_variance: ``R``.
        theta: ``(mu, log tau, log sigma)``.

    Returns:
        The value and the gradient with respect to ``theta``.

    References:
        [EQ-MEAS-FUS-103].

    """
    mu = _Dual(theta[0], (1.0, 0.0, 0.0))
    a = _Dual(theta[1], (0.0, 1.0, 0.0))
    c = _Dual(theta[2], (0.0, 0.0, 1.0))
    out = _kalman_loglik(gaps, residuals, noise_variance, mu, a, c)
    if not isinstance(out, _Dual):
        raise ValueError("the likelihood did not depend on the parameters")
    return out.v, out.g


@_equation("EQ-MEAS-FUS-082")
@_equation("EQ-MEAS-FUS-102")
@_scientific_method(
    "uncertis.reversion_model",
    operation="measurement.estimation.bias_reversion_likelihood",
)
def reversion_model(
    first_time: float,
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
) -> MeanRevertingBiasModel:
    """Return the fixed-reversion fusion model with the same likelihood.

    The record ``z_k = y_k - r_k`` is fused with
    ``MeanRevertingBiasModel.fuse(times, z, [], [])``: the quantity is the
    known reference, so its variance is a negligible ``1e-20`` with no
    drift, the bias starts in its stationary law one time unit before the
    first reading and the diffusion rate is ``2 sigma^2 / tau``.

    Args:
        first_time: Time of the first reading.
        noise_variance: ``R > 0``.
        level: ``mu``.
        reversion_time: ``tau > 0``.
        stationary_sd: ``sigma > 0``.

    Returns:
        The model; its ``fuse(...).log_likelihood`` on the record equals
        :func:`reversion_log_likelihood` to rounding.

    Raises:
        ValueError: If a parameter is not finite or not positive.

    Equation:
        [EQ-MEAS-FUS-102].

    References:
        [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-082].

    """
    tau = _positive(reversion_time, "reversion_time")
    sd = _positive(stationary_sd, "stationary_sd")
    return MeanRevertingBiasModel(
        quantity_rate=0.0,
        drift_rate=2.0 * sd * sd / tau,
        reversion_time=tau,
        fast_variance=_positive(noise_variance, "noise_variance"),
        reference_variance=1.0,
        quantity_prior_mean=0.0,
        quantity_prior_variance=1e-20,
        bias_level=require_finite_real(level, name="level"),
        bias_prior_mean=require_finite_real(level, name="level"),
        bias_prior_variance=sd * sd,
        initial_time=require_finite_real(first_time, name="first_time") - 1.0,
    )


@dataclass(frozen=True)
class ReversionFit:
    """Maximum-likelihood fit of a mean-reverting bias with Wald intervals.

    Attributes:
        level: Estimated (or fixed) level ``mu``.
        reversion_time: Estimated (or fixed) ``tau``.
        stationary_sd: Estimated stationary standard deviation ``sigma``.
        diffusion_rate: ``q_b = 2 sigma^2 / tau``.
        log_likelihood: Maximized log density of the record.
        free: Names of the parameters that were estimated, in the order of
            the score and the matrices.
        score: Gradient of the log-likelihood at the estimate with respect
            to the free coordinates ``(mu, log tau, log sigma)``.
        information: Observed information, minus the Hessian of the
            log-likelihood in those coordinates.
        covariance: Its inverse (all ``nan`` when it is not positive
            definite).
        confidence: Confidence level of the intervals.
        level_interval: Wald interval of ``mu``.
        reversion_time_interval: Wald interval of ``tau`` on the log scale.
        stationary_sd_interval: Wald interval of ``sigma`` on the log scale.
        diffusion_rate_interval: Delta-method interval of ``q_b`` on the log
            scale.
        identified: Whether the information is positive definite.
        converged: Whether the optimizer met a stopping tolerance.
        iterations: Optimizer iterations.

    References:
        [EQ-MEAS-FUS-104].

    """

    level: float
    reversion_time: float
    stationary_sd: float
    diffusion_rate: float
    log_likelihood: float
    free: tuple[str, ...]
    score: Vector
    information: Matrix
    covariance: Matrix
    confidence: float
    level_interval: tuple[float, float]
    reversion_time_interval: tuple[float, float]
    stationary_sd_interval: tuple[float, float]
    diffusion_rate_interval: tuple[float, float]
    identified: bool
    converged: bool
    iterations: int


@_equation("EQ-MEAS-FUS-104")
def _start(
    gaps: Sequence[float],
    z: Sequence[float],
    r: float,
    theta: list[float],
    free: Sequence[int],
) -> list[float]:
    """Return a starting point from moments and a grid of reversion times.

    Args:
        gaps: Intervals between readings.
        z: Residual record.
        r: Noise variance.
        theta: The full parameter vector with the fixed entries set.
        free: Indices of the free coordinates.

    Returns:
        The full vector with the free entries replaced: the mean for the
        level, the moment estimate ``max(Var z - R, 0.05 Var z)`` for
        ``sigma^2`` and, for the reversion time, the best of twelve values
        ``2^k`` times the median gap at those two.

    References:
        [EQ-MEAS-FUS-104].

    """
    n = len(z)
    centre = math.fsum(z) / n
    spread = math.fsum((v - centre) ** 2 for v in z) / (n - 1)
    sigma2 = max(spread - r, 0.05 * spread, 1e-12)
    out = list(theta)
    if 0 in free:
        out[0] = centre
    if 2 in free:
        out[2] = 0.5 * math.log(sigma2)
    if 1 in free:
        median = sorted(gaps)[len(gaps) // 2]
        best = -math.inf
        for k in range(-2, 10):
            trial = list(out)
            trial[1] = math.log(median * 2.0**k)
            value = float(_value(_kalman_loglik(gaps, z, r, *trial)))
            if value > best:
                best, out[1] = value, trial[1]
    return out


@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-103")
@_equation("EQ-MEAS-FUS-104")
@_scientific_method(
    "uncertis.fit_bias_reversion", operation="measurement.estimation.bias_reversion_fit"
)
def fit_bias_reversion(
    times: Sequence[float],
    readings: Sequence[float],
    noise_variance: float,
    *,
    reference: Sequence[float] | None = None,
    reversion_time: float | None = None,
    level: float | None = None,
    confidence: float = 0.95,
    max_iterations: int = 200,
) -> ReversionFit:
    """Estimate the level, reversion time and stationary spread of a bias.

    Args:
        times: Strictly increasing reading times.
        readings: The sensor readings ``y_k``.
        noise_variance: ``R > 0``, the known error variance of a reading.
        reference: Known reference values ``r_k`` (zero when ``None``).
        reversion_time: Hold ``tau`` at this value and estimate the other
            parameters (``None`` estimates it).
        level: Hold ``mu`` at this value (``None`` estimates it).
        confidence: Confidence level of the Wald intervals.
        max_iterations: Iteration limit of the optimizer.

    Returns:
        The :class:`ReversionFit`.

    Raises:
        ValueError: If the record is invalid, a held value is not valid, the
            confidence is not in ``(0, 1)`` or fewer readings than free
            parameters plus one are given.

    Equation:
        [EQ-MEAS-FUS-104].

    References:
        [EQ-MEAS-FUS-104], [EQ-MEAS-FUS-103], [EQ-MEAS-FUS-102].

    """
    gaps, z, r = _checked(times, readings, reference, noise_variance)
    conf = require_finite_real(confidence, name="confidence")
    if not 0.0 < conf < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    theta = [0.0, 0.0, 0.0]
    free = [0, 1, 2]
    if level is not None:
        theta[0] = require_finite_real(level, name="level")
        free.remove(0)
    if reversion_time is not None:
        theta[1] = math.log(_positive(reversion_time, "reversion_time"))
        free.remove(1)
    if len(z) < len(free) + 1:
        raise ValueError("too few readings for the number of free parameters")
    theta = _start(gaps, z, r, theta, free)

    def expand(x: Sequence[float]) -> list[float]:
        """Place the free coordinates into the full vector.

        Args:
            x: The free coordinates.

        Returns:
            The full parameter vector.

        References:
            [EQ-MEAS-FUS-104]. No mathematical equation is evaluated.

        """
        full = list(theta)
        for slot, value in zip(free, x, strict=True):
            full[slot] = value
        return full

    def negative(x: Sequence[float]) -> float:
        """Return the negative log-likelihood at the free coordinates.

        Args:
            x: The free coordinates.

        Returns:
            ``-l``.

        References:
            [EQ-MEAS-FUS-102].

        """
        return -float(_value(_kalman_loglik(gaps, z, r, *expand(x))))

    def gradient(x: Sequence[float]) -> Vector:
        """Return the gradient of the negative log-likelihood.

        Args:
            x: The free coordinates.

        Returns:
            ``-score`` on the free coordinates.

        References:
            [EQ-MEAS-FUS-103].

        """
        grad = _score_at(gaps, z, r, expand(x))[1]
        return tuple(-grad[i] for i in free)

    start = [theta[i] for i in free]
    result = minimize_bfgs(
        negative,
        start,
        gradient=gradient,
        gradient_tolerance=1e-7,
        max_iterations=max_iterations,
    )
    best = expand(result.x)
    value, full_score = _score_at(gaps, z, r, best)
    score = tuple(full_score[i] for i in free)
    jac, _ = central_jacobian(gradient, result.x)
    size = len(free)
    info = tuple(
        tuple(0.5 * (jac[i][j] + jac[j][i]) for j in range(size)) for i in range(size)
    )
    return _assemble(
        best, free, value, score, info, conf, result.converged, result.iterations
    )


@_equation("EQ-MEAS-FUS-104")
def _wide_exp(x: float) -> float:
    """Return ``exp(x)``, infinite instead of overflowing.

    Args:
        x: The exponent.

    Returns:
        ``exp(x)``; ``inf`` when it exceeds the float range; ``nan`` stays.

    References:
        [EQ-MEAS-FUS-104]. No mathematical equation is evaluated.

    """
    if x > 700.0:
        return math.inf
    return math.exp(x)


@_equation("EQ-MEAS-FUS-104")
def _assemble(
    theta: Sequence[float],
    free: Sequence[int],
    value: float,
    score: Vector,
    info: Matrix,
    conf: float,
    converged: bool,
    iterations: int,
) -> ReversionFit:
    """Build the fit record with the Wald intervals.

    Args:
        theta: The estimate ``(mu, log tau, log sigma)``.
        free: Indices of the estimated coordinates.
        value: The maximized log-likelihood.
        score: The score on the free coordinates.
        info: The observed information on the free coordinates.
        conf: Confidence level.
        converged: Optimizer flag.
        iterations: Optimizer iterations.

    Returns:
        The :class:`ReversionFit`.

    References:
        [EQ-MEAS-FUS-104].

    """
    size = len(free)
    nan = math.nan
    mu, a, c = theta
    tau, sd = math.exp(a), math.exp(c)
    q = 2.0 * sd * sd / tau
    try:
        cov = inverse_spd(info)
        identified = all(cov[i][i] > 0.0 for i in range(size))
    except (ValueError, ArithmeticError):
        identified = False
        cov = tuple((nan,) * size for _ in range(size))
    z = NormalDist().inv_cdf(0.5 + conf / 2.0)
    position = {slot: k for k, slot in enumerate(free)}

    def interval(
        index: int, weights: tuple[float, float, float], centre: float
    ) -> tuple[float, float]:
        """Return the Wald interval of a linear function of ``theta``.

        Args:
            index: ``0`` for a linear-scale interval, otherwise a log scale.
            weights: Gradient of the function with respect to ``theta``.
            centre: Value of the function at the estimate (a level, or the
                logarithm of the parameter).

        Returns:
            ``(lower, upper)``; the endpoint of a log-scale interval is
            exponentiated; a fixed parameter gives a degenerate interval.

        References:
            [EQ-MEAS-FUS-104].

        """
        used = [(position[s], w) for s, w in enumerate(weights) if w and s in position]
        if not used:
            ends = (centre, centre)
        elif not identified:
            ends = (nan, nan)
        else:
            var = math.fsum(wi * wj * cov[i][j] for i, wi in used for j, wj in used)
            half = z * math.sqrt(var)
            ends = (centre - half, centre + half)
        if index == 0:
            return ends
        return (_wide_exp(ends[0]), _wide_exp(ends[1]))

    return ReversionFit(
        mu,
        tau,
        sd,
        q,
        value,
        tuple(_NAMES[i] for i in free),
        score,
        info,
        cov,
        conf,
        interval(0, (1.0, 0.0, 0.0), mu),
        interval(1, (0.0, 1.0, 0.0), a),
        interval(1, (0.0, 0.0, 1.0), c),
        interval(1, (0.0, -1.0, 2.0), math.log(q)),
        identified,
        converged,
        iterations,
    )


@_equation("EQ-MEAS-FUS-082")
@_equation("EQ-MEAS-FUS-102")
def simulate_bias_readings(
    times: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    seed: int,
    *,
    reference: Sequence[float] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Simulate readings of a mean-reverting bias by its exact transition.

    Args:
        times: Strictly increasing reading times.
        noise_variance: ``R > 0``.
        level: ``mu``.
        reversion_time: ``tau > 0``.
        stationary_sd: ``sigma > 0``.
        seed: Seed of the generator.
        reference: Known reference values (zero when ``None``).

    Returns:
        ``(readings, bias)``: ``y_k = r_k + b_k + e_k`` and the simulated
        bias ``b_k = mu + d_k``, with ``d_1`` drawn from the stationary law
        and ``d_k = phi d_(k-1) + sqrt(sigma^2 (1 - phi^2)) xi``.

    Raises:
        ValueError: If the record or a parameter is invalid.

    Equation:
        [EQ-MEAS-FUS-102].

    References:
        [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-082].

    """
    zeros = (0.0,) * len(times)
    gaps, _, r = _checked(times, zeros, reference, noise_variance)
    mu = require_finite_real(level, name="level")
    tau = _positive(reversion_time, "reversion_time")
    sd = _positive(stationary_sd, "stationary_sd")
    ref = zeros if reference is None else tuple(reference)
    rng = random.Random(seed)
    d = sd * rng.gauss(0.0, 1.0)
    readings: list[float] = []
    bias: list[float] = []
    for k in range(len(times)):
        if k > 0:
            phi = math.exp(-gaps[k - 1] / tau)
            d = phi * d + sd * math.sqrt(-math.expm1(-2.0 * gaps[k - 1] / tau)) * (
                rng.gauss(0.0, 1.0)
            )
        bias.append(mu + d)
        readings.append(ref[k] + mu + d + math.sqrt(r) * rng.gauss(0.0, 1.0))
    return tuple(readings), tuple(bias)


@dataclass(frozen=True)
class ReversionStudy:
    """Bias and coverage of the maximum-likelihood fit over seeded records.

    Attributes:
        repetitions: Number of simulated records.
        fitted: Records whose fit was identified (information positive
            definite).
        level_error: Mean of ``mu_hat - mu`` over the fitted records.
        log_reversion_error: Mean of ``log(tau_hat / tau)``.
        log_sd_error: Mean of ``log(sigma_hat / sigma)``.
        log_reversion_error_se: Monte Carlo standard error of the mean of
            ``log(tau_hat / tau)``.
        level_coverage: Fraction of intervals containing ``mu``.
        reversion_time_coverage: Fraction containing ``tau``.
        stationary_sd_coverage: Fraction containing ``sigma``.

    References:
        [EQ-MEAS-FUS-104].

    """

    repetitions: int
    fitted: int
    level_error: float
    log_reversion_error: float
    log_sd_error: float
    log_reversion_error_se: float
    level_coverage: float
    reversion_time_coverage: float
    stationary_sd_coverage: float


@_equation("EQ-MEAS-FUS-102")
@_equation("EQ-MEAS-FUS-104")
@_scientific_method(
    "uncertis.bias_reversion_study",
    operation="measurement.estimation.reversion_simulation_coverage",
)
def bias_reversion_study(
    times: Sequence[float],
    noise_variance: float,
    level: float,
    reversion_time: float,
    stationary_sd: float,
    repetitions: int,
    seed: int,
    *,
    confidence: float = 0.95,
) -> ReversionStudy:
    """Fit simulated records and report the bias and the coverage.

    Args:
        times: Strictly increasing reading times (the same for every record).
        noise_variance: ``R > 0``.
        level: True ``mu``.
        reversion_time: True ``tau``.
        stationary_sd: True ``sigma``.
        repetitions: Number of records (at least two).
        seed: Seed; record ``r`` uses ``seed + r``.
        confidence: Confidence level of the intervals.

    Returns:
        The :class:`ReversionStudy` over the records whose fit was
        identified.

    Raises:
        ValueError: If an argument is invalid or no record was identified.

    Equation:
        [EQ-MEAS-FUS-104].

    References:
        [EQ-MEAS-FUS-104], [EQ-MEAS-FUS-102].

    """
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ValueError("repetitions must be an integer")
    if repetitions < 2:
        raise ValueError("repetitions must be at least two")
    hits = [0, 0, 0]
    err_mu: list[float] = []
    err_tau: list[float] = []
    err_sd: list[float] = []
    for rep in range(repetitions):
        y, _ = simulate_bias_readings(
            times, noise_variance, level, reversion_time, stationary_sd, seed + rep
        )
        fit = fit_bias_reversion(times, y, noise_variance, confidence=confidence)
        if not fit.identified:
            continue
        err_mu.append(fit.level - level)
        err_tau.append(math.log(fit.reversion_time / reversion_time))
        err_sd.append(math.log(fit.stationary_sd / stationary_sd))
        for k, (lo, hi), truth in (
            (0, fit.level_interval, level),
            (1, fit.reversion_time_interval, reversion_time),
            (2, fit.stationary_sd_interval, stationary_sd),
        ):
            hits[k] += lo <= truth <= hi
    n = len(err_mu)
    if n < 2:
        raise ValueError("fewer than two records were identified")
    mean_tau = math.fsum(err_tau) / n
    var_tau = math.fsum((v - mean_tau) ** 2 for v in err_tau) / (n - 1)
    return ReversionStudy(
        repetitions,
        n,
        math.fsum(err_mu) / n,
        mean_tau,
        math.fsum(err_sd) / n,
        math.sqrt(var_tau / n),
        hits[0] / n,
        hits[1] / n,
        hits[2] / n,
    )
