"""Sensitivity of a posterior quantile to a perturbation of the posterior.

For a scalar parameter with a baseline posterior ``pi`` represented by
weighted draws, the posterior perturbed along a direction ``u`` is
``pi_e proportional to pi (1 + e (u - E_pi u))`` to first order in ``e``, the
same family as in :mod:`probstat.measurement.posterior_sensitivity` (power
scaling of the prior with ``u = log p``, of the likelihood with
``u = log L``, an epsilon contamination with ``u = q / p``). The cumulative
distribution of the perturbed posterior at a fixed ``x`` has the derivative

``d F_e(x) / d e = Cov(1{theta <= x}, u)``,

and the ``p``-quantile ``q_e`` solves ``F_e(q_e) = p``; differentiating that
identity at ``e = 0`` gives, wherever the density ``f`` at ``q_p`` is positive,

``d q_p / d e = - Cov(1{theta <= q_p}, u) / f(q_p)``

[EQ-MEAS-FUS-150]. This relation is derived here. The posterior quantile of
the weighted draws is the smallest draw whose cumulative weight reaches ``p``
(the inverse of the weighted empirical distribution function).

The density ``f(q_p)`` is estimated with a Gaussian kernel and the bandwidth
``h = 0.9 min(s, IQR / 1.34) n_eff^(-1/5)``, where ``s`` and ``IQR`` are the
weighted standard deviation and interquartile range of the draws and
``n_eff = 1 / sum w^2``. This is Silverman's rule of thumb for a density
estimate; it is classical and was not read in this work. It is a rule for the
whole density, not tuned for one tail quantile, so a ``bandwidth`` argument
overrides it, and the kernel bias of ``f(q_p)`` is not part of the standard
error.

The standard error is a first-order delta-method approximation derived here
([EQ-MEAS-FUS-151]). It is the standard deviation of the linearized
estimator ``-C(q) / f(q)`` of independent weighted draws, where ``C`` is the
estimated covariance above, and it includes the variability of the covariance
at a fixed ``q``, of the kernel density at a fixed ``q``, and of the sample
quantile itself, which moves both ``C`` and ``f``. The conditional mean of
``u`` at ``q`` that the last term needs is a kernel regression with the same
bandwidth. The error is an approximation: the tests measure its coverage
against an exact derivative by simulation (see the test module for the
numbers) and do not assert more than that. The kernel bias is ignored.

What the tests check (``tests/test_measurement_quantile_sensitivity.py``): the
derivatives for a normal model under power scaling of the prior and of the
likelihood against central differences of the closed-form quantile within four
standard errors, a symmetric case with a zero median derivative, a gamma
posterior against central differences of exact gamma quantiles, an exponential
tilt ``u = theta`` whose derivative is the posterior variance for every ``p``,
reweighted finite perturbations against exact quantiles, the coverage of the
standard error, and the refusals.

Derived here: the implicit derivative and the influence function of the
estimator. Classical, not read: the Gaussian kernel density estimate, the
bandwidth rule and the Nadaraya-Watson regression. Read: nothing external.

Not provided: draws that are autocorrelated (the standard errors assume
independent draws, so thin the chain first), vector parameters, and a
standard error that includes the kernel bias. For quadrature nodes the
quantile is resolved only to the node spacing and the standard error is not
statistical.

References:
    [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151], [EQ-MEAS-FUS-080],
    [EQ-MEAS-FUS-019].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations import require_finite_real

__all__ = [
    "PowerScalingQuantileSensitivity",
    "QuantileSensitivity",
    "perturbed_quantile",
    "power_scaling_quantile_sensitivity",
    "quantile_bandwidth",
    "quantile_sensitivity",
    "weighted_quantile",
]

_MIN_POINTS = 20


@dataclass(frozen=True)
class QuantileSensitivity:
    """First-order sensitivity of one posterior quantile along a direction.

    Attributes:
        probability: The level ``p`` of the quantile.
        quantile: The weighted posterior quantile ``q_p``.
        density: Kernel estimate of the posterior density at ``q_p``.
        bandwidth: The kernel bandwidth used for ``density``.
        dcdf: ``d F_e(q_p) / d e = Cov(1{theta <= q_p}, u)``.
        dquantile: ``d q_p / d e = -dcdf / density``.
        dquantile_se: Delta-method standard error of ``dquantile`` for
            independent draws (an approximation that ignores the kernel
            bias).
        ess: Effective sample size ``1 / sum w^2`` of the weights.

    References:
        [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151].

    """

    probability: float
    quantile: float
    density: float
    bandwidth: float
    dcdf: float
    dquantile: float
    dquantile_se: float
    ess: float


@dataclass(frozen=True)
class PowerScalingQuantileSensitivity:
    """Sensitivity of a posterior quantile to power scaling.

    Attributes:
        prior: Sensitivity along ``u = log p`` (derivative in the power ``a``
            at ``a = 1``).
        likelihood: Sensitivity along ``u = log L`` (derivative in the power
            ``c`` at ``c = 1``).

    References:
        [EQ-MEAS-FUS-150].

    """

    prior: QuantileSensitivity
    likelihood: QuantileSensitivity


def _level(probability: float) -> float:
    """Return a validated probability level.

    Args:
        probability: The level ``p``.

    Returns:
        ``p`` as a float, strictly between 0 and 1.

    Raises:
        ValueError: If ``p`` is not finite or not in ``(0, 1)``.

    References:
        [EQ-MEAS-FUS-150]. No mathematical equation is evaluated.

    """
    p = require_finite_real(probability, name="probability")
    if not 0.0 < p < 1.0:
        raise ValueError("probability must be in (0, 1)")
    return p


def _draws(points: Sequence[float]) -> list[float]:
    """Return the scalar draws as floats.

    Args:
        points: Draws of a scalar parameter.

    Returns:
        The draws.

    Raises:
        ValueError: If fewer than 20 draws are given or a draw is not
            finite.

    References:
        [EQ-MEAS-FUS-150]. No mathematical equation is evaluated.

    """
    out = [require_finite_real(v, name="points") for v in points]
    if len(out) < _MIN_POINTS:
        raise ValueError(f"at least {_MIN_POINTS} points are required")
    return out


def _normalized(weights: Sequence[float] | None, count: int) -> list[float]:
    """Return weights summing to one.

    Args:
        weights: Non-negative weights, or ``None`` for equal weights.
        count: Number of draws.

    Returns:
        The normalized weights.

    Raises:
        ValueError: If the length is wrong, a weight is negative, NaN or
            infinite, or the total is not positive.

    References:
        [EQ-MEAS-FUS-150]. No mathematical equation is evaluated.

    """
    if weights is None:
        return [1.0 / count] * count
    raw = [require_finite_real(w, name="weights") for w in weights]
    if len(raw) != count:
        raise ValueError("one weight per point is required")
    if any(w < 0.0 for w in raw):
        raise ValueError("weights must be non-negative")
    total = math.fsum(raw)
    if not total > 0.0:
        raise ValueError("weights must have a positive sum")
    return [w / total for w in raw]


def _inverse_cdf(sorted_x: list[float], sorted_w: list[float], p: float) -> float:
    """Return the smallest draw whose cumulative weight reaches ``p``.

    Args:
        sorted_x: Draws in increasing order.
        sorted_w: Their normalized weights.
        p: The level in ``(0, 1)``.

    Returns:
        The weighted quantile.

    References:
        [EQ-MEAS-FUS-150]. The weighted empirical quantile is evaluated.

    """
    cum = 0.0
    for x, w in zip(sorted_x, sorted_w, strict=True):
        cum += w
        if cum >= p:
            return x
    return sorted_x[-1]


def _bandwidth(
    xs: list[float], w: list[float], sx: list[float], sw: list[float]
) -> float:
    """Return the Silverman rule-of-thumb bandwidth of weighted draws.

    Args:
        xs: The draws.
        w: Normalized weights.
        sx: The draws in increasing order.
        sw: The weights in the order of ``sx``.

    Returns:
        ``0.9 min(s, IQR / 1.34) n_eff^(-1/5)``.

    Raises:
        ValueError: If the draws have no spread.

    References:
        [EQ-MEAS-FUS-151]. The rule of thumb is classical and was not read.

    """
    mean = math.fsum(wi * x for wi, x in zip(w, xs, strict=True))
    sd = math.sqrt(math.fsum(wi * (x - mean) ** 2 for wi, x in zip(w, xs, strict=True)))
    iqr = _inverse_cdf(sx, sw, 0.75) - _inverse_cdf(sx, sw, 0.25)
    spread = min(sd, iqr / 1.34) if iqr > 0.0 else sd
    if not spread > 0.0:
        raise ValueError("the draws have no spread")
    ess = 1.0 / math.fsum(wi * wi for wi in w)
    return 0.9 * spread * math.pow(ess, -0.2)


def quantile_bandwidth(
    points: Sequence[float], weights: Sequence[float] | None = None
) -> float:
    """Return the default kernel bandwidth used for the quantile density.

    The rule is ``h = 0.9 min(s, IQR / 1.34) n_eff^(-1/5)`` with the weighted
    standard deviation ``s``, the weighted interquartile range and
    ``n_eff = 1 / sum w^2`` (Silverman's rule of thumb; classical, not read).

    Args:
        points: Draws of a scalar parameter, at least 20.
        weights: Non-negative weights or ``None`` for equal weights.

    Returns:
        The bandwidth.

    Raises:
        ValueError: If the draws or the weights are invalid or the draws
            have no spread.

    Equation:
        [EQ-MEAS-FUS-151].

    References:
        [EQ-MEAS-FUS-151].

    """
    xs = _draws(points)
    w = _normalized(weights, len(xs))
    order = sorted(range(len(xs)), key=xs.__getitem__)
    return _bandwidth(xs, w, [xs[i] for i in order], [w[i] for i in order])


def weighted_quantile(
    points: Sequence[float], probability: float, weights: Sequence[float] | None = None
) -> float:
    """Return the weighted quantile of draws.

    The quantile is the smallest draw whose cumulative normalized weight is at
    least ``p``.

    Args:
        points: Draws of a scalar parameter, at least 20.
        probability: The level ``p`` in ``(0, 1)``.
        weights: Non-negative weights or ``None`` for equal weights.

    Returns:
        The weighted quantile.

    Raises:
        ValueError: If ``p``, the draws or the weights are invalid.

    Equation:
        [EQ-MEAS-FUS-150].

    References:
        [EQ-MEAS-FUS-150].

    """
    p = _level(probability)
    xs = _draws(points)
    w = _normalized(weights, len(xs))
    order = sorted(range(len(xs)), key=xs.__getitem__)
    return _inverse_cdf([xs[i] for i in order], [w[i] for i in order], p)


def quantile_sensitivity(
    points: Sequence[float],
    direction: Sequence[float],
    probability: float,
    weights: Sequence[float] | None = None,
    *,
    bandwidth: float | None = None,
) -> QuantileSensitivity:
    """Return the derivative of a posterior quantile along a direction.

    With normalized weights ``w``, ``a_i = 1{x_i <= q}`` and
    ``ubar = sum w u``, the derivative of the distribution function is
    ``C = sum w a (u - ubar)`` and ``d q / d e = -C / f(q)`` for the kernel
    density ``f``. The delta-method influence of draw ``i`` on
    ``-C / f`` is ``w_i [ -((a_i - F)(u_i - ubar) - C) / f
    + C (K_i - f) / f^2 - D (a_i - F) / f ]`` with ``K_i`` the kernel at
    ``x_i - q``, ``F = sum w a`` and
    ``D = -C' / f + C f' / f^2``, where ``f'`` is the derivative of the
    kernel density and ``C' = f (m_u - ubar)`` with ``m_u`` the kernel
    regression of ``u`` on ``x`` at ``q``; the standard error is the root of
    the sum of the squared influences. It is an approximation for independent
    draws that ignores the kernel bias.

    Args:
        points: Draws or weighted draws of a scalar parameter, at least 20.
        direction: ``u`` at each draw (``log p``, ``log L`` or ``q / p``).
        probability: The level ``p`` in ``(0, 1)``.
        weights: Baseline weights or ``None`` for equal weights.
        bandwidth: Kernel bandwidth, or ``None`` for the rule of
            :func:`quantile_bandwidth`.

    Returns:
        The :class:`QuantileSensitivity`.

    Raises:
        ValueError: If an input is invalid, the bandwidth is not positive,
            or the density estimate at the quantile is not positive and finite.

    Equation:
        [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151].

    References:
        [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151]. Derived here.

    """
    p = _level(probability)
    xs = _draws(points)
    count = len(xs)
    w = _normalized(weights, count)
    u = [require_finite_real(v, name="direction") for v in direction]
    if len(u) != count:
        raise ValueError("direction needs one value per point")
    order = sorted(range(count), key=xs.__getitem__)
    sx = [xs[i] for i in order]
    sw = [w[i] for i in order]
    if bandwidth is None:
        h = _bandwidth(xs, w, sx, sw)
    else:
        h = require_finite_real(bandwidth, name="bandwidth")
        if not h > 0.0:
            raise ValueError("bandwidth must be positive")
    q = _inverse_cdf(sx, sw, p)
    ind = [1.0 if x <= q else 0.0 for x in xs]
    cdf = math.fsum(wi * a for wi, a in zip(w, ind, strict=True))
    ubar = math.fsum(wi * v for wi, v in zip(w, u, strict=True))
    dcdf = math.fsum(wi * a * (v - ubar) for wi, a, v in zip(w, ind, u, strict=True))
    norm = 1.0 / (h * math.sqrt(2.0 * math.pi))
    kern = [norm * math.exp(-0.5 * ((x - q) / h) ** 2) for x in xs]
    dens = math.fsum(wi * k for wi, k in zip(w, kern, strict=True))
    if not 0.0 < dens < math.inf:
        raise ValueError("the density estimate at the quantile is not usable")
    ddens = math.fsum(
        wi * k * (x - q) / (h * h) for wi, k, x in zip(w, kern, xs, strict=True)
    )
    cond_u = math.fsum(wi * k * v for wi, k, v in zip(w, kern, u, strict=True)) / dens
    dcdf_dq = dens * (cond_u - ubar)
    slope = -dcdf_dq / dens + dcdf * ddens / (dens * dens)
    dq = -dcdf / dens
    var = math.fsum(
        (
            wi
            * (
                -((a - cdf) * (v - ubar) - dcdf) / dens
                + dcdf * (k - dens) / (dens * dens)
                - slope * (a - cdf) / dens
            )
        )
        ** 2
        for wi, a, v, k in zip(w, ind, u, kern, strict=True)
    )
    ess = 1.0 / math.fsum(wi * wi for wi in w)
    return QuantileSensitivity(p, q, dens, h, dcdf, dq, math.sqrt(var), ess)


def power_scaling_quantile_sensitivity(
    points: Sequence[float],
    log_prior: Sequence[float],
    log_likelihood: Sequence[float],
    probability: float,
    weights: Sequence[float] | None = None,
    *,
    bandwidth: float | None = None,
) -> PowerScalingQuantileSensitivity:
    """Return the quantile sensitivity to power scaling of prior and likelihood.

    The posterior of ``p^a L^c`` has the derivative of its quantile with
    respect to ``a`` at ``a = 1`` along ``u = log p`` and with respect to
    ``c`` at ``c = 1`` along ``u = log L``; additive constants in the log
    densities do not matter.

    Args:
        points: Posterior draws or weighted draws of a scalar parameter.
        log_prior: ``log p`` at each draw (up to a constant).
        log_likelihood: ``log L`` at each draw (up to a constant).
        probability: The level ``p`` in ``(0, 1)``.
        weights: Baseline weights or ``None`` for equal weights.
        bandwidth: Kernel bandwidth or ``None`` for the default rule.

    Returns:
        The :class:`PowerScalingQuantileSensitivity`.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-150].

    References:
        [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-019].

    """
    return PowerScalingQuantileSensitivity(
        quantile_sensitivity(
            points, log_prior, probability, weights, bandwidth=bandwidth
        ),
        quantile_sensitivity(
            points, log_likelihood, probability, weights, bandwidth=bandwidth
        ),
    )


def perturbed_quantile(
    points: Sequence[float],
    factor: Sequence[float],
    probability: float,
    weights: Sequence[float] | None = None,
) -> float:
    """Return the quantile of the baseline posterior reweighted by a factor.

    The new weights are ``w_i factor_i`` normalized, the importance-sampling
    form of any finite change of the prior or the likelihood, as in
    :func:`probstat.measurement.posterior_sensitivity.perturbed_moments`.

    Args:
        points: Baseline posterior draws or weighted draws.
        factor: The density ratio ``perturbed / baseline`` at each draw
            (up to a constant), non-negative.
        probability: The level ``p`` in ``(0, 1)``.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The weighted quantile of the reweighted draws.

    Raises:
        ValueError: If an input is invalid or a factor is negative.

    Equation:
        [EQ-MEAS-FUS-150].

    References:
        [EQ-MEAS-FUS-150].

    """
    xs = _draws(points)
    w = _normalized(weights, len(xs))
    f = [require_finite_real(v, name="factor") for v in factor]
    if len(f) != len(xs):
        raise ValueError("factor needs one value per point")
    if any(v < 0.0 for v in f):
        raise ValueError("factor must be non-negative")
    return weighted_quantile(
        xs, probability, [a * b for a, b in zip(w, f, strict=True)]
    )
