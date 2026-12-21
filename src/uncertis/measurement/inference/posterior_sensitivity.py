"""Local sensitivity of a posterior to the prior and the likelihood.

The posterior ``pi(theta) = p(theta) L(theta) / Z`` of a vector parameter is
perturbed along a direction ``u(theta)``: the perturbed density is
``pi_e(theta) proportional to pi(theta) (1 + e (u(theta) - E_pi u))`` to first
order in ``e``, so for functions ``f`` and ``g`` of the parameter

``d E[f] / d e = Cov(f, u)``,
``d Cov(f, g) / d e = E[(f - E f)(g - E g)(u - E u)]``

[EQ-MEAS-FUS-080]. The directions are the usual ones:

- power scaling of the prior, ``p^a``: ``u = log p`` at ``a = 1``;
- power scaling of the likelihood, ``L^c``: ``u = log L`` at ``c = 1``;
- epsilon contamination of the prior, ``(1 - e) p + e q``: ``u = q / p``;
- epsilon contamination of the likelihood, ``(1 - e) L + e L_q``:
  ``u = L_q / L``.

Everything is computed from points with weights, which are either draws of the
posterior (equal weights), weighted draws (self-normalized importance weights)
or quadrature nodes with the weights ``w_i proportional to pi(theta_i) h_i``
(:func:`product_grid` gives trapezoid nodes for a box). The first-order
Monte Carlo standard error of every derivative is the influence-function
variance of the self-normalized estimator, which for the covariance includes
the terms from the estimated mean and the estimated mean of ``u``
[EQ-MEAS-FUS-080]. A finite perturbation is evaluated by reweighting,
``w_i (1 + e (r_i - 1))`` for a contamination and ``w_i p_i^(a-1) L_i^(c-1)``
for powers, and gives the moments of the perturbed posterior and the
effective sample size of the reweighting [EQ-MEAS-FUS-081].

In one dimension the derivatives of the mean and of the standard deviation are
those of :func:`uncertis.measurement.inference.sbc_vector.power_scaling_importance`
for the same draws, and the closed forms of
:func:`uncertis.measurement.inference.sbc_vector.power_scaled_normal_posterior`
for a normal model.

Derived here; no source is cited for the identities.

Not provided: posterior predictive quantities not expressed as a function of
the points, perturbations at ``e`` other than the exact reweighting, and draws
that are autocorrelated (the standard errors assume independent draws, so thin
the chain first). The sensitivity of quantiles is in
:mod:`uncertis.measurement.inference.posterior_quantile_sensitivity`.

References:
    [EQ-MEAS-FUS-080], [EQ-MEAS-FUS-081], [EQ-MEAS-FUS-019].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "PosteriorMoments",
    "PosteriorSensitivity",
    "PowerScalingSensitivity",
    "contaminated_moments",
    "contamination_sensitivity",
    "perturbation_sensitivity",
    "perturbed_moments",
    "power_scaled_moments",
    "power_scaling_sensitivity",
    "product_grid",
    "weighted_moments",
]


@dataclass(frozen=True)
class PosteriorMoments:
    """Mean and covariance of a weighted sample.

    Attributes:
        mean: Weighted mean vector.
        covariance: Weighted covariance matrix (weights as probabilities).
        ess: Effective sample size ``1 / sum w^2`` of the normalized weights.
        mean_mcse: First-order standard error of each mean component,
            ``sqrt(sum w^2 (f - mean)^2)``.

    References:
        [EQ-MEAS-FUS-081].

    """

    mean: Vector
    covariance: Matrix
    ess: float
    mean_mcse: Vector


@dataclass(frozen=True)
class PosteriorSensitivity:
    """First-order sensitivity of the posterior moments along one direction.

    Attributes:
        mean: Posterior mean at the baseline.
        covariance: Posterior covariance at the baseline.
        dmean: ``d mean / d e`` (a vector).
        dcovariance: ``d covariance / d e`` (a symmetric matrix).
        dmean_mcse: First-order standard error of ``dmean``.
        dcovariance_mcse: First-order standard error of ``dcovariance``.
        direction_mean: ``E u`` under the baseline.
        ess: Effective sample size of the weights.

    References:
        [EQ-MEAS-FUS-080].

    """

    mean: Vector
    covariance: Matrix
    dmean: Vector
    dcovariance: Matrix
    dmean_mcse: Vector
    dcovariance_mcse: Matrix
    direction_mean: float
    ess: float

    @_equation("EQ-MEAS-FUS-080")
    def dsd(self) -> Vector:
        """Return the derivative of each marginal standard deviation.

        Returns:
            ``d cov_ii / (2 sd_i)`` for each component ``i``.

        References:
            [EQ-MEAS-FUS-080].

        """
        return tuple(
            self.dcovariance[i][i] / (2.0 * math.sqrt(self.covariance[i][i]))
            for i in range(len(self.mean))
        )

    @_equation("EQ-MEAS-FUS-080")
    def standardized_dmean(self) -> Vector:
        """Return the mean derivative in units of the posterior sd.

        Returns:
            ``dmean_i / sd_i``: the shift of the posterior mean, in posterior
            standard deviations, per unit of the perturbation parameter.

        References:
            [EQ-MEAS-FUS-080].

        """
        return tuple(
            self.dmean[i] / math.sqrt(self.covariance[i][i])
            for i in range(len(self.mean))
        )


@dataclass(frozen=True)
class PowerScalingSensitivity:
    """Sensitivity to power scaling of the prior and of the likelihood.

    Attributes:
        prior: Sensitivity along ``u = log p`` (derivative in the power ``a``
            at ``a = 1``).
        likelihood: Sensitivity along ``u = log L`` (derivative in the power
            ``c`` at ``c = 1``).

    References:
        [EQ-MEAS-FUS-080].

    """

    prior: PosteriorSensitivity
    likelihood: PosteriorSensitivity


@_equation("EQ-MEAS-FUS-080")
def _points(points: Sequence[Sequence[float]] | Sequence[float]) -> list[Vector]:
    """Return the points as vectors of one common dimension.

    Args:
        points: Vectors, or plain numbers for a scalar parameter.

    Returns:
        The points as tuples.

    Raises:
        ValueError: If fewer than two points are given, the dimensions
            differ or a value is not finite.

    References:
        [EQ-MEAS-FUS-080]. No mathematical equation is evaluated.

    """
    out: list[Vector] = []
    for p in points:
        row = (float(p),) if isinstance(p, (int, float)) else tuple(float(v) for v in p)
        if not row or any(not math.isfinite(v) for v in row):
            raise ValueError("points must be finite and non-empty")
        out.append(row)
    if len(out) < 2:
        raise ValueError("at least two points are required")
    if any(len(r) != len(out[0]) for r in out):
        raise ValueError("all points must have the same dimension")
    return out


@_equation("EQ-MEAS-FUS-081")
def _weights(weights: Sequence[float] | None, count: int) -> list[float]:
    """Return normalized weights.

    Args:
        weights: Non-negative weights, or ``None`` for equal weights.
        count: Number of points.

    Returns:
        Weights summing to one.

    Raises:
        ValueError: If the length is wrong, a weight is negative or not
            finite, or the total is not positive.

    References:
        [EQ-MEAS-FUS-081]. No mathematical equation is evaluated.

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


@_equation("EQ-MEAS-FUS-080")
def _column(values: Sequence[float], count: int, name: str) -> list[float]:
    """Return one finite value per point.

    Args:
        values: The values.
        count: Number of points.
        name: Name used in the message.

    Returns:
        The values as floats.

    Raises:
        ValueError: If the length is wrong or a value is not finite.

    References:
        [EQ-MEAS-FUS-080]. No mathematical equation is evaluated.

    """
    out = [require_finite_real(v, name=name) for v in values]
    if len(out) != count:
        raise ValueError(f"{name} needs one value per point")
    return out


@_equation("EQ-MEAS-FUS-081")
def _moments(pts: list[Vector], w: list[float]) -> PosteriorMoments:
    """Return the weighted moments of normalized weights.

    Args:
        pts: The points.
        w: Weights summing to one.

    Returns:
        The moments, with the effective sample size and the mean errors.

    References:
        [EQ-MEAS-FUS-081]. The weighted mean and covariance are evaluated.

    """
    dim = len(pts[0])
    mean = tuple(
        math.fsum(wi * p[i] for wi, p in zip(w, pts, strict=True)) for i in range(dim)
    )
    cov = tuple(
        tuple(
            math.fsum(
                wi * (p[i] - mean[i]) * (p[j] - mean[j])
                for wi, p in zip(w, pts, strict=True)
            )
            for j in range(dim)
        )
        for i in range(dim)
    )
    mcse = tuple(
        math.sqrt(
            math.fsum(
                wi * wi * (p[i] - mean[i]) ** 2 for wi, p in zip(w, pts, strict=True)
            )
        )
        for i in range(dim)
    )
    ess = 1.0 / math.fsum(wi * wi for wi in w)
    return PosteriorMoments(mean, cov, ess, mcse)


@_equation("EQ-MEAS-FUS-081")
@_scientific_method(
    "uncertis.weighted_moments", operation="measurement.inference.posterior_moments"
)
def weighted_moments(
    points: Sequence[Sequence[float]] | Sequence[float],
    weights: Sequence[float] | None = None,
) -> PosteriorMoments:
    """Return the mean and covariance of weighted points.

    Args:
        points: Vectors (or numbers for a scalar parameter), at least two.
        weights: Non-negative weights (normalized here) or ``None``.

    Returns:
        The :class:`PosteriorMoments`.

    Raises:
        ValueError: If the points or the weights are invalid.

    References:
        [EQ-MEAS-FUS-081].

    """
    pts = _points(points)
    return _moments(pts, _weights(weights, len(pts)))


@_equation("EQ-MEAS-FUS-080")
@_scientific_method(
    "uncertis.perturbation_sensitivity",
    operation="measurement.inference.posterior_moment_sensitivity",
)
def perturbation_sensitivity(
    points: Sequence[Sequence[float]] | Sequence[float],
    direction: Sequence[float],
    weights: Sequence[float] | None = None,
) -> PosteriorSensitivity:
    """Return the derivative of the posterior moments along a direction.

    With weights ``w_i`` (normalized, representing the baseline posterior),
    ``u_i`` the direction and ``ubar = sum w u``, the derivative of the mean
    is ``D_k = sum w (f_k - m_k)(u - ubar)`` and that of the covariance is
    ``D_kl = sum w (f_k - m_k)(f_l - m_l)(u - ubar)``. The first-order
    variance of an estimate from independent weighted draws is
    ``sum w^2 psi^2`` with the influence ``psi_i = h_i - D`` for the mean
    (``h = (f_k - m_k)(u - ubar)``) and
    ``psi_i = h_i - D_kl - D_l (f_k - m_k) - D_k (f_l - m_l)
    - C_kl (u - ubar)`` for the covariance, the last three terms accounting
    for the estimated means ``m`` and ``ubar``. For quadrature weights the
    errors are not statistical and the standard errors are to be ignored.

    Args:
        points: Vectors (or numbers), at least two.
        direction: ``u`` at each point.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The :class:`PosteriorSensitivity`.

    Raises:
        ValueError: If the points, the direction or the weights are invalid.

    Equation:
        [EQ-MEAS-FUS-080].

    References:
        [EQ-MEAS-FUS-080]. Derived here.

    """
    pts = _points(points)
    count = len(pts)
    dim = len(pts[0])
    w = _weights(weights, count)
    u = _column(direction, count, "direction")
    base = _moments(pts, w)
    ubar = math.fsum(wi * ui for wi, ui in zip(w, u, strict=True))
    du = [ui - ubar for ui in u]
    dev = [tuple(p[i] - base.mean[i] for i in range(dim)) for p in pts]
    dmean = tuple(
        math.fsum(wi * d[k] * v for wi, d, v in zip(w, dev, du, strict=True))
        for k in range(dim)
    )
    dcov = tuple(
        tuple(
            math.fsum(
                wi * d[k] * d[ell] * v for wi, d, v in zip(w, dev, du, strict=True)
            )
            for ell in range(dim)
        )
        for k in range(dim)
    )
    dmean_se = tuple(
        math.sqrt(
            math.fsum(
                (wi * (d[k] * v - dmean[k])) ** 2
                for wi, d, v in zip(w, dev, du, strict=True)
            )
        )
        for k in range(dim)
    )
    dcov_se = tuple(
        tuple(
            math.sqrt(
                math.fsum(
                    (
                        wi
                        * (
                            d[k] * d[ell] * v
                            - dcov[k][ell]
                            - dmean[ell] * d[k]
                            - dmean[k] * d[ell]
                            - base.covariance[k][ell] * v
                        )
                    )
                    ** 2
                    for wi, d, v in zip(w, dev, du, strict=True)
                )
            )
            for ell in range(dim)
        )
        for k in range(dim)
    )
    return PosteriorSensitivity(
        base.mean,
        base.covariance,
        dmean,
        dcov,
        dmean_se,
        dcov_se,
        ubar,
        base.ess,
    )


@_equation("EQ-MEAS-FUS-019")
@_equation("EQ-MEAS-FUS-080")
@_scientific_method(
    "uncertis.power_scaling_sensitivity", operation="uq.sensitivity.posterior_moments"
)
def power_scaling_sensitivity(
    points: Sequence[Sequence[float]] | Sequence[float],
    log_prior: Sequence[float],
    log_likelihood: Sequence[float],
    weights: Sequence[float] | None = None,
) -> PowerScalingSensitivity:
    """Return the sensitivity to power scaling of the prior and likelihood.

    The posterior of ``p^a L^c`` has the derivative with respect to ``a`` at
    ``a = 1`` along ``u = log p`` and with respect to ``c`` at ``c = 1`` along
    ``u = log L``; additive constants in the log densities do not matter.

    Args:
        points: Posterior draws, weighted draws or quadrature nodes.
        log_prior: ``log p`` at each point (up to a constant).
        log_likelihood: ``log L`` at each point (up to a constant).
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The :class:`PowerScalingSensitivity`.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-080].

    References:
        [EQ-MEAS-FUS-080], [EQ-MEAS-FUS-019].

    """
    return PowerScalingSensitivity(
        perturbation_sensitivity(points, log_prior, weights),
        perturbation_sensitivity(points, log_likelihood, weights),
    )


@_equation("EQ-MEAS-FUS-080")
@_equation("EQ-MEAS-FUS-081")
@_scientific_method(
    "uncertis.contamination_sensitivity", operation="uq.sensitivity.posterior_moments"
)
def contamination_sensitivity(
    points: Sequence[Sequence[float]] | Sequence[float],
    ratio: Sequence[float],
    weights: Sequence[float] | None = None,
) -> PosteriorSensitivity:
    """Return the derivative at ``e = 0`` of an epsilon contamination.

    Contaminating the prior ``p`` by a density ``q`` (``(1 - e) p + e q``)
    perturbs the posterior along ``u = q / p``; contaminating the likelihood
    by ``L_q`` along ``u = L_q / L``.

    Args:
        points: Posterior draws, weighted draws or quadrature nodes.
        ratio: The ratio ``q / p`` (or ``L_q / L``) at each point.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The :class:`PosteriorSensitivity` per unit of ``e``.

    Raises:
        ValueError: If an input is invalid or a ratio is negative.

    Equation:
        [EQ-MEAS-FUS-081].

    References:
        [EQ-MEAS-FUS-081], [EQ-MEAS-FUS-080].

    """
    if any(require_finite_real(r, name="ratio") < 0.0 for r in ratio):
        raise ValueError("ratio must be non-negative")
    return perturbation_sensitivity(points, ratio, weights)


@_equation("EQ-MEAS-FUS-081")
@_scientific_method(
    "uncertis.perturbed_moments",
    operation="stats.inference.reweighted_posterior_moments",
)
def perturbed_moments(
    points: Sequence[Sequence[float]] | Sequence[float],
    factor: Sequence[float],
    weights: Sequence[float] | None = None,
) -> PosteriorMoments:
    """Return the moments of the baseline posterior reweighted by a factor.

    The new weights are ``w_i factor_i`` normalized, the importance-sampling
    form of any finite change of the prior or the likelihood.

    Args:
        points: Posterior draws, weighted draws or quadrature nodes.
        factor: The density ratio ``perturbed / baseline`` at each point
            (up to a constant), non-negative.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The moments of the reweighted points.

    Raises:
        ValueError: If an input is invalid or a factor is negative.

    Equation:
        [EQ-MEAS-FUS-081].

    References:
        [EQ-MEAS-FUS-081].

    """
    pts = _points(points)
    w = _weights(weights, len(pts))
    f = _column(factor, len(pts), "factor")
    if any(v < 0.0 for v in f):
        raise ValueError("factor must be non-negative")
    return _moments(pts, _weights([a * b for a, b in zip(w, f, strict=True)], len(pts)))


@_equation("EQ-MEAS-FUS-019")
@_equation("EQ-MEAS-FUS-081")
@_scientific_method(
    "uncertis.power_scaled_moments", operation="uq.sensitivity.posterior_moments"
)
def power_scaled_moments(
    points: Sequence[Sequence[float]] | Sequence[float],
    log_prior: Sequence[float],
    log_likelihood: Sequence[float],
    *,
    prior_power: float = 1.0,
    likelihood_power: float = 1.0,
    weights: Sequence[float] | None = None,
) -> PosteriorMoments:
    """Return the moments of the posterior of ``p^a L^c`` by reweighting.

    The factor is ``exp((a - 1) log p + (c - 1) log L)``, computed with the
    largest exponent removed.

    Args:
        points: Baseline (``a = c = 1``) posterior draws or nodes.
        log_prior: ``log p`` at each point.
        log_likelihood: ``log L`` at each point.
        prior_power: ``a``, non-negative.
        likelihood_power: ``c``, non-negative.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The moments of the power-scaled posterior.

    Raises:
        ValueError: If an input is invalid or a power is negative.

    Equation:
        [EQ-MEAS-FUS-081].

    References:
        [EQ-MEAS-FUS-081], [EQ-MEAS-FUS-019].

    """
    a = require_finite_real(prior_power, name="prior_power")
    c = require_finite_real(likelihood_power, name="likelihood_power")
    if a < 0.0 or c < 0.0:
        raise ValueError("powers must be non-negative")
    count = len(_points(points))
    lp = _column(log_prior, count, "log_prior")
    ll = _column(log_likelihood, count, "log_likelihood")
    expo = [(a - 1.0) * p + (c - 1.0) * v for p, v in zip(lp, ll, strict=True)]
    top = max(expo)
    return perturbed_moments(points, [math.exp(e - top) for e in expo], weights)


@_equation("EQ-MEAS-FUS-081")
@_scientific_method(
    "uncertis.contaminated_moments", operation="uq.sensitivity.posterior_moments"
)
def contaminated_moments(
    points: Sequence[Sequence[float]] | Sequence[float],
    ratio: Sequence[float],
    epsilon: float,
    weights: Sequence[float] | None = None,
) -> PosteriorMoments:
    """Return the moments of the posterior under an epsilon contamination.

    Contaminating the prior by ``q`` gives the posterior weights
    ``w_i (1 - e + e r_i)`` with ``r = q / p``; the same holds for a
    likelihood with ``r = L_q / L``.

    Args:
        points: Baseline posterior draws or nodes.
        ratio: ``r`` at each point, non-negative.
        epsilon: Contamination ``e`` in ``[0, 1]``.
        weights: Baseline weights or ``None`` for equal weights.

    Returns:
        The moments of the contaminated posterior.

    Raises:
        ValueError: If an input is invalid or ``epsilon`` is outside
            ``[0, 1]``.

    Equation:
        [EQ-MEAS-FUS-081].

    References:
        [EQ-MEAS-FUS-081].

    """
    e = require_finite_real(epsilon, name="epsilon")
    if not 0.0 <= e <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    r = [require_finite_real(v, name="ratio") for v in ratio]
    if any(v < 0.0 for v in r):
        raise ValueError("ratio must be non-negative")
    return perturbed_moments(points, [1.0 - e + e * v for v in r], weights)


@_equation("EQ-MEAS-FUS-080")
@_scientific_method(
    "uncertis.product_grid", operation="numerics.quadrature.tensor_trapezoid_grid"
)
def product_grid(
    lower: Sequence[float], upper: Sequence[float], counts: Sequence[int]
) -> tuple[list[Vector], list[float]]:
    """Return the nodes and trapezoid weights of a tensor grid on a box.

    The trapezoid rule converges geometrically for a smooth integrand that is
    negligible at the boundary, which is the use here: multiply the returned
    weights by the unnormalized posterior density at the nodes and pass the
    products as the ``weights`` of the other functions.

    Args:
        lower: Lower corner.
        upper: Upper corner.
        counts: Number of nodes along each axis, at least two.

    Returns:
        The nodes (axis 0 varying slowest) and the quadrature weights (the
        trapezoid weights of the box, summing to its volume).

    Raises:
        ValueError: If the box or the counts are invalid.

    Equation:
        [EQ-MEAS-FUS-080].

    References:
        [EQ-MEAS-FUS-080]. The composite trapezoid rule is evaluated.

    """
    if not len(lower) == len(upper) == len(counts) or not lower:
        raise ValueError("lower, upper and counts must have the same length")
    axes: list[list[float]] = []
    wts: list[list[float]] = []
    for lo, hi, n in zip(lower, upper, counts, strict=True):
        a = require_finite_real(lo, name="lower")
        b = require_finite_real(hi, name="upper")
        if not a < b:
            raise ValueError("lower must be below upper")
        if isinstance(n, bool) or not isinstance(n, int) or n < 2:
            raise ValueError("each count must be an integer of at least two")
        h = (b - a) / (n - 1)
        axes.append([a + i * h for i in range(n)])
        wts.append([h * (0.5 if i in (0, n - 1) else 1.0) for i in range(n)])
    nodes: list[Vector] = [()]
    weights: list[float] = [1.0]
    for ax, wx in zip(axes, wts, strict=True):
        nodes = [(*p, v) for p in nodes for v in ax]
        weights = [q * s for q in weights for s in wx]
    return nodes, weights
