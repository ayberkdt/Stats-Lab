"""Non-stationary correlation builders: input-dependent length and warped input.

:mod:`uncertis.measurement.inference.correlation_builders` returns the covariance of
readings whose correlation depends on the distance only. When the correlation
length changes with the position (a field that is smooth in one region and
rough in another) two builders are provided here, both returning the joint
covariance ``Sigma = D C D + diag(v)`` of ``N`` readings in the form of the
stationary builders, with positive definiteness checked by a Cholesky
factorization:

* a squared-exponential correlation with an input-dependent length scale
  (the Gibbs construction), ``C_ik = prod_d sqrt(2 l_d(x_i) l_d(x_k) /
  (l_d(x_i)^2 + l_d(x_k)^2)) exp(-sum_d (x_id - x_kd)^2 / (l_d(x_i)^2 +
  l_d(x_k)^2))`` [EQ-MEAS-FUS-092];
* a stationary kernel on warped inputs, ``C_ik = rho(||w(x_i) - w(x_k)||)``
  with ``rho`` the squared-exponential or the exponential correlation and
  ``w`` any map [EQ-MEAS-FUS-093].

The posterior of the field at all points given noisy readings at some of them
under a joint prior covariance is added as
:func:`gaussian_field_posterior` [EQ-MEAS-FUS-094], so that the posterior
under either builder can be compared with a dense Gaussian conditioning.

The Gibbs form is the classical construction and was not read for this
module. What is derived here is the identity that makes it positive
semidefinite: with ``h_x(u) = (2 pi)^(1/4) sqrt(l(x)) N(u; x, l(x)^2 / 2)``
the product of two normal densities integrates to a normal density,
``int h_x h_y du = sqrt(2 l(x) l(y) / (l(x)^2 + l(y)^2)) exp(-(x - y)^2 /
(l(x)^2 + l(y)^2))``, so ``C`` is a Gram matrix of functions (the product over
dimensions likewise). The code relies on the Cholesky check only, and the
tests verify the closed form against a numerical integral of the product.
The warped form is positive semidefinite because a stationary correlation of
the warped points is a correlation of points; this is likewise checked rather
than relied on.

Not provided: a length scale that is itself random and a warp with estimated
parameters. A Gibbs kernel for the Matern family is in
:mod:`uncertis.measurement.inference.gibbs_matern`.

References:
    [EQ-MEAS-FUS-092], [EQ-MEAS-FUS-093], [EQ-MEAS-FUS-094],
    [EQ-MEAS-FUS-062], [EQ-PROC-KER-001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.inference.correlation_builders import (
    _point,
    _scale,
    exponential_correlation,
)
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "FieldPosterior",
    "gaussian_field_posterior",
    "gibbs_correlation",
    "gibbs_covariance",
    "squared_exponential_correlation",
    "warped_correlation",
    "warped_covariance",
]

_WARP_KERNELS = ("squared_exponential", "exponential")


@dataclass(frozen=True)
class FieldPosterior:
    """Posterior mean and covariance of a Gaussian field at all its points.

    Attributes:
        mean: Posterior mean at each of the ``N`` points.
        covariance: Posterior covariance, ``N x N``.

    References:
        [EQ-MEAS-FUS-094].

    """

    mean: Vector
    covariance: Matrix


@_equation("EQ-MEAS-FUS-092")
def _positions(
    positions: Sequence[float | Sequence[float]],
) -> list[tuple[float, ...]]:
    """Return validated positions of one dimension.

    Args:
        positions: One position per reading.

    Returns:
        The positions as tuples.

    Raises:
        ValueError: If there are none, they differ in length or are not
            finite.

    References:
        [EQ-MEAS-FUS-092]. No mathematical equation is evaluated.

    """
    pts = [_point(p) for p in positions]
    if not pts:
        raise ValueError("at least one position is required")
    if any(len(p) != len(pts[0]) for p in pts):
        raise ValueError("positions must share one dimension")
    return pts


@_equation("EQ-PROC-KER-001")
@_scientific_method(
    "uncertis.squared_exponential_correlation",
    operation="uq.covariance.stationary_correlation",
)
def squared_exponential_correlation(
    positions: Sequence[float | Sequence[float]], length_scale: float
) -> Matrix:
    """Return the stationary squared-exponential correlation matrix.

    ``C_ik = exp(-||x_i - x_k||^2 / (2 ell^2))``, with ones on the diagonal.

    Args:
        positions: One position per reading, a number or a coordinate
            sequence; all of one length.
        length_scale: Length ``ell > 0`` in the units of the positions.

    Returns:
        The ``N x N`` symmetric matrix.

    Raises:
        ValueError: If the positions are empty, differ in length or are not
            finite, or ``length_scale`` is not positive and finite.

    Equation:
        [EQ-PROC-KER-001].

    References:
        [EQ-PROC-KER-001], the stationary kernel of the repository.

    """
    pts = _positions(positions)
    if not (math.isfinite(length_scale) and length_scale > 0.0):
        raise ValueError("length_scale must be positive and finite")
    size = len(pts)
    rows = [[1.0] * size for _ in range(size)]
    for i in range(size):
        for k in range(i + 1, size):
            sq = math.fsum((a - b) ** 2 for a, b in zip(pts[i], pts[k], strict=True))
            rows[i][k] = rows[k][i] = math.exp(-sq / (2.0 * length_scale**2))
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-FUS-092")
def _scales(
    pts: list[tuple[float, ...]],
    length_scale: Callable[[tuple[float, ...]], float | Sequence[float]],
) -> list[tuple[float, ...]]:
    """Evaluate the length scale at every position, one value per dimension.

    Args:
        pts: Validated positions.
        length_scale: Map from a position to a positive length (used in every
            dimension) or to one positive length per dimension.

    Returns:
        The lengths ``l_d(x_i)`` of each position.

    Raises:
        ValueError: If a length is not positive and finite or the number of
            lengths differs from the dimension.

    References:
        [EQ-MEAS-FUS-092]. No mathematical equation is evaluated.

    """
    dim = len(pts[0])
    out: list[tuple[float, ...]] = []
    for p in pts:
        raw = length_scale(p)
        vals = (
            (float(raw),) * dim
            if isinstance(raw, (int, float))
            else tuple(float(v) for v in raw)
        )
        if len(vals) != dim:
            raise ValueError("one length per dimension is required")
        if any(not (math.isfinite(v) and v > 0.0) for v in vals):
            raise ValueError("length scales must be positive and finite")
        out.append(vals)
    return out


@_equation("EQ-MEAS-FUS-092")
@_scientific_method(
    "uncertis.gibbs_correlation", operation="stats.field.gibbs_correlation_matrix"
)
def gibbs_correlation(
    positions: Sequence[float | Sequence[float]],
    length_scale: Callable[[tuple[float, ...]], float | Sequence[float]],
) -> Matrix:
    """Return the squared-exponential correlation with a varying length scale.

    ``C_ik = prod_d sqrt(2 l_d(x_i) l_d(x_k) / (l_d(x_i)^2 + l_d(x_k)^2))
    exp(-sum_d (x_id - x_kd)^2 / (l_d(x_i)^2 + l_d(x_k)^2))``. With a
    constant length ``ell`` every factor of the square root is one and the
    exponent is ``-||x_i - x_k||^2 / (2 ell^2)``, the stationary
    :func:`squared_exponential_correlation`.

    Args:
        positions: One position per reading, a number or a coordinate
            sequence; all of one length.
        length_scale: Map from a position (a tuple) to a positive length, or
            to one positive length per coordinate.

    Returns:
        The ``N x N`` symmetric matrix with a unit diagonal.

    Raises:
        ValueError: If the positions are empty, differ in length or are not
            finite, or a length is not positive and finite.

    Equation:
        [EQ-MEAS-FUS-092].

    References:
        [EQ-MEAS-FUS-092]; classical Gibbs construction, not read; the
        Gram-matrix identity is derived here (module docstring).

    """
    pts = _positions(positions)
    lengths = _scales(pts, length_scale)
    size = len(pts)
    rows = [[1.0] * size for _ in range(size)]
    for i in range(size):
        for k in range(i + 1, size):
            log_prefactor = 0.0
            exponent = 0.0
            for d, (xi, xk) in enumerate(zip(pts[i], pts[k], strict=True)):
                li, lk = lengths[i][d], lengths[k][d]
                total = li * li + lk * lk
                log_prefactor += 0.5 * math.log(2.0 * li * lk / total)
                exponent += (xi - xk) ** 2 / total
            rows[i][k] = rows[k][i] = math.exp(log_prefactor - exponent)
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-FUS-062")
@_equation("EQ-MEAS-FUS-092")
@_scientific_method(
    "uncertis.gibbs_covariance", operation="uq.covariance.nonstationary_covariance"
)
def gibbs_covariance(
    standard_deviations: Sequence[float],
    positions: Sequence[float | Sequence[float]],
    length_scale: Callable[[tuple[float, ...]], float | Sequence[float]],
    *,
    independent_variances: Sequence[float] | None = None,
) -> Matrix:
    """Return the covariance of readings with the Gibbs correlation.

    ``Sigma_ik = sigma_i sigma_k C_ik + delta_ik v_i`` with ``C`` from
    :func:`gibbs_correlation`.

    Args:
        standard_deviations: ``sigma_i >= 0`` of the correlated part.
        positions: One position per reading.
        length_scale: Map from a position to a positive length or to one
            length per coordinate.
        independent_variances: ``v_i >= 0`` added on the diagonal.

    Returns:
        The ``N x N`` joint covariance in reading order.

    Raises:
        ValueError: If shapes disagree, a value is out of range or the matrix
            is not positive definite.

    Equation:
        [EQ-MEAS-FUS-092].

    References:
        [EQ-MEAS-FUS-092]; [EQ-MEAS-FUS-062] for the scaling and the check.

    """
    corr = gibbs_correlation(positions, length_scale)
    return _scale(corr, standard_deviations, independent_variances)


@_equation("EQ-MEAS-FUS-062")
@_equation("EQ-MEAS-FUS-093")
@_equation("EQ-PROC-KER-001")
@_scientific_method(
    "uncertis.warped_correlation", operation="uq.covariance.nonstationary_correlation"
)
def warped_correlation(
    positions: Sequence[float | Sequence[float]],
    warp: Callable[[tuple[float, ...]], float | Sequence[float]],
    length_scale: float,
    *,
    kernel: str = "squared_exponential",
) -> Matrix:
    """Return a stationary correlation of warped inputs.

    ``C_ik = rho(||w(x_i) - w(x_k)||)`` with ``rho(r) = exp(-r^2 / (2 ell^2))``
    for ``kernel="squared_exponential"`` or ``exp(-r / ell)`` for
    ``kernel="exponential"``. With the identity warp this is the stationary
    builder of the same kernel.

    Args:
        positions: One position per reading.
        warp: Map from a position (a tuple) to a number or a coordinate
            sequence; the images must share one length.
        length_scale: Length ``ell > 0`` in the units of the warped inputs.
        kernel: ``"squared_exponential"`` or ``"exponential"``.

    Returns:
        The ``N x N`` symmetric matrix with a unit diagonal.

    Raises:
        ValueError: If the kernel is unknown, the positions or their images
            are not finite or differ in length, or ``length_scale`` is not
            positive and finite.

    Equation:
        [EQ-MEAS-FUS-093].

    References:
        [EQ-MEAS-FUS-093]; [EQ-PROC-KER-001] and [EQ-MEAS-FUS-062] for the two
        stationary kernels; derived here.

    """
    if kernel not in _WARP_KERNELS:
        raise ValueError(f"kernel must be one of {_WARP_KERNELS}")
    images = [_point(warp(p)) for p in _positions(positions)]
    if kernel == "exponential":
        return exponential_correlation(images, length_scale)
    return squared_exponential_correlation(images, length_scale)


@_equation("EQ-MEAS-FUS-062")
@_equation("EQ-MEAS-FUS-093")
@_scientific_method(
    "uncertis.warped_covariance", operation="uq.covariance.nonstationary_covariance"
)
def warped_covariance(
    standard_deviations: Sequence[float],
    positions: Sequence[float | Sequence[float]],
    warp: Callable[[tuple[float, ...]], float | Sequence[float]],
    length_scale: float,
    *,
    kernel: str = "squared_exponential",
    independent_variances: Sequence[float] | None = None,
) -> Matrix:
    """Return the covariance of readings with a warped-input correlation.

    ``Sigma_ik = sigma_i sigma_k C_ik + delta_ik v_i`` with ``C`` from
    :func:`warped_correlation`.

    Args:
        standard_deviations: ``sigma_i >= 0`` of the correlated part.
        positions: One position per reading.
        warp: Map from a position to a number or a coordinate sequence.
        length_scale: Length ``ell > 0`` in warped units.
        kernel: ``"squared_exponential"`` or ``"exponential"``.
        independent_variances: ``v_i >= 0`` added on the diagonal.

    Returns:
        The ``N x N`` joint covariance in reading order.

    Raises:
        ValueError: If shapes disagree, a value is out of range or the matrix
            is not positive definite (two readings with one warped position
            need an independent variance).

    Equation:
        [EQ-MEAS-FUS-093].

    References:
        [EQ-MEAS-FUS-093]; [EQ-MEAS-FUS-062] for the scaling and the check.

    """
    corr = warped_correlation(positions, warp, length_scale, kernel=kernel)
    return _scale(corr, standard_deviations, independent_variances)


@_equation("EQ-MEAS-FUS-094")
@_scientific_method(
    "uncertis.gaussian_field_posterior",
    operation="stats.inference.gaussian_field_conditioning",
)
def gaussian_field_posterior(
    covariance: Sequence[Sequence[float]],
    observed: Sequence[int],
    values: Sequence[float],
    noise_variances: Sequence[float],
    *,
    prior_mean: Sequence[float] | None = None,
) -> FieldPosterior:
    """Condition a Gaussian field on noisy readings at some of its points.

    The field ``f`` at ``N`` points has the prior ``N(mu, K)``; the readings
    are ``y_j = f_(o_j) + e_j`` with independent ``e_j ~ N(0, v_j)``. With
    ``S = K_OO + diag(v)`` the posterior at all ``N`` points is
    ``mu + K_.O S^-1 (y - mu_O)`` with covariance ``K - K_.O S^-1 K_O.``.

    Args:
        covariance: The joint prior covariance ``K`` of all points, for
            example from :func:`gibbs_covariance` or
            :func:`warped_covariance` (without the nugget of the readings).
        observed: Distinct indices ``o_j`` of the observed points.
        values: The readings ``y_j``.
        noise_variances: ``v_j >= 0``.
        prior_mean: Prior mean ``mu`` (zeros by default).

    Returns:
        The posterior mean and covariance at all points.

    Raises:
        ValueError: If shapes disagree, an index is repeated or out of range,
            a value is not finite, or ``S`` is not positive definite.

    Equation:
        [EQ-MEAS-FUS-094].

    References:
        [EQ-MEAS-FUS-094]; classical Gaussian conditioning, checked in the
        tests against the information form and sequential scalar updates.

    """
    k = tuple(tuple(float(v) for v in row) for row in covariance)
    size = len(k)
    if size == 0 or any(len(row) != size for row in k):
        raise ValueError("covariance must be a non-empty square matrix")
    obs = [int(i) for i in observed]
    if len(set(obs)) != len(obs) or any(not 0 <= i < size for i in obs):
        raise ValueError("observed must hold distinct indices of the field")
    y = [float(v) for v in values]
    noise = [float(v) for v in noise_variances]
    mu = [0.0] * size if prior_mean is None else [float(v) for v in prior_mean]
    if len(y) != len(obs) or len(noise) != len(obs) or len(mu) != size:
        raise ValueError("one reading and one noise variance per observed index")
    if any(not math.isfinite(v) for v in y + mu) or any(
        not (math.isfinite(v) and v >= 0.0) for v in noise
    ):
        raise ValueError("values must be finite and noise variances non-negative")
    if not obs:
        return FieldPosterior(tuple(mu), k)
    s = tuple(
        tuple(k[a][b] + (noise[i] if a == b else 0.0) for b in obs)
        for i, a in enumerate(obs)
    )
    factor = cholesky(s)
    resid = tuple(y[j] - mu[o] for j, o in enumerate(obs))
    alpha = cholesky_solve(factor, resid)
    mean = tuple(
        mu[i] + math.fsum(k[i][o] * alpha[j] for j, o in enumerate(obs))
        for i in range(size)
    )
    # columns of S^-1 K_O. for every point
    solved = [cholesky_solve(factor, tuple(k[o][i] for o in obs)) for i in range(size)]
    cov = tuple(
        tuple(
            k[i][m] - math.fsum(k[i][o] * solved[m][j] for j, o in enumerate(obs))
            for m in range(size)
        )
        for i in range(size)
    )
    sym = tuple(
        tuple(0.5 * (cov[i][m] + cov[m][i]) for m in range(size)) for i in range(size)
    )
    return FieldPosterior(mean, sym)
