"""Estimated deviation scales of the functional prior of a calibration line.

:mod:`uncertis.measurement.calibration.calibration_functional_prior` models the
calibration curve as a line plus a zero-mean Gaussian-process deviation with
the squared-exponential covariance ``k(x, x') = tau^2 exp(-(x - x')^2 / (2
ell^2))`` and takes the variance ``tau^2`` and the length scale ``ell`` as
inputs. Here they are estimated from the calibration data.

- :func:`functional_log_marginal_likelihood` is the log marginal likelihood
  of the indications with the deviation and the line integrated out: the
  Gaussian marginal ``N(H m0, Sigma + H P H')`` for a stated line prior, and
  for a flat line prior the restricted likelihood with
  ``log |H' Sigma^-1 H|`` [EQ-MEAS-CAL-074].
- :func:`functional_log_marginal_gradient` is its analytic gradient in
  ``(log tau^2, log ell)`` [EQ-MEAS-CAL-075].
- :func:`estimate_functional_scales` maximises it on a box, by a grid start
  and a projected quasi-Newton search, and returns the estimate, the observed
  information in the log scales and the posterior of the line and curve at the
  estimate [EQ-MEAS-CAL-076].
- :func:`functional_inverse_with_estimated_scales` inverts the posterior mean
  curve at the estimated scales (or at stated ones, which is then the
  known-scale result of ``FunctionalCalibrationPosterior.inverse_prediction``)
  [EQ-MEAS-CAL-077].
- :func:`functional_scale_study` compares, for data drawn from the prior, the
  coverage of the intervals with the true scales and with the estimated ones
  [EQ-MEAS-CAL-077].

The formulas are derived here; the restricted-likelihood gradient is the
classical one and was not read, it is checked against finite differences. No
published source was read. The module is standard library only and sits in
layer 5.

References:
    [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075], [EQ-MEAS-CAL-076],
    [EQ-MEAS-CAL-077], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist, median

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration_functional_prior import (
    FunctionalCalibrationPosterior,
    FunctionalInversePrediction,
    functional_calibration_posterior,
)
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    inverse_spd,
    log_det_spd,
    matvec,
)

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

_MAX_SEARCH = 120
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_BOUND_NAMES = ("tau2_low", "tau2_high", "length_low", "length_high")


@_equation("EQ-MEAS-CAL-074")
def _vector(values: Sequence[float], name: str) -> Vector:
    """Return a vector of finite floats.

    Args:
        values: Candidate components.
        name: Field name used in error messages.

    Returns:
        The vector as a tuple.

    References:
        [EQ-MEAS-CAL-074]. No mathematical equation is evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


@_equation("EQ-MEAS-CAL-074")
def _data(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
) -> tuple[Vector, Vector, Vector]:
    """Validate the standards, indications and error scales.

    Args:
        x: Reference values.
        z: Indications.
        noise_sd: One standard deviation or one per standard.

    Returns:
        The three vectors.

    Raises:
        ValueError: If there are fewer than four standards, the lengths
            differ, the references coincide or a scale is not positive.

    References:
        [EQ-MEAS-CAL-074]. No mathematical equation is evaluated.

    """
    xs, zs = _vector(x, "x"), _vector(z, "z")
    if len(xs) != len(zs) or len(xs) < 4:
        raise ValueError("x and z need the same length, at least four")
    if max(xs) == min(xs):
        raise ValueError("the reference values must not all be equal")
    if isinstance(noise_sd, int | float):
        sds = (require_finite_real(noise_sd, name="noise_sd"),) * len(xs)
    else:
        sds = _vector(noise_sd, "noise_sd")
        if len(sds) != len(xs):
            raise ValueError("noise_sd needs one value per standard")
    if any(s <= 0.0 for s in sds):
        raise ValueError("noise_sd must be positive")
    return xs, zs, sds


@_equation("EQ-MEAS-CAL-074")
def _line_prior(
    prior_mean: Sequence[float] | None,
    prior_covariance: Sequence[Sequence[float]] | None,
) -> tuple[Vector, Matrix] | None:
    """Validate the optional Gaussian prior of the line.

    Args:
        prior_mean: Prior mean ``(slope, intercept)``.
        prior_covariance: Positive-definite 2 by 2 prior covariance.

    Returns:
        ``None`` for a flat prior, else the mean and the covariance.

    Raises:
        ValueError: If only a mean is given or a shape is wrong.

    References:
        [EQ-MEAS-CAL-074]. No mathematical equation is evaluated.

    """
    if prior_covariance is None:
        if prior_mean is not None:
            raise ValueError("prior_mean needs a prior_covariance")
        return None
    pc = tuple(_vector(r, "prior_covariance") for r in prior_covariance)
    if len(pc) != 2 or any(len(r) != 2 for r in pc):
        raise ValueError("prior_covariance must be 2 by 2")
    m0 = (0.0, 0.0) if prior_mean is None else _vector(prior_mean, "prior_mean")
    if len(m0) != 2:
        raise ValueError("prior_mean must have two values")
    return m0, pc


@_equation("EQ-MEAS-CAL-074")
def _scales(tau2: float, length: float) -> tuple[float, float]:
    """Validate a variance and a length scale.

    Args:
        tau2: ``tau^2``.
        length: ``ell``.

    Returns:
        The two values as floats.

    Raises:
        ValueError: If either is not positive.

    References:
        [EQ-MEAS-CAL-074]. No mathematical equation is evaluated.

    """
    t = require_finite_real(tau2, name="deviation_variance")
    ell = require_finite_real(length, name="length_scale")
    if t <= 0.0 or ell <= 0.0:
        raise ValueError("deviation_variance and length_scale must be positive")
    return t, ell


@_equation("EQ-MEAS-CAL-075")
def _kernel_terms(
    xs: Vector, tau2: float, length: float
) -> tuple[list[list[float]], list[list[float]]]:
    """Return ``K`` and ``K * d^2 / ell^2`` on the standards.

    Args:
        xs: Reference values.
        tau2: ``tau^2``.
        length: ``ell``.

    Returns:
        The covariance of the deviation and its derivative with respect to
        ``log ell``.

    References:
        [EQ-MEAS-CAL-075].

    """
    n = len(xs)
    k = [[0.0] * n for _ in range(n)]
    dk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            d2 = ((xs[i] - xs[j]) / length) ** 2
            v = tau2 * math.exp(-0.5 * d2)
            k[i][j] = k[j][i] = v
            dk[i][j] = dk[j][i] = v * d2
    return k, dk


@_equation("EQ-MEAS-CAL-074")
@_equation("EQ-MEAS-CAL-075")
def _evaluate(
    xs: Vector,
    zs: Vector,
    sds: Vector,
    prior: tuple[Vector, Matrix] | None,
    tau2: float,
    length: float,
    *,
    gradient: bool,
) -> tuple[float, Vector]:
    """Return the log marginal likelihood and optionally its gradient.

    With ``Sigma = K + diag(sigma^2)``: for a stated line prior
    ``C = Sigma + H P H'``, ``r = z - H m0`` and the log likelihood is
    ``-(1/2) (r' C^-1 r + log |C| + n log 2 pi)``, with gradient
    ``(1/2) (a' K_k a - tr(C^-1 K_k))``, ``a = C^-1 r``; for a flat prior
    ``Pi = Sigma^-1 - Sigma^-1 H (H' Sigma^-1 H)^-1 H' Sigma^-1`` and the log
    likelihood is ``-(1/2) (z' Pi z + log |Sigma| + log |H' Sigma^-1 H| + n
    log 2 pi)`` with gradient ``(1/2) (z' Pi K_k Pi z - tr(Pi K_k))``
    [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075].

    Args:
        xs: Reference values.
        zs: Indications.
        sds: Error standard deviations.
        prior: ``None`` (flat) or the line prior mean and covariance.
        tau2: ``tau^2``.
        length: ``ell``.
        gradient: Whether to compute the gradient.

    Returns:
        The log likelihood and the gradient in ``(log tau^2, log ell)``
        (empty when not requested).

    Raises:
        ValueError: If a matrix is not positive definite.

    References:
        [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075].

    """
    n = len(xs)
    k, dk = _kernel_terms(xs, tau2, length)
    rows = range(n)
    sigma = [[k[i][j] + (sds[i] ** 2 if i == j else 0.0) for j in rows] for i in rows]
    h = tuple((xi, 1.0) for xi in xs)
    if prior is not None:
        m0, pc = prior
        for i in rows:
            for j in rows:
                sigma[i][j] += math.fsum(
                    h[i][a] * pc[a][b] * h[j][b] for a in range(2) for b in range(2)
                )
        cmat = tuple(tuple(r) for r in sigma)
        c_inv = inverse_spd(cmat)
        r = tuple(zs[i] - m0[0] * xs[i] - m0[1] for i in rows)
        a = matvec(c_inv, r)
        quad = math.fsum(ri * ai for ri, ai in zip(r, a, strict=True))
        value = -0.5 * (quad + log_det_spd(cmat)) - n * _HALF_LOG_2PI
        if not gradient:
            return value, ()
        grads = []
        for kk in (k, dk):
            qf = math.fsum(a[i] * kk[i][j] * a[j] for i in rows for j in rows)
            tr = math.fsum(c_inv[i][j] * kk[i][j] for i in rows for j in rows)
            grads.append(0.5 * (qf - tr))
        return value, tuple(grads)
    smat = tuple(tuple(r) for r in sigma)
    s_inv = inverse_spd(smat)
    cols = [matvec(s_inv, tuple(row[c] for row in h)) for c in range(2)]
    a_mat = tuple(
        tuple(math.fsum(h[i][r] * cols[u][i] for i in rows) for u in range(2))
        for r in range(2)
    )
    a_inv = inverse_spd(a_mat)
    rhs = tuple(math.fsum(cols[u][i] * zs[i] for i in rows) for u in range(2))
    beta = tuple(math.fsum(a_inv[r][u] * rhs[u] for u in range(2)) for r in range(2))
    pz = matvec(s_inv, tuple(zs[i] - beta[0] * xs[i] - beta[1] for i in rows))
    quad = math.fsum(zi * pi for zi, pi in zip(zs, pz, strict=True))
    value = -0.5 * (quad + log_det_spd(smat) + log_det_spd(a_mat)) - n * _HALF_LOG_2PI
    if not gradient:
        return value, ()
    grads = []
    for kk in (k, dk):
        qf = math.fsum(pz[i] * kk[i][j] * pz[j] for i in rows for j in rows)
        tr_s = math.fsum(s_inv[i][j] * kk[i][j] for i in rows for j in rows)
        t = [matvec(tuple(tuple(r) for r in kk), cols[u]) for u in range(2)]
        inner = [
            [math.fsum(cols[r][i] * t[u][i] for i in rows) for u in range(2)]
            for r in range(2)
        ]
        tr_a = math.fsum(a_inv[r][u] * inner[u][r] for r in range(2) for u in range(2))
        grads.append(0.5 * (qf - (tr_s - tr_a)))
    return value, tuple(grads)


@_equation("EQ-MEAS-CAL-074")
@_scientific_method(
    "uncertis.functional_log_marginal_likelihood",
    operation="measurement.calibration.functional_scale_likelihood",
)
def functional_log_marginal_likelihood(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
    deviation_variance: float,
    length_scale: float,
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return the log marginal likelihood of the indications.

    The deviation (squared-exponential, variance ``tau^2``, length ``ell``)
    and the line are integrated out. With a stated line prior ``N(m0, P)``
    the indications are ``N(H m0, K + diag(sigma^2) + H P H')``; with a flat
    prior the likelihood is the restricted one, the limit of the Gaussian
    one plus ``log kappa`` as ``P = kappa I``, ``kappa -> infinity``
    [EQ-MEAS-CAL-074].

    Args:
        x: Reference values (at least four, not all equal).
        z: Indications.
        noise_sd: Known error standard deviation, one number or one per
            standard.
        deviation_variance: ``tau^2 > 0``.
        length_scale: ``ell > 0``.
        prior_mean: Prior mean ``(slope, intercept)`` of the line; needs
            ``prior_covariance``.
        prior_covariance: Positive-definite 2 by 2 prior covariance; omit
            for a flat prior.

    Returns:
        The log marginal likelihood.

    Raises:
        ValueError: If an input is invalid or a matrix is singular.

    References:
        [EQ-MEAS-CAL-074].

    """
    xs, zs, sds = _data(x, z, noise_sd)
    tau2, ell = _scales(deviation_variance, length_scale)
    prior = _line_prior(prior_mean, prior_covariance)
    return _evaluate(xs, zs, sds, prior, tau2, ell, gradient=False)[0]


@_equation("EQ-MEAS-CAL-075")
@_scientific_method(
    "uncertis.functional_log_marginal_gradient",
    operation="measurement.calibration.functional_scale_likelihood",
)
def functional_log_marginal_gradient(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
    deviation_variance: float,
    length_scale: float,
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
) -> tuple[float, float]:
    """Return the gradient of the log marginal likelihood in the log scales.

    The derivative with respect to ``log tau^2`` uses ``dK = K`` and that
    with respect to ``log ell`` uses ``dK_ij = K_ij (x_i - x_j)^2 / ell^2``;
    the likelihood derivative is ``(1/2) (a' dK a - tr(C^-1 dK))`` for a
    stated line prior and ``(1/2) (z' Pi dK Pi z - tr(Pi dK))`` for a flat
    one [EQ-MEAS-CAL-075].

    Args:
        x: Reference values.
        z: Indications.
        noise_sd: Known error standard deviation.
        deviation_variance: ``tau^2 > 0``.
        length_scale: ``ell > 0``.
        prior_mean: Prior mean of the line.
        prior_covariance: Prior covariance of the line, or ``None`` (flat).

    Returns:
        ``(d / d log tau^2, d / d log ell)``.

    Raises:
        ValueError: If an input is invalid or a matrix is singular.

    References:
        [EQ-MEAS-CAL-075].

    """
    xs, zs, sds = _data(x, z, noise_sd)
    tau2, ell = _scales(deviation_variance, length_scale)
    prior = _line_prior(prior_mean, prior_covariance)
    g = _evaluate(xs, zs, sds, prior, tau2, ell, gradient=True)[1]
    return g[0], g[1]


@dataclass(frozen=True)
class FunctionalScaleFit:
    """Maximum marginal-likelihood scales of the functional prior.

    Attributes:
        deviation_variance: Estimated ``tau^2``.
        length_scale: Estimated ``ell``.
        log_likelihood: Log marginal likelihood at the estimate.
        gradient: Its gradient in ``(log tau^2, log ell)`` (zero at an
            interior optimum).
        information: Observed information in the log scales, the negative
            Hessian by central differences of the analytic gradient.
        standard_errors: Square roots of the diagonal of its inverse (``nan``
            when it is not positive definite); standard errors of the log
            scales, a local approximation.
        at_bound: Names of the bounds the estimate sits on, from
            ``tau2_low``, ``tau2_high``, ``length_low``, ``length_high``.
        grid_best: ``(tau^2, ell, log likelihood)`` of the best grid point.
        evaluations: Number of likelihood evaluations.
        posterior: The posterior of the line and curve at the estimate.

    References:
        [EQ-MEAS-CAL-076].

    """

    deviation_variance: float
    length_scale: float
    log_likelihood: float
    gradient: tuple[float, float]
    information: Matrix
    standard_errors: tuple[float, float]
    at_bound: tuple[str, ...]
    grid_best: tuple[float, float, float]
    evaluations: int
    posterior: FunctionalCalibrationPosterior


@_equation("EQ-MEAS-CAL-076")
def _default_bounds(
    xs: Vector, sds: Vector
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the default bounds of the variance and the length scale.

    The variance runs over ``[1e-4, 1e4]`` times the mean error variance and
    the length scale from a fifth of the mean spacing to five times the range
    of the standards.

    Args:
        xs: Reference values.
        sds: Error standard deviations.

    Returns:
        The variance bounds and the length bounds.

    References:
        [EQ-MEAS-CAL-076]. No mathematical equation is evaluated.

    """
    mean_var = math.fsum(s * s for s in sds) / len(sds)
    span = max(xs) - min(xs)
    spacing = span / (len(xs) - 1)
    return (1e-4 * mean_var, 1e4 * mean_var), (0.2 * spacing, 5.0 * span)


@_equation("EQ-MEAS-CAL-076")
def _check_bounds(
    bounds: tuple[float, float] | None,
    default: tuple[float, float],
    name: str,
) -> tuple[float, float]:
    """Validate a user-given interval or return the default one.

    Args:
        bounds: Interval or ``None``.
        default: Interval used when ``bounds`` is ``None``.
        name: Field name used in error messages.

    Returns:
        The interval.

    Raises:
        ValueError: If the interval is not ``0 < low < high``.

    References:
        [EQ-MEAS-CAL-076]. No mathematical equation is evaluated.

    """
    if bounds is None:
        return default
    lo = require_finite_real(bounds[0], name=name)
    hi = require_finite_real(bounds[1], name=name)
    if not 0.0 < lo < hi:
        raise ValueError(f"{name} needs 0 < low < high")
    return lo, hi


@_equation("EQ-MEAS-CAL-076")
def _information(
    xs: Vector,
    zs: Vector,
    sds: Vector,
    prior: tuple[Vector, Matrix] | None,
    u: Sequence[float],
) -> Matrix:
    """Return the observed information in the log scales.

    The negative Hessian of the log likelihood by central differences of the
    analytic gradient, symmetrised [EQ-MEAS-CAL-076].

    Args:
        xs: Reference values.
        zs: Indications.
        sds: Error standard deviations.
        prior: Line prior or ``None``.
        u: ``(log tau^2, log ell)``.

    Returns:
        The 2 by 2 matrix.

    Raises:
        ValueError: If a matrix is not positive definite.

    References:
        [EQ-MEAS-CAL-076].

    """
    h = 1e-4
    cols = []
    for j in range(2):
        up, dn = list(u), list(u)
        up[j] += h
        dn[j] -= h
        gp = _evaluate(
            xs, zs, sds, prior, math.exp(up[0]), math.exp(up[1]), gradient=True
        )[1]
        gm = _evaluate(
            xs, zs, sds, prior, math.exp(dn[0]), math.exp(dn[1]), gradient=True
        )[1]
        cols.append([-(gp[i] - gm[i]) / (2.0 * h) for i in range(2)])
    off = 0.5 * (cols[0][1] + cols[1][0])
    return ((cols[0][0], off), (off, cols[1][1]))


@_equation("EQ-MEAS-CAL-074")
@_equation("EQ-MEAS-CAL-075")
@_equation("EQ-MEAS-CAL-076")
@_scientific_method(
    "uncertis.estimate_functional_scales",
    operation="measurement.calibration.functional_scale_estimation",
)
def estimate_functional_scales(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    tau2_bounds: tuple[float, float] | None = None,
    length_bounds: tuple[float, float] | None = None,
    grid: tuple[int, int] = (9, 9),
) -> FunctionalScaleFit:
    """Estimate ``tau^2`` and ``ell`` by maximising the marginal likelihood.

    The search is on ``(log tau^2, log ell)`` in a box. A grid (``grid``
    points per axis, evenly spaced on the log scale, bounds included) gives
    the start; a projected BFGS search with the analytic gradient of
    [EQ-MEAS-CAL-075] and backtracking refines it [EQ-MEAS-CAL-076]. The
    deviation scales are only weakly identified by a few standards: the
    estimate can sit on a bound (reported in ``at_bound``) and the likelihood
    can be flat along a ridge, so the result is a point of the box, not a
    guarantee of a global maximum.

    Args:
        x: Reference values (at least four, not all equal).
        z: Indications.
        noise_sd: Known error standard deviation, one number or one per
            standard.
        prior_mean: Prior mean ``(slope, intercept)`` of the line.
        prior_covariance: Positive-definite 2 by 2 prior covariance of the
            line; omit for a flat prior (restricted likelihood).
        tau2_bounds: Interval ``(low, high)`` of ``tau^2``; default
            ``[1e-4, 1e4]`` times the mean error variance.
        length_bounds: Interval of ``ell``; default from a fifth of the mean
            spacing to five times the range.
        grid: Number of grid points of ``tau^2`` and of ``ell``, each at
            least 2.

    Returns:
        The estimate, its observed information and the posterior at it.

    Raises:
        ValueError: If an input is invalid or no grid point has a defined
            likelihood.

    References:
        [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075], [EQ-MEAS-CAL-076].

    """
    xs, zs, sds = _data(x, z, noise_sd)
    prior = _line_prior(prior_mean, prior_covariance)
    d_tau, d_len = _default_bounds(xs, sds)
    tb = _check_bounds(tau2_bounds, d_tau, "tau2_bounds")
    lb = _check_bounds(length_bounds, d_len, "length_bounds")
    if len(grid) != 2 or min(grid) < 2:
        raise ValueError("grid needs two counts of at least 2")
    lo = (math.log(tb[0]), math.log(lb[0]))
    hi = (math.log(tb[1]), math.log(lb[1]))
    count = 0

    def negative(u: Sequence[float], *, grad: bool) -> tuple[float, Vector]:
        """Return minus the log likelihood and optionally its gradient.

        Args:
            u: ``(log tau^2, log ell)``.
            grad: Whether the gradient is wanted.

        Returns:
            The negated value and gradient (``+inf`` where undefined).

        References:
            [EQ-MEAS-CAL-075].

        """
        nonlocal count
        count += 1
        try:
            v, g = _evaluate(
                xs, zs, sds, prior, math.exp(u[0]), math.exp(u[1]), gradient=grad
            )
        except ValueError:
            return math.inf, (0.0, 0.0)
        return -v, tuple(-c for c in g)

    best = (math.inf, (lo[0], lo[1]))
    for i in range(grid[0]):
        for j in range(grid[1]):
            start = (
                lo[0] + (hi[0] - lo[0]) * i / (grid[0] - 1),
                lo[1] + (hi[1] - lo[1]) * j / (grid[1] - 1),
            )
            value = negative(start, grad=False)[0]
            if value < best[0]:
                best = (value, start)
    if not math.isfinite(best[0]):
        raise ValueError("the marginal likelihood is undefined on the grid")
    grid_best = (math.exp(best[1][0]), math.exp(best[1][1]), -best[0])
    u = list(best[1])
    f, g = negative(u, grad=True)
    inv_h = [[1.0, 0.0], [0.0, 1.0]]
    for _ in range(_MAX_SEARCH):
        free = [
            not ((u[i] <= lo[i] and g[i] > 0.0) or (u[i] >= hi[i] and g[i] < 0.0))
            for i in range(2)
        ]
        if max((abs(g[i]) for i in range(2) if free[i]), default=0.0) < 1e-9:
            break
        d = [
            -(inv_h[i][0] * g[0] + inv_h[i][1] * g[1]) if free[i] else 0.0
            for i in range(2)
        ]
        if g[0] * d[0] + g[1] * d[1] >= 0.0:
            inv_h = [[1.0, 0.0], [0.0, 1.0]]
            d = [-g[i] if free[i] else 0.0 for i in range(2)]
        big = max(abs(d[0]), abs(d[1]))
        if big > 2.0:
            d = [c * 2.0 / big for c in d]
        step = 1.0
        moved = False
        trial = list(u)
        ft, gt = f, g
        for _ in range(40):
            trial = [min(max(u[i] + step * d[i], lo[i]), hi[i]) for i in range(2)]
            ft, gt = negative(trial, grad=True)
            decrease = g[0] * (trial[0] - u[0]) + g[1] * (trial[1] - u[1])
            if math.isfinite(ft) and ft <= f + 1e-4 * decrease:
                moved = True
                break
            step *= 0.5
        if not moved:
            break
        s = [trial[i] - u[i] for i in range(2)]
        y = [gt[i] - g[i] for i in range(2)]
        sy = s[0] * y[0] + s[1] * y[1]
        if sy > 1e-12:
            hy = [inv_h[i][0] * y[0] + inv_h[i][1] * y[1] for i in range(2)]
            yhy = y[0] * hy[0] + y[1] * hy[1]
            inv_h = [
                [
                    inv_h[i][j]
                    + (1.0 + yhy / sy) * s[i] * s[j] / sy
                    - (hy[i] * s[j] + s[i] * hy[j]) / sy
                    for j in range(2)
                ]
                for i in range(2)
            ]
        tiny = max(abs(s[0]), abs(s[1])) < 1e-12
        u, f, g = trial, ft, gt
        if tiny:
            break
    info = _information(xs, zs, sds, prior, u)
    try:
        inv = inverse_spd(info)
        ses = (math.sqrt(inv[0][0]), math.sqrt(inv[1][1]))
    except ValueError:
        ses = (math.nan, math.nan)
    flags = (u[0] <= lo[0], u[0] >= hi[0], u[1] <= lo[1], u[1] >= hi[1])
    at_bound = tuple(n for n, hit in zip(_BOUND_NAMES, flags, strict=True) if hit)
    tau2, ell = math.exp(u[0]), math.exp(u[1])
    post = functional_calibration_posterior(
        xs, zs, sds, tau2, ell, prior_mean=prior_mean, prior_covariance=prior_covariance
    )
    return FunctionalScaleFit(
        deviation_variance=tau2,
        length_scale=ell,
        log_likelihood=-f,
        gradient=(-g[0], -g[1]),
        information=info,
        standard_errors=ses,
        at_bound=at_bound,
        grid_best=grid_best,
        evaluations=count,
        posterior=post,
    )


@dataclass(frozen=True)
class ScalePlugInInverse:
    """Inverse prediction with the deviation scales plugged in.

    Attributes:
        deviation_variance: ``tau^2`` used.
        length_scale: ``ell`` used.
        estimated: Whether the scales were estimated (``False`` for stated
            ones).
        fit: The scale estimate, ``None`` for stated scales.
        posterior: The posterior at the scales used.
        inverse: The inverse prediction.

    References:
        [EQ-MEAS-CAL-077].

    """

    deviation_variance: float
    length_scale: float
    estimated: bool
    fit: FunctionalScaleFit | None
    posterior: FunctionalCalibrationPosterior
    inverse: FunctionalInversePrediction


@_equation("EQ-MEAS-CAL-077")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No matching posterior-curve inversion with estimated discrepancy "
        "scales was located in the guide."
    ),
)
@_scientific_method(
    "uncertis.functional_inverse_with_estimated_scales",
    operation="measurement.calibration.functional_inverse_prediction",
)
def functional_inverse_with_estimated_scales(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
    z_new: float,
    u_z: float,
    *,
    known_scales: tuple[float, float] | None = None,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    tau2_bounds: tuple[float, float] | None = None,
    length_bounds: tuple[float, float] | None = None,
    grid: tuple[int, int] = (9, 9),
    search: tuple[float, float] | None = None,
) -> ScalePlugInInverse:
    """Invert the posterior mean curve with estimated deviation scales.

    The scales are estimated by :func:`estimate_functional_scales` and the
    posterior of
    :func:`~uncertis.measurement.calibration.calibration_functional_prior.functional_calibration_posterior`
    at them is inverted for the new indication, with the first-order
    uncertainty ``(var f + u_z^2) / m'^2`` of the known-scale case: the
    uncertainty of the scales themselves is not propagated, which is the
    source of the coverage loss measured by :func:`functional_scale_study`
    [EQ-MEAS-CAL-077]. With ``known_scales`` nothing is estimated and the
    result is the known-scale inverse prediction.

    Args:
        x: Reference values.
        z: Indications.
        noise_sd: Known error standard deviation.
        z_new: New indication.
        u_z: Non-negative standard uncertainty of the new indication.
        known_scales: ``(tau^2, ell)`` to use without estimation.
        prior_mean: Prior mean of the line.
        prior_covariance: Prior covariance of the line, or ``None`` (flat).
        tau2_bounds: Bounds of ``tau^2`` for the estimation.
        length_bounds: Bounds of ``ell`` for the estimation.
        grid: Grid size of the estimation.
        search: Interval of the root search of the inverse prediction.

    Returns:
        The scales used, the posterior and the inverse prediction.

    Raises:
        ValueError: If an input is invalid or the root is not bracketed.

    References:
        [EQ-MEAS-CAL-077], [REF-JCGM-100-2008].

    """
    if known_scales is None:
        fit = estimate_functional_scales(
            x,
            z,
            noise_sd,
            prior_mean=prior_mean,
            prior_covariance=prior_covariance,
            tau2_bounds=tau2_bounds,
            length_bounds=length_bounds,
            grid=grid,
        )
        post = fit.posterior
        tau2, ell, estimated = fit.deviation_variance, fit.length_scale, True
    else:
        fit = None
        tau2, ell = _scales(known_scales[0], known_scales[1])
        post = functional_calibration_posterior(
            x,
            z,
            noise_sd,
            tau2,
            ell,
            prior_mean=prior_mean,
            prior_covariance=prior_covariance,
        )
        estimated = False
    inv = post.inverse_prediction(z_new, u_z, search=search)
    return ScalePlugInInverse(tau2, ell, estimated, fit, post, inv)


@dataclass(frozen=True)
class FunctionalScaleStudy:
    """Seeded coverage with the true and the estimated deviation scales.

    Attributes:
        replications: Number of draws of line, deviation and data.
        level: Nominal level of the intervals.
        known_curve_coverage: Coverage of the interval for ``f(x_true)``
            with the true scales.
        estimated_curve_coverage: The same with the estimated scales.
        known_inverse_coverage: Coverage of ``x_hat +- z u`` with the true
            scales.
        estimated_inverse_coverage: The same with the estimated scales.
        mcse_known_curve: Monte Carlo standard error of the first.
        mcse_estimated_curve: Monte Carlo standard error of the second.
        mcse_known_inverse: Monte Carlo standard error of the third.
        mcse_estimated_inverse: Monte Carlo standard error of the fourth.
        curve_discordant: ``(known only, estimated only)`` counts of draws
            that one interval covers and the other does not.
        inverse_discordant: The same for the inverse intervals.
        median_variance_ratio: Median of estimated over true ``tau^2``.
        median_length_ratio: Median of estimated over true ``ell``.
        at_bound: Draws whose estimate sits on a bound of the box.
        skipped: Draws left out of the inverse coverage because one of the
            inverse predictions failed.

    References:
        [EQ-MEAS-CAL-077].

    """

    replications: int
    level: float
    known_curve_coverage: float
    estimated_curve_coverage: float
    known_inverse_coverage: float
    estimated_inverse_coverage: float
    mcse_known_curve: float
    mcse_estimated_curve: float
    mcse_known_inverse: float
    mcse_estimated_inverse: float
    curve_discordant: tuple[int, int]
    inverse_discordant: tuple[int, int]
    median_variance_ratio: float
    median_length_ratio: float
    at_bound: int
    skipped: int


@_equation("EQ-MEAS-CAL-077")
@_scientific_method(
    "uncertis.functional_scale_study",
    operation="measurement.calibration.functional_scale_coverage_study",
)
def functional_scale_study(
    design: Sequence[float],
    true_x: float,
    noise_sd: float,
    deviation_variance: float,
    length_scale: float,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    *,
    new_noise_sd: float | None = None,
    level: float = 0.95,
    replications: int = 200,
    grid: tuple[int, int] = (5, 5),
    seed: int | RandomStream | None = None,
) -> FunctionalScaleStudy:
    """Measure the coverage lost by plugging in estimated scales.

    Each replication draws ``(a, b) ~ N(m0, P)``, the deviation on the design
    and at ``true_x`` from the Gaussian process with the true scales, the
    calibration indications and a new indication at ``true_x``. It records
    whether ``f(true_x)`` lies in the central interval of the posterior and
    whether ``true_x`` lies in ``x_hat +- z u``, once with the true scales
    (exact for the curve, first order for the inverse) and once with the
    scales estimated from the same data [EQ-MEAS-CAL-077].

    Args:
        design: Reference values of the standards (at least four).
        true_x: Reference value of the new indication.
        noise_sd: Standard deviation of the calibration indications.
        deviation_variance: True ``tau^2``.
        length_scale: True ``ell``.
        prior_mean: Prior mean of ``(slope, intercept)``.
        prior_covariance: Prior covariance of ``(slope, intercept)``.
        new_noise_sd: Standard deviation of the new indication (default
            ``noise_sd``).
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        grid: Grid size of the estimation.
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-077].

    """
    xs = _vector(design, "design")
    if len(xs) < 4:
        raise ValueError("design needs at least four standards")
    xt = require_finite_real(true_x, name="true_x")
    sd = require_finite_real(noise_sd, name="noise_sd")
    sd0 = (
        sd
        if new_noise_sd is None
        else require_finite_real(new_noise_sd, name="new_noise_sd")
    )
    tau2, ell = _scales(deviation_variance, length_scale)
    prior = _line_prior(prior_mean, prior_covariance)
    if prior is None:
        raise ValueError("prior_covariance is required")
    m0, pc = prior
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    if sd <= 0.0 or sd0 <= 0.0:
        raise ValueError("noise standard deviations must be positive")
    rng = resolve_stream(seed).child("functional-scale-study").generator()
    pts = (*xs, xt)
    m = len(pts)
    gram = tuple(
        tuple(tau2 * math.exp(-0.5 * ((pts[i] - pts[j]) / ell) ** 2) for j in range(m))
        for i in range(m)
    )
    lg = cholesky_semidefinite(gram, tolerance=1e-10)
    lp = cholesky_semidefinite(pc)
    crit = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    hits_kc = hits_ec = hits_ki = hits_ei = 0
    kc_only = ec_only = ki_only = ei_only = skipped = bound = 0
    v_ratio: list[float] = []
    l_ratio: list[float] = []
    for _ in range(replications):
        e = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        a = m0[0] + lp[0][0] * e[0]
        b = m0[1] + lp[1][0] * e[0] + lp[1][1] * e[1]
        w = [rng.gauss(0.0, 1.0) for _ in range(m)]
        g = [math.fsum(lg[i][k] * w[k] for k in range(i + 1)) for i in range(m)]
        data = [a * xs[i] + b + g[i] + rng.gauss(0.0, sd) for i in range(len(xs))]
        truth = a * xt + b + g[-1]
        z_new = truth + rng.gauss(0.0, sd0)
        known = functional_calibration_posterior(
            xs, data, sd, tau2, ell, prior_mean=m0, prior_covariance=pc
        )
        fit = estimate_functional_scales(
            xs, data, sd, prior_mean=m0, prior_covariance=pc, grid=grid
        )
        est = fit.posterior
        v_ratio.append(fit.deviation_variance / tau2)
        l_ratio.append(fit.length_scale / ell)
        bound += bool(fit.at_bound)
        kc = abs(truth - known.mean(xt)) <= crit * math.sqrt(known.variance(xt))
        ec = abs(truth - est.mean(xt)) <= crit * math.sqrt(est.variance(xt))
        hits_kc += kc
        hits_ec += ec
        kc_only += kc and not ec
        ec_only += ec and not kc
        try:
            ik = known.inverse_prediction(z_new, sd0)
            ie = est.inverse_prediction(z_new, sd0)
        except ValueError:
            skipped += 1
            continue
        ki = abs(ik.x - xt) <= crit * ik.u
        ei = abs(ie.x - xt) <= crit * ie.u
        hits_ki += ki
        hits_ei += ei
        ki_only += ki and not ei
        ei_only += ei and not ki
    r = replications
    used = r - skipped

    def share(hits: int, total: int) -> tuple[float, float]:
        """Return a coverage and its Monte Carlo standard error.

        Args:
            hits: Number of covering intervals.
            total: Number of replications used.

        Returns:
            The coverage ``hits / total`` and ``sqrt(c (1 - c) / total)``.

        References:
            [EQ-MEAS-CAL-077].

        """
        if total == 0:
            return math.nan, math.nan
        c = hits / total
        return c, math.sqrt(c * (1.0 - c) / total)

    kc_cov, kc_se = share(hits_kc, r)
    ec_cov, ec_se = share(hits_ec, r)
    ki_cov, ki_se = share(hits_ki, used)
    ei_cov, ei_se = share(hits_ei, used)
    return FunctionalScaleStudy(
        replications=r,
        level=lv,
        known_curve_coverage=kc_cov,
        estimated_curve_coverage=ec_cov,
        known_inverse_coverage=ki_cov,
        estimated_inverse_coverage=ei_cov,
        mcse_known_curve=kc_se,
        mcse_estimated_curve=ec_se,
        mcse_known_inverse=ki_se,
        mcse_estimated_inverse=ei_se,
        curve_discordant=(kc_only, ec_only),
        inverse_discordant=(ki_only, ei_only),
        median_variance_ratio=median(v_ratio),
        median_length_ratio=median(l_ratio),
        at_bound=bound,
        skipped=skipped,
    )
