"""Unscented Kalman filter and unscented Rauch-Tung-Striebel smoother.

The additive-noise unscented Kalman filter (UKF) and the additive form of the
unscented Rauch-Tung-Striebel (URTS) smoother, written for time-invariant
nonlinear maps ``x_k = f(x_(k-1)) + q_k`` and ``y_k = h(x_k) + r_k`` with
``q_k ~ N(0, Q)`` and ``r_k ~ N(0, R)`` [EQ-MEAS-FUS-030].

``filtering`` sits above this layer, so the small filter needed for the
backward pass is written here. The smoother is coded as printed in the
course booklet of Sarkka (2012), Algorithm 4.3: the sigma points of the
filtered distribution are propagated through ``f`` again, the predicted mean
``m^-``, the predicted covariance ``P^-`` and the cross-covariance ``D`` are
formed, and then ``G = D (P^-)^-1``, ``m^s = m + G (m^s_next - m^-)``,
``P^s = P + G (P^s_next - P^-) G'``. On a linear model every sigma-point sum
is exact, so the result equals the Rauch-Tung-Striebel smoother of
:func:`uncertis.measurement.estimation.multirate_fusion.rts_smoother`.

Conventions. The state before the first prediction is ``x_0 ~ N(m_0, P_0)``
and the ``k``-th observation belongs to ``x_k``; a run of ``T`` observations
has the states ``x_0 .. x_T`` and the smoother returns all of them. An
observation may be ``None``: the step is then prediction only.

Not provided: time-dependent maps (``f`` and ``h`` take the state only) and
a repair of an indefinite covariance. Non-additive noise and the augmented
unscented filter are in :mod:`uncertis.measurement.estimation.augmented_smoother`.
With a small ``alpha`` the zeroth covariance weight is negative,
and a covariance that loses positive definiteness is refused, not repaired.

References:
    [EQ-MEAS-FUS-030], [REF-SARKKA-2012-BOOKLET],
    [REF-RAUCH-TUNG-STRIEBEL-1965], [REF-JULIER-UHLMANN-2004].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    log_det_spd,
    solve_spd,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "UnscentedSmoothed",
    "unscented_rts_smoother",
    "unscented_weights",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class UnscentedSmoothed:
    """Filtered, predicted and smoothed Gaussian moments of one run.

    Attributes:
        filtered_means: ``m_k`` for ``k = 0 .. T``; index 0 is the prior.
        filtered_covariances: ``P_k`` for ``k = 0 .. T``.
        predicted_means: ``m_k^-`` for ``k = 1 .. T``.
        predicted_covariances: ``P_k^-`` for ``k = 1 .. T``.
        smoothed_means: ``m_k^s`` for ``k = 0 .. T``.
        smoothed_covariances: ``P_k^s`` for ``k = 0 .. T``.
        gains: Smoother gains ``G_k`` for ``k = 0 .. T - 1``.
        log_likelihood: Sum of ``log N(y_k; mu_k, S_k)`` over the steps with
            an observation, the unscented approximation of ``log p(y_1:T)``.

    References:
        [EQ-MEAS-FUS-030].

    """

    filtered_means: tuple[Vector, ...]
    filtered_covariances: tuple[Matrix, ...]
    predicted_means: tuple[Vector, ...]
    predicted_covariances: tuple[Matrix, ...]
    smoothed_means: tuple[Vector, ...]
    smoothed_covariances: tuple[Matrix, ...]
    gains: tuple[Matrix, ...]
    log_likelihood: float


@_equation("EQ-MEAS-FUS-030")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.2.5, Eqs. (3.99), (3.101), pp. 53-54",
    review="equation_read",
    relation="background",
    note=(
        "Gives the scaling parameter and separate mean and covariance weights "
        "with a special central weight."
    ),
)
@_scientific_method(
    "uncertis.unscented_weights", operation="measurement.estimation.sigma_point_weights"
)
def unscented_weights(
    dimension: int,
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[float, Vector, Vector]:
    """Return the scaling ``lambda`` and the unscented weights.

    ``lambda = alpha^2 (n + kappa) - n``, ``W^m_0 = lambda / (n + lambda)``,
    ``W^c_0 = lambda / (n + lambda) + 1 - alpha^2 + beta`` and
    ``W^m_i = W^c_i = 1 / (2 (n + lambda))`` for ``i = 1 .. 2n``.

    Args:
        dimension: State dimension ``n``, at least one.
        alpha: Spread parameter, positive.
        beta: Prior-knowledge parameter; 2 suits a Gaussian.
        kappa: Secondary scaling.

    Returns:
        ``(lambda, mean_weights, covariance_weights)``, the weights of
        length ``2n + 1``.

    Raises:
        ValueError: If an argument is out of range or ``n + lambda <= 0``.

    Equation:
        [EQ-MEAS-FUS-030].

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.99) and (3.101), p. 54].

    """
    if dimension < 1:
        raise ValueError("dimension must be at least one")
    if not (math.isfinite(alpha) and math.isfinite(beta) and math.isfinite(kappa)):
        raise ValueError("alpha, beta and kappa must be finite")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    lam = alpha * alpha * (dimension + kappa) - dimension
    total = dimension + lam
    if total <= 0.0:
        raise ValueError("n + lambda must be positive; increase alpha or kappa")
    side = 1.0 / (2.0 * total)
    mean_w = (lam / total,) + (side,) * (2 * dimension)
    cov_w = (lam / total + 1.0 - alpha * alpha + beta,) + (side,) * (2 * dimension)
    return lam, mean_w, cov_w


@_equation("EQ-MEAS-FUS-030")
def _symmetric(matrix: Matrix) -> Matrix:
    """Average a square matrix with its transpose.

    Args:
        matrix: Square matrix.

    Returns:
        The symmetric part.

    References:
        [EQ-MEAS-FUS-030]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    return tuple(
        tuple(0.5 * (matrix[i][j] + matrix[j][i]) for j in range(n)) for i in range(n)
    )


@_equation("EQ-MEAS-FUS-030")
def _matrix(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Validate a finite rectangular matrix.

    Args:
        values: Rows.
        name: Name used in diagnostics.

    Returns:
        The matrix as a tuple of tuples of floats.

    Raises:
        ValueError: If it is empty, ragged or not finite.

    References:
        [EQ-MEAS-FUS-030]. No mathematical equation is evaluated.

    """
    rows = tuple(tuple(float(v) for v in row) for row in values)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError(f"{name} must be finite")
    return rows


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.98), (3.108)",
    relation="background",
)
def _sigma_points(mean: Vector, covariance: Matrix, lam: float) -> list[Vector]:
    """Return the ``2n + 1`` sigma points ``m`` and ``m +/- sqrt(n + lambda) L_i``.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        lam: Scaling ``lambda``.

    Returns:
        The sigma points, the mean first, then the ``n`` plus points, then
        the ``n`` minus points.

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.98), (3.108)]. The square
        root is the lower Cholesky factor.

    """
    n = len(mean)
    columns = transpose(cholesky_semidefinite(covariance))
    spread = math.sqrt(n + lam)
    points: list[Vector] = [mean]
    for sign in (1.0, -1.0):
        for column in columns:
            points.append(
                tuple(c + sign * spread * v for c, v in zip(mean, column, strict=True))
            )
    return points


@_equation("EQ-MEAS-FUS-030")
@_source("REF-SARKKA-2012-BOOKLET", where="Equation (3.100)", relation="background")
def _moments(
    points: Sequence[Vector],
    images: Sequence[Vector],
    center: Vector,
    mean_w: Vector,
    cov_w: Vector,
) -> tuple[Vector, Matrix, Matrix]:
    """Return the image mean, image covariance and cross-covariance.

    Args:
        points: Sigma points ``X^(i)``.
        images: Their images ``g(X^(i))``.
        center: The mean the points were built around.
        mean_w: Mean weights.
        cov_w: Covariance weights.

    Returns:
        ``(mu, sum W^c (g - mu)(g - mu)', sum W^c (X - m)(g - mu)')``; no
        noise covariance is added.

    References:
        [EQ-MEAS-FUS-030], [REF-SARKKA-2012-BOOKLET, Equation (3.100)].

    """
    n, d = len(center), len(images[0])
    mu = tuple(
        math.fsum(w * img[j] for w, img in zip(mean_w, images, strict=True))
        for j in range(d)
    )
    cov = [[0.0] * d for _ in range(d)]
    cross = [[0.0] * d for _ in range(n)]
    for w, pt, img in zip(cov_w, points, images, strict=True):
        dy = tuple(a - b for a, b in zip(img, mu, strict=True))
        dx = tuple(a - b for a, b in zip(pt, center, strict=True))
        for i in range(d):
            for j in range(d):
                cov[i][j] += w * dy[i] * dy[j]
        for i in range(n):
            for j in range(d):
                cross[i][j] += w * dx[i] * dy[j]
    return (
        mu,
        _symmetric(tuple(tuple(r) for r in cov)),
        tuple(tuple(r) for r in cross),
    )


@_equation("EQ-MEAS-FUS-030")
def _right_divide(numerator: Matrix, denominator: Matrix) -> Matrix:
    """Return ``N D^-1`` for a symmetric positive-definite ``D``.

    Args:
        numerator: Matrix ``N`` with as many columns as ``D`` has rows.
        denominator: Symmetric positive-definite ``D``.

    Returns:
        ``N D^-1``, row by row from ``D x = N_i'``.

    Raises:
        ValueError: If ``D`` is not positive definite.

    References:
        [EQ-MEAS-FUS-030]. The gain forms ``K = C S^-1`` and ``G = D P^-1``.

    """
    return tuple(solve_spd(denominator, row) for row in numerator)


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.108)-(3.110) and (4.27)-(4.28)",
    relation="background",
)
def _predict(
    f: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    q: Matrix,
    lam: float,
    mean_w: Vector,
    cov_w: Vector,
) -> tuple[Vector, Matrix, Matrix]:
    """Unscented prediction through ``f`` with additive noise ``Q``.

    Args:
        f: Transition map.
        mean: Filtered mean ``m_k``.
        covariance: Filtered covariance ``P_k``.
        q: Process covariance.
        lam: Scaling ``lambda``.
        mean_w: Mean weights.
        cov_w: Covariance weights.

    Returns:
        ``(m^-_(k+1), P^-_(k+1), D_(k+1))``.

    Raises:
        ValueError: If a shape disagrees or the covariance is not positive
            semidefinite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.108)-(3.110) and (4.27)-(4.28)].

    """
    points = _sigma_points(mean, covariance, lam)
    images = [_vector(f(p), "f(x)") for p in points]
    if len(images[0]) != len(mean):
        raise ValueError("f must return a vector of the state dimension")
    mu, spread, cross = _moments(points, images, mean, mean_w, cov_w)
    n = len(mean)
    pred = tuple(tuple(spread[i][j] + q[i][j] for j in range(n)) for i in range(n))
    return mu, pred, cross


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.111)-(3.114)",
    relation="background",
)
def _update(
    h: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    r: Matrix,
    y: Vector,
    lam: float,
    mean_w: Vector,
    cov_w: Vector,
) -> tuple[Vector, Matrix, float]:
    """Unscented measurement update with additive noise ``R``.

    Args:
        h: Observation map.
        mean: Predicted mean ``m_k^-``.
        covariance: Predicted covariance ``P_k^-``.
        r: Observation covariance.
        y: Observation ``y_k``.
        lam: Scaling ``lambda``.
        mean_w: Mean weights.
        cov_w: Covariance weights.

    Returns:
        ``(m_k, P_k, log N(y; mu, S))``.

    Raises:
        ValueError: If shapes disagree or ``S`` is not positive definite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.111)-(3.114)].

    """
    points = _sigma_points(mean, covariance, lam)
    images = [_vector(h(p), "h(x)") for p in points]
    m = len(images[0])
    if m != len(y) or len(r) != m:
        raise ValueError("h, R and the observation must share one dimension")
    mu, spread, cross = _moments(points, images, mean, mean_w, cov_w)
    s = tuple(tuple(spread[i][j] + r[i][j] for j in range(m)) for i in range(m))
    gain = _right_divide(cross, s)
    v = tuple(a - b for a, b in zip(y, mu, strict=True))
    n = len(mean)
    new_mean = tuple(
        mean[i] + math.fsum(gain[i][j] * v[j] for j in range(m)) for i in range(n)
    )
    ks = tuple(
        tuple(math.fsum(gain[i][a] * s[a][b] for a in range(m)) for b in range(m))
        for i in range(n)
    )
    new_cov = _symmetric(
        tuple(
            tuple(
                covariance[i][j] - math.fsum(ks[i][a] * gain[j][a] for a in range(m))
                for j in range(n)
            )
            for i in range(n)
        )
    )
    quad = math.fsum(a * b for a, b in zip(v, solve_spd(s, v), strict=True))
    loglik = -0.5 * (m * _LOG_TWO_PI + log_det_spd(s) + quad)
    return new_mean, new_cov, loglik


@_equation("EQ-MEAS-FUS-030")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 4.2.3, Algorithm 4.3, pp. 102-103",
    review="equation_read",
    relation="background",
    note=(
        "Gives the additive unscented backward step using sigma-point "
        "cross-covariance."
    ),
)
@_scientific_method(
    "uncertis.unscented_rts_smoother",
    operation="measurement.fusion.fixed_interval_smoothing",
)
def unscented_rts_smoother(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> UnscentedSmoothed:
    """Run the additive unscented Kalman filter and the URTS smoother.

    Forward pass: Algorithm 3.15 of the booklet (prediction by the unscented
    transform of ``f`` plus ``Q``, update by the unscented transform of ``h``
    with ``S = P_yy + R``, ``K = P_xy S^-1``). Backward pass: Algorithm 4.3,
    started at ``m^s_T = m_T`` and ``P^s_T = P_T``, for ``k = T - 1 .. 0``.

    Args:
        transition: Map ``f`` of the state, returning the state dimension.
        observe: Map ``h`` of the state.
        process_covariance: ``Q``, positive semidefinite.
        observation_covariance: ``R``, positive definite.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.
        alpha: Sigma-point spread, positive (default 1).
        beta: Prior-knowledge parameter (default 2).
        kappa: Secondary scaling (default 0).

    Returns:
        Filtered, predicted and smoothed moments, the smoother gains and the
        unscented log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, or a
            covariance loses positive (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-030].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithms 3.15 (pp. 57-58) and 4.3
        (p. 102)].

    """
    m0 = _vector(initial_mean, "initial_mean")
    p0 = _matrix(initial_covariance, "initial_covariance")
    q = _matrix(process_covariance, "process_covariance")
    r = _matrix(observation_covariance, "observation_covariance")
    n = len(m0)
    if len(p0) != n or len(p0[0]) != n or len(q) != n or len(q[0]) != n:
        raise ValueError("initial_covariance and process_covariance must be n x n")
    data = tuple(observations)
    if not data:
        raise ValueError("observations must be non-empty")
    lam, mean_w, cov_w = unscented_weights(n, alpha=alpha, beta=beta, kappa=kappa)
    f_means: list[Vector] = [m0]
    f_covs: list[Matrix] = [p0]
    p_means: list[Vector] = []
    p_covs: list[Matrix] = []
    total = 0.0
    for obs in data:
        pm, pc, _ = _predict(transition, f_means[-1], f_covs[-1], q, lam, mean_w, cov_w)
        pc = _symmetric(pc)
        p_means.append(pm)
        p_covs.append(pc)
        if obs is None:
            f_means.append(pm)
            f_covs.append(pc)
        else:
            mk, pk, term = _update(
                observe, pm, pc, r, _vector(obs, "observation"), lam, mean_w, cov_w
            )
            f_means.append(mk)
            f_covs.append(pk)
            total += term
    steps = len(data)
    s_means: list[Vector] = [f_means[steps]]
    s_covs: list[Matrix] = [f_covs[steps]]
    gains: list[Matrix] = []
    for k in range(steps - 1, -1, -1):
        mean_k, cov_k = f_means[k], f_covs[k]
        pm, pc, cross = _predict(transition, mean_k, cov_k, q, lam, mean_w, cov_w)
        pc = _symmetric(pc)
        gain = _right_divide(cross, pc)
        shift = tuple(a - b for a, b in zip(s_means[0], pm, strict=True))
        mean_s = tuple(
            mean_k[i] + math.fsum(gain[i][j] * shift[j] for j in range(n))
            for i in range(n)
        )
        diff = tuple(
            tuple(s_covs[0][i][j] - pc[i][j] for j in range(n)) for i in range(n)
        )
        gd = tuple(
            tuple(
                math.fsum(gain[i][a] * diff[a][b] for a in range(n)) for b in range(n)
            )
            for i in range(n)
        )
        cov_s = _symmetric(
            tuple(
                tuple(
                    cov_k[i][j] + math.fsum(gd[i][a] * gain[j][a] for a in range(n))
                    for j in range(n)
                )
                for i in range(n)
            )
        )
        s_means.insert(0, mean_s)
        s_covs.insert(0, cov_s)
        gains.insert(0, gain)
    return UnscentedSmoothed(
        tuple(f_means),
        tuple(f_covs),
        tuple(p_means),
        tuple(p_covs),
        tuple(s_means),
        tuple(s_covs),
        tuple(gains),
        total,
    )
