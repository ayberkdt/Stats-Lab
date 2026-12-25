"""Cubature Kalman filter and cubature Rauch-Tung-Striebel smoother.

The third-order spherical cubature rule approximates a Gaussian expectation by
``2n`` equally weighted points ``m + sqrt(P) xi^(i)`` with the unit points
``+-sqrt(n) e_i`` [EQ-MEAS-FUS-040]. Applied to the additive-noise Gaussian
filter it gives the cubature Kalman filter (CKF) and, applied to the additive
Gaussian smoother, the cubature Rauch-Tung-Striebel (CRTS) smoother, for the
time-invariant model ``x_k = f(x_(k-1)) + q_k``, ``y_k = h(x_k) + r_k`` with
``q_k ~ N(0, Q)`` and ``r_k ~ N(0, R)`` [EQ-MEAS-FUS-041].

The filter is coded as Algorithm 3.27 and the smoother as Algorithm 4.8 of the
course booklet of Sarkka (2012). The structure, the conventions and the
helpers of :mod:`uncertis.measurement.estimation.unscented_smoother` are reused: the
state before the first prediction is ``x_0 ~ N(m_0, P_0)``, the ``k``-th
observation belongs to ``x_k``, a run of ``T`` observations has the states
``x_0 .. x_T``, and an observation may be ``None`` (prediction only).

The rule has no centre point. It is the unscented transform with
``alpha = 1``, ``beta = 0`` and ``kappa = 0``, whose centre weight is zero
(the booklet says so after Equation (3.187)); the tests use that identity as
an independent route.

Not provided: time-dependent maps and a repair of an indefinite covariance
(it is refused). Non-additive noise (Algorithm 4.9 of the booklet) is in
:mod:`uncertis.measurement.estimation.augmented_smoother`, and higher-order cubature
rules are in :mod:`uncertis.measurement.estimation.cubature_fifth_degree` and
:mod:`uncertis.measurement.estimation.cubature_seventh_filter`.

References:
    [EQ-MEAS-FUS-040], [EQ-MEAS-FUS-041], [REF-SARKKA-2012-BOOKLET],
    [REF-RAUCH-TUNG-STRIEBEL-1965].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.unscented_smoother import (
    _LOG_TWO_PI,
    _matrix,
    _moments,
    _right_divide,
    _symmetric,
)
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    log_det_spd,
    solve_spd,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

#: Points and weights of a rule for a normal law with a mean and a covariance.
Nodes = Callable[[Vector, Matrix], tuple[list[Vector], Vector]]

__all__ = [
    "CubatureFiltered",
    "CubatureSmoothed",
    "cubature_expectation",
    "cubature_kalman_filter",
    "cubature_rts_smoother",
    "cubature_unit_points",
]


@dataclass(frozen=True)
class CubatureFiltered:
    """Filtered and predicted Gaussian moments of one cubature filter run.

    Attributes:
        filtered_means: ``m_k`` for ``k = 0 .. T``; index 0 is the prior.
        filtered_covariances: ``P_k`` for ``k = 0 .. T``.
        predicted_means: ``m_k^-`` for ``k = 1 .. T``.
        predicted_covariances: ``P_k^-`` for ``k = 1 .. T``.
        log_likelihood: Sum of ``log N(y_k; mu_k, S_k)`` over the steps with
            an observation, the cubature approximation of ``log p(y_1:T)``.

    References:
        [EQ-MEAS-FUS-041].

    """

    filtered_means: tuple[Vector, ...]
    filtered_covariances: tuple[Matrix, ...]
    predicted_means: tuple[Vector, ...]
    predicted_covariances: tuple[Matrix, ...]
    log_likelihood: float


@dataclass(frozen=True)
class CubatureSmoothed:
    """Filtered, predicted and smoothed Gaussian moments of one run.

    Attributes:
        filtered_means: ``m_k`` for ``k = 0 .. T``; index 0 is the prior.
        filtered_covariances: ``P_k`` for ``k = 0 .. T``.
        predicted_means: ``m_k^-`` for ``k = 1 .. T``.
        predicted_covariances: ``P_k^-`` for ``k = 1 .. T``.
        smoothed_means: ``m_k^s`` for ``k = 0 .. T``.
        smoothed_covariances: ``P_k^s`` for ``k = 0 .. T``.
        gains: Smoother gains ``G_k`` for ``k = 0 .. T - 1``.
        log_likelihood: Cubature approximation of ``log p(y_1:T)``.

    References:
        [EQ-MEAS-FUS-041].

    """

    filtered_means: tuple[Vector, ...]
    filtered_covariances: tuple[Matrix, ...]
    predicted_means: tuple[Vector, ...]
    predicted_covariances: tuple[Matrix, ...]
    smoothed_means: tuple[Vector, ...]
    smoothed_covariances: tuple[Matrix, ...]
    gains: tuple[Matrix, ...]
    log_likelihood: float


@_equation("EQ-MEAS-FUS-040")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Sections 3.3.5-3.3.6, Eqs. (3.186), (3.193), pp. 76-77",
    review="equation_read",
    relation="background",
    note=(
        "Gives the symmetric axial coordinates with factor square root of the "
        "state dimension."
    ),
)
@_scientific_method(
    "uncertis.cubature_unit_points",
    operation="measurement.estimation.third_degree_cubature_points",
)
def cubature_unit_points(dimension: int) -> tuple[Vector, ...]:
    """Return the ``2n`` unit cubature points ``+-sqrt(n) e_i``.

    Args:
        dimension: State dimension ``n``, at least one.

    Returns:
        The points ``xi^(1) .. xi^(2n)``: ``sqrt(n) e_i`` for ``i = 1 .. n``
        and ``-sqrt(n) e_(i-n)`` for ``i = n + 1 .. 2n``.

    Raises:
        ValueError: If ``dimension`` is below one.

    Equation:
        [EQ-MEAS-FUS-040].

    References:
        [REF-SARKKA-2012-BOOKLET, Equation (3.186), p. 76, and (3.193),
        p. 77].

    """
    if dimension < 1:
        raise ValueError("dimension must be at least one")
    c = math.sqrt(dimension)
    points: list[Vector] = []
    for sign in (1.0, -1.0):
        for i in range(dimension):
            points.append(tuple(sign * c if j == i else 0.0 for j in range(dimension)))
    return tuple(points)


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.187), (3.192) and (4.40)",
    relation="background",
)
def _cubature_points(mean: Vector, covariance: Matrix) -> list[Vector]:
    """Return the ``2n`` points ``m + sqrt(P) xi^(i)``.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.

    Returns:
        The points; the matrix square root is the lower Cholesky factor.

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.187), (3.192) and (4.40)].

    """
    n = len(mean)
    columns = transpose(cholesky_semidefinite(covariance))
    spread = math.sqrt(n)
    points: list[Vector] = []
    for sign in (1.0, -1.0):
        for column in columns:
            points.append(
                tuple(c + sign * spread * v for c, v in zip(mean, column, strict=True))
            )
    return points


@_equation("EQ-MEAS-FUS-040")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.5, Algorithm 3.26, Eqs. (3.185)-(3.187)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the third-degree spherical cubature expectation with equal "
        "weights and a covariance square root."
    ),
)
@_scientific_method(
    "uncertis.cubature_expectation",
    operation="measurement.estimation.gaussian_expectation",
)
def cubature_expectation(
    g: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> Vector:
    """Approximate ``E[g(x)]`` for ``x ~ N(mean, covariance)`` by cubature.

    ``E[g(x)] ~ (1 / 2n) sum_i g(m + sqrt(P) xi^(i))``, exact for every
    polynomial of degree at most three.

    Args:
        g: Vector-valued function of the state.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.

    Returns:
        The approximate expectation, one value per component of ``g``.

    Raises:
        ValueError: If shapes disagree or ``P`` is not positive semidefinite.

    Equation:
        [EQ-MEAS-FUS-040].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.26, Equation (3.187), p. 76].

    """
    m = _vector(mean, "mean")
    p = _matrix(covariance, "covariance")
    if len(p) != len(m) or len(p[0]) != len(m):
        raise ValueError("covariance must be n x n")
    points = _cubature_points(m, p)
    images = [_vector(g(x), "g(x)") for x in points]
    width = len(images[0])
    if any(len(v) != width for v in images):
        raise ValueError("g must return vectors of one length")
    return tuple(math.fsum(v[j] for v in images) / (2.0 * len(m)) for j in range(width))


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equation (3.184), p. 75",
    relation="background",
)
def _weights(dimension: int) -> Vector:
    """Return the ``2n`` equal weights ``1 / (2n)``.

    Args:
        dimension: State dimension ``n``.

    Returns:
        The weight vector.

    References:
        [REF-SARKKA-2012-BOOKLET, Equation (3.184), p. 75].

    """
    return (1.0 / (2.0 * dimension),) * (2 * dimension)


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equation (3.184), p. 75",
    relation="background",
)
def _third_degree(mean: Vector, covariance: Matrix) -> tuple[list[Vector], Vector]:
    """Return the ``2n`` points and weights of the rule of degree three.

    References:
        [REF-SARKKA-2012-BOOKLET, Equation (3.184), p. 75].

    """
    return _cubature_points(mean, covariance), _weights(len(mean))


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.192)-(3.195) and (4.40)-(4.42)",
    relation="background",
)
def _predict(
    f: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    q: Matrix,
    nodes: Nodes,
) -> tuple[Vector, Matrix, Matrix]:
    """Cubature prediction through ``f`` with additive noise ``Q``.

    Args:
        f: Transition map.
        mean: Filtered mean ``m_k``.
        covariance: Filtered covariance ``P_k``.
        q: Process covariance.
        nodes: Points and weights of the rule for ``N(m, P)``.

    Returns:
        ``(m^-_(k+1), P^-_(k+1), D_(k+1))``.

    Raises:
        ValueError: If a shape disagrees or the covariance is not positive
            semidefinite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.192)-(3.195) and (4.40)-(4.42)].

    """
    n = len(mean)
    points, w = nodes(mean, covariance)
    images = [_vector(f(p), "f(x)") for p in points]
    if len(images[0]) != n:
        raise ValueError("f must return a vector of the state dimension")
    mu, spread, cross = _moments(points, images, mean, w, w)
    pred = tuple(tuple(spread[i][j] + q[i][j] for j in range(n)) for i in range(n))
    return mu, pred, cross


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Equations (3.196)-(3.199)",
    relation="background",
)
def _update(
    h: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    r: Matrix,
    y: Vector,
    nodes: Nodes,
) -> tuple[Vector, Matrix, float]:
    """Cubature measurement update with additive noise ``R``.

    Args:
        h: Observation map.
        mean: Predicted mean ``m_k^-``.
        covariance: Predicted covariance ``P_k^-``.
        r: Observation covariance.
        y: Observation ``y_k``.
        nodes: Points and weights of the rule for ``N(m, P)``.

    Returns:
        ``(m_k, P_k, log N(y; mu, S))``.

    Raises:
        ValueError: If shapes disagree or ``S`` is not positive definite.

    References:
        [REF-SARKKA-2012-BOOKLET, Equations (3.196)-(3.199)].

    """
    n = len(mean)
    points, w = nodes(mean, covariance)
    images = [_vector(h(p), "h(x)") for p in points]
    m = len(images[0])
    if m != len(y) or len(r) != m:
        raise ValueError("h, R and the observation must share one dimension")
    mu, spread, cross = _moments(points, images, mean, w, w)
    s = tuple(tuple(spread[i][j] + r[i][j] for j in range(m)) for i in range(m))
    gain = _right_divide(cross, s)
    v = tuple(a - b for a, b in zip(y, mu, strict=True))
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


@dataclass(frozen=True)
class _Model:
    """Validated model of one run.

    Attributes:
        m0: Initial mean.
        p0: Initial covariance.
        q: Process covariance.
        r: Observation covariance.
        data: The observations, ``None`` for a step without one.

    References:
        [EQ-MEAS-FUS-041].

    """

    m0: Vector
    p0: Matrix
    q: Matrix
    r: Matrix
    data: tuple[Sequence[float] | None, ...]


@_equation("EQ-MEAS-FUS-041")
def _validate(
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> _Model:
    """Check the shapes shared by the filter and the smoother.

    Args:
        process_covariance: ``Q``.
        observation_covariance: ``R``.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``.
        observations: ``y_1 .. y_T``.

    Returns:
        The validated model.

    Raises:
        ValueError: If shapes disagree or ``observations`` is empty.

    References:
        [EQ-MEAS-FUS-041]. No mathematical equation is evaluated.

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
    return _Model(m0, p0, q, r, data)


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Algorithm 3.27, pp. 77-78",
    relation="background",
)
def _forward(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    model: _Model,
    nodes: Nodes,
) -> CubatureFiltered:
    """Run Algorithm 3.27 over all observations.

    Args:
        transition: Map ``f``.
        observe: Map ``h``.
        model: The validated model.
        nodes: Points and weights of the rule for ``N(m, P)``.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If a covariance loses positive (semi)definiteness.

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.27, pp. 77-78].

    """
    f_means: list[Vector] = [model.m0]
    f_covs: list[Matrix] = [model.p0]
    p_means: list[Vector] = []
    p_covs: list[Matrix] = []
    total = 0.0
    for obs in model.data:
        pm, pc, _ = _predict(transition, f_means[-1], f_covs[-1], model.q, nodes)
        pc = _symmetric(pc)
        p_means.append(pm)
        p_covs.append(pc)
        if obs is None:
            f_means.append(pm)
            f_covs.append(pc)
        else:
            mk, pk, term = _update(observe, pm, pc, model.r, _vector(obs, "obs"), nodes)
            f_means.append(mk)
            f_covs.append(pk)
            total += term
    return CubatureFiltered(
        tuple(f_means), tuple(f_covs), tuple(p_means), tuple(p_covs), total
    )


@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 4.3.3, Algorithm 4.8, pp. 106-107",
    relation="background",
)
def _smoothed(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    model: _Model,
    nodes: Nodes,
) -> CubatureSmoothed:
    """Run the filter and the backward recursion of Algorithm 4.8.

    Args:
        transition: Map ``f``.
        observe: Map ``h``.
        model: The validated model.
        nodes: Points and weights of the rule for ``N(m, P)``.

    Returns:
        Filtered, predicted and smoothed moments, the gains and the log-likelihood.

    Raises:
        ValueError: If a covariance loses positive (semi)definiteness.

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 4.8, Equations (4.40)-(4.43),
        pp. 106-107].

    """
    forward = _forward(transition, observe, model, nodes)
    n = len(model.m0)
    steps = len(model.data)
    s_means: list[Vector] = [forward.filtered_means[steps]]
    s_covs: list[Matrix] = [forward.filtered_covariances[steps]]
    gains: list[Matrix] = []
    for k in range(steps - 1, -1, -1):
        mean_k, cov_k = forward.filtered_means[k], forward.filtered_covariances[k]
        pm, pc, cross = _predict(transition, mean_k, cov_k, model.q, nodes)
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
    return CubatureSmoothed(
        forward.filtered_means,
        forward.filtered_covariances,
        forward.predicted_means,
        forward.predicted_covariances,
        tuple(s_means),
        tuple(s_covs),
        tuple(gains),
        forward.log_likelihood,
    )


@_equation("EQ-MEAS-FUS-041")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.6, Algorithm 3.27, pp. 77-79",
    review="equation_read",
    relation="background",
    note=(
        "Gives the additive third-degree cubature prediction and measurement "
        "update."
    ),
)
@_scientific_method(
    "uncertis.cubature_kalman_filter",
    operation="measurement.estimation.state_filtering",
)
def cubature_kalman_filter(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureFiltered:
    """Run the additive cubature Kalman filter (Algorithm 3.27).

    Prediction: the points of ``N(m_(k-1), P_(k-1))`` through ``f``, the mean
    and the covariance plus ``Q``. Update: the points of ``N(m^-_k, P^-_k)``
    through ``h``, ``mu_k``, ``S_k = P_yy + R``, ``C_k``, ``K_k = C_k S_k^-1``,
    ``m_k = m^-_k + K_k (y_k - mu_k)`` and ``P_k = P^-_k - K_k S_k K_k'``.

    Args:
        transition: Map ``f`` of the state, returning the state dimension.
        observe: Map ``h`` of the state.
        process_covariance: ``Q``, positive semidefinite.
        observation_covariance: ``R``, positive definite.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, or a
            covariance loses positive (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-041].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.27, Equations (3.192)-(3.199),
        pp. 77-78].

    """
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
    )
    return _forward(transition, observe, model, _third_degree)


@_equation("EQ-MEAS-FUS-041")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 4.3.3, Algorithm 4.8, pp. 106-107",
    review="equation_read",
    relation="background",
    note="Gives the additive third-degree cubature RTS backward recursion.",
)
@_scientific_method(
    "uncertis.cubature_rts_smoother",
    operation="measurement.estimation.cubature_rts_smoothing",
)
def cubature_rts_smoother(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureSmoothed:
    """Run the cubature Kalman filter and the CRTS smoother (Algorithm 4.8).

    The backward pass starts at ``m^s_T = m_T``, ``P^s_T = P_T`` and, for
    ``k = T - 1 .. 0``, propagates the points of ``N(m_k, P_k)`` through
    ``f`` again to form ``m^-_(k+1)``, ``P^-_(k+1)`` and the cross-covariance
    ``D_(k+1)``; then ``G_k = D_(k+1) (P^-_(k+1))^-1``,
    ``m^s_k = m_k + G_k (m^s_(k+1) - m^-_(k+1))`` and
    ``P^s_k = P_k + G_k (P^s_(k+1) - P^-_(k+1)) G_k'``.

    Args:
        transition: Map ``f`` of the state, returning the state dimension.
        observe: Map ``h`` of the state.
        process_covariance: ``Q``, positive semidefinite.
        observation_covariance: ``R``, positive definite.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.

    Returns:
        Filtered, predicted and smoothed moments, the smoother gains and the
        cubature log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, or a
            covariance loses positive (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-041].

    References:
        [REF-SARKKA-2012-BOOKLET, Algorithm 3.27 (pp. 77-78) and Algorithm
        4.8, Equations (4.40)-(4.43), pp. 106-107].

    """
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
    )
    return _smoothed(transition, observe, model, _third_degree)
