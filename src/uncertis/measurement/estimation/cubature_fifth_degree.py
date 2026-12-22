"""Fifth-degree symmetric cubature rule for Gaussian integrals and its filter.

The third-degree rule of :mod:`uncertis.measurement.estimation.cubature_smoother` is
exact for polynomials of total degree at most three. This module adds a
fully symmetric rule that is exact up to degree five, derived here by moment
matching, and the additive-noise cubature Kalman filter and Rauch-Tung-
Striebel smoother built on it [EQ-MEAS-FUS-052], [EQ-MEAS-FUS-053].

Derivation (derived here). For ``xi ~ N(0, I_n)`` the odd moments vanish and
``E xi_i^2 = 1``, ``E xi_i^4 = 3``, ``E xi_i^2 xi_j^2 = 1`` (``i != j``).
Take the centre with weight ``w_0``, the ``2n`` points ``+-r e_i`` with weight
``w_1`` and the ``2 n (n - 1)`` points ``+-s e_i +- s e_j`` (``i < j``) with
weight ``w_2``. Odd monomials integrate to zero by symmetry; the remaining
conditions of degree at most five are

* ``w_0 + 2 n w_1 + 2 n (n - 1) w_2 = 1``,
* ``2 w_1 r^2 + 4 (n - 1) w_2 s^2 = 1``,
* ``2 w_1 r^4 + 4 (n - 1) w_2 s^4 = 3``,
* ``4 w_2 s^4 = 1``.

These are four equations in five unknowns, a one-parameter family; the member
with ``r^2 = n + 2`` is used. Then ``s^2 = (n + 2) / 2``,
``w_2 = 1 / (n + 2)^2``, ``w_1 = (4 - n) / (2 (n + 2)^2)`` and
``w_0 = 2 / (n + 2)``. The number of points is ``2 n^2 + 1``. The weight
``w_1`` is zero at ``n = 4`` and negative for ``n >= 5``; negative weights
can make a computed covariance indefinite, which the filter refuses as the
third-degree one does. For ``n = 1`` the rule is the three-point
Gauss-Hermite rule. At degree six the sixth moment needs
``E xi_1^6 = 15`` and the rule gives ``(n + 2)(7 - n) / 2``, which equals 15
for no real ``n``, so the rule is never exact at degree six.

Conventions of the filter and the smoother are those of
:mod:`uncertis.measurement.estimation.cubature_smoother` (additive Gaussian noise,
``x_0 ~ N(m_0, P_0)``, the ``k``-th observation belongs to ``x_k``, ``None``
for a prediction-only step) and the results use its dataclasses. On a linear
model the rule is exact, so the moments equal those of the third-degree
filter and of the Kalman filter.

Not provided: a free choice of the family parameter. Non-additive noise is in
:mod:`uncertis.measurement.estimation.augmented_smoother`; a rule of degree seven is in
:mod:`uncertis.measurement.estimation.cubature_seventh_degree`.

References:
    [EQ-MEAS-FUS-052], [EQ-MEAS-FUS-053], [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.cubature_smoother import (
    CubatureFiltered,
    CubatureSmoothed,
    _Model,
    _validate,
)
from uncertis.measurement.estimation.unscented_smoother import (
    _LOG_TWO_PI,
    _matrix,
    _moments,
    _right_divide,
    _symmetric,
)
from uncertis.numerics.linalg import cholesky_semidefinite, log_det_spd, solve_spd
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "FifthDegreeRule",
    "cubature5_expectation",
    "cubature5_kalman_filter",
    "cubature5_rts_smoother",
    "fifth_degree_rule",
]


@dataclass(frozen=True)
class FifthDegreeRule:
    """Unit points and weights of the fifth-degree rule for ``N(0, I_n)``.

    Attributes:
        points: The ``2 n^2 + 1`` points: the centre, ``+-r e_i`` and
            ``+-s e_i +- s e_j`` for ``i < j``.
        weights: Their weights, summing to one.

    References:
        [EQ-MEAS-FUS-052].

    """

    points: tuple[Vector, ...]
    weights: Vector


@_equation("EQ-MEAS-FUS-052")
@_scientific_method(
    "uncertis.fifth_degree_rule",
    operation="measurement.estimation.gaussian_cubature_rule",
)
def fifth_degree_rule(dimension: int) -> FifthDegreeRule:
    """Return the fifth-degree rule for the standard normal in ``n`` dimensions.

    Args:
        dimension: ``n``, at least one.

    Returns:
        Points ``0``, ``+-sqrt(n + 2) e_i`` and
        ``+-sqrt((n + 2) / 2) (e_i +- e_j)`` with the weights ``2 / (n + 2)``,
        ``(4 - n) / (2 (n + 2)^2)`` and ``1 / (n + 2)^2``.

    Raises:
        ValueError: If ``dimension`` is below one.

    Equation:
        [EQ-MEAS-FUS-052].

    References:
        [EQ-MEAS-FUS-052]; derived here by moment matching (module docstring).

    """
    if dimension < 1:
        raise ValueError("dimension must be at least one")
    n = dimension
    r = math.sqrt(n + 2.0)
    s = math.sqrt((n + 2.0) / 2.0)
    w0 = 2.0 / (n + 2.0)
    w1 = (4.0 - n) / (2.0 * (n + 2.0) ** 2)
    w2 = 1.0 / (n + 2.0) ** 2
    zero = (0.0,) * n
    points: list[Vector] = [zero]
    weights: list[float] = [w0]
    for sign in (1.0, -1.0):
        for i in range(n):
            points.append(tuple(sign * r if j == i else 0.0 for j in range(n)))
            weights.append(w1)
    for i in range(n):
        for j in range(i + 1, n):
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    p = [0.0] * n
                    p[i] = si * s
                    p[j] = sj * s
                    points.append(tuple(p))
                    weights.append(w2)
    return FifthDegreeRule(tuple(points), tuple(weights))


@_equation("EQ-MEAS-FUS-052")
def _points(mean: Vector, covariance: Matrix, rule: FifthDegreeRule) -> list[Vector]:
    """Return the points ``m + sqrt(P) xi`` of the rule.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        rule: The unit rule of the same dimension.

    Returns:
        The transformed points; the square root is the lower Cholesky factor.

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [EQ-MEAS-FUS-052].

    """
    factor = cholesky_semidefinite(covariance)
    n = len(mean)
    return [
        tuple(
            mean[i] + math.fsum(factor[i][j] * xi[j] for j in range(n))
            for i in range(n)
        )
        for xi in rule.points
    ]


@_equation("EQ-MEAS-FUS-052")
@_scientific_method(
    "uncertis.cubature5_expectation", operation="uq.propagation.gaussian_expectation"
)
def cubature5_expectation(
    g: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> Vector:
    """Approximate ``E[g(x)]`` for ``x ~ N(mean, covariance)`` to degree five.

    Args:
        g: Vector-valued function of the state.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.

    Returns:
        ``sum_i w_i g(m + sqrt(P) xi_i)``, exact for every polynomial of
        degree at most five.

    Raises:
        ValueError: If shapes disagree or ``P`` is not positive semidefinite.

    Equation:
        [EQ-MEAS-FUS-052].

    References:
        [EQ-MEAS-FUS-052]; derived here (module docstring).

    """
    m = _vector(mean, "mean")
    p = _matrix(covariance, "covariance")
    if len(p) != len(m) or len(p[0]) != len(m):
        raise ValueError("covariance must be n x n")
    rule = fifth_degree_rule(len(m))
    images = [_vector(g(x), "g(x)") for x in _points(m, p, rule)]
    width = len(images[0])
    if any(len(v) != width for v in images):
        raise ValueError("g must return vectors of one length")
    return tuple(
        math.fsum(w * v[j] for w, v in zip(rule.weights, images, strict=True))
        for j in range(width)
    )


@_equation("EQ-MEAS-FUS-053")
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
) -> tuple[Vector, Matrix, Matrix]:
    """Fifth-degree prediction through ``f`` with additive noise ``Q``.

    Args:
        f: Transition map.
        mean: Filtered mean.
        covariance: Filtered covariance.
        q: Process covariance.

    Returns:
        ``(m^-, P^-, D)`` with the cross-covariance ``D``.

    Raises:
        ValueError: If a shape disagrees or the covariance is not positive
            semidefinite.

    References:
        [EQ-MEAS-FUS-053]; [REF-SARKKA-2012-BOOKLET, Equations (3.192)-(3.195)
        and (4.40)-(4.42)] with the weights of the fifth-degree rule.

    """
    n = len(mean)
    rule = fifth_degree_rule(n)
    points = _points(mean, covariance, rule)
    images = [_vector(f(p), "f(x)") for p in points]
    if len(images[0]) != n:
        raise ValueError("f must return a vector of the state dimension")
    mu, spread, cross = _moments(points, images, mean, rule.weights, rule.weights)
    pred = tuple(tuple(spread[i][j] + q[i][j] for j in range(n)) for i in range(n))
    return mu, pred, cross


@_equation("EQ-MEAS-FUS-053")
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
) -> tuple[Vector, Matrix, float]:
    """Fifth-degree measurement update with additive noise ``R``.

    Args:
        h: Observation map.
        mean: Predicted mean.
        covariance: Predicted covariance.
        r: Observation covariance.
        y: Observation.

    Returns:
        ``(m, P, log N(y; mu, S))``.

    Raises:
        ValueError: If shapes disagree or ``S`` is not positive definite.

    References:
        [EQ-MEAS-FUS-053]; [REF-SARKKA-2012-BOOKLET, Equations (3.196)-(3.199)]
        with the weights of the fifth-degree rule.

    """
    n = len(mean)
    rule = fifth_degree_rule(n)
    points = _points(mean, covariance, rule)
    images = [_vector(h(p), "h(x)") for p in points]
    m = len(images[0])
    if m != len(y) or len(r) != m:
        raise ValueError("h, R and the observation must share one dimension")
    mu, spread, cross = _moments(points, images, mean, rule.weights, rule.weights)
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


@_equation("EQ-MEAS-FUS-053")
@_source("REF-SARKKA-2012-BOOKLET", where="Algorithm 3.27", relation="background")
def _forward(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    model: _Model,
) -> CubatureFiltered:
    """Run the filter over all observations with the fifth-degree rule.

    Args:
        transition: Map ``f``.
        observe: Map ``h``.
        model: The validated model.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If a covariance loses positive (semi)definiteness.

    References:
        [EQ-MEAS-FUS-053]; [REF-SARKKA-2012-BOOKLET, Algorithm 3.27].

    """
    f_means: list[Vector] = [model.m0]
    f_covs: list[Matrix] = [model.p0]
    p_means: list[Vector] = []
    p_covs: list[Matrix] = []
    total = 0.0
    for obs in model.data:
        pm, pc, _ = _predict(transition, f_means[-1], f_covs[-1], model.q)
        pc = _symmetric(pc)
        p_means.append(pm)
        p_covs.append(pc)
        if obs is None:
            f_means.append(pm)
            f_covs.append(pc)
        else:
            mk, pk, term = _update(observe, pm, pc, model.r, _vector(obs, "obs"))
            f_means.append(mk)
            f_covs.append(pk)
            total += term
    return CubatureFiltered(
        tuple(f_means), tuple(f_covs), tuple(p_means), tuple(p_covs), total
    )


@_equation("EQ-MEAS-FUS-053")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.2, Algorithm 3.21; Section 3.3.5, p. 77",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the additive filtering recurrence and mentions higher-order "
        "cubature. It does not provide this fifth-degree point rule."
    ),
)
@_scientific_method(
    "uncertis.cubature5_kalman_filter",
    operation="measurement.estimation.state_filtering",
)
def cubature5_kalman_filter(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureFiltered:
    """Run the additive cubature Kalman filter with the fifth-degree rule.

    The recursion is that of
    :func:`uncertis.measurement.estimation.cubature_smoother.cubature_kalman_filter`
    with the points and weights of :func:`fifth_degree_rule`.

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
        [EQ-MEAS-FUS-053].

    References:
        [REF-SARKKA-2012-BOOKLET, Section 3.3.2, Algorithm 3.21; Section 3.3.5, p. 77;
        Algorithm 3.27, pp. 77-78] with the fifth-degree rule.

    """
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
    )
    return _forward(transition, observe, model)


@_equation("EQ-MEAS-FUS-053")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 4.3.1, Algorithm 4.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the additive Gaussian smoothing recurrence. This fifth-degree "
        "rule is separately sourced."
    ),
)
@_scientific_method(
    "uncertis.cubature5_rts_smoother",
    operation="measurement.estimation.state_smoothing",
)
def cubature5_rts_smoother(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureSmoothed:
    """Run the filter and the Rauch-Tung-Striebel pass with the fifth-degree rule.

    The backward pass is that of
    :func:`uncertis.measurement.estimation.cubature_smoother.cubature_rts_smoother`
    with the fifth-degree points and weights.

    Args:
        transition: Map ``f`` of the state, returning the state dimension.
        observe: Map ``h`` of the state.
        process_covariance: ``Q``, positive semidefinite.
        observation_covariance: ``R``, positive definite.
        initial_mean: ``m_0``.
        initial_covariance: ``P_0``, positive semidefinite.
        observations: ``y_1 .. y_T``; ``None`` for a step without one.

    Returns:
        Filtered, predicted and smoothed moments, the gains and the
        log-likelihood.

    Raises:
        ValueError: If shapes disagree, ``observations`` is empty, or a
            covariance loses positive (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-053].

    References:
        [REF-SARKKA-2012-BOOKLET, Section 4.3.1, Algorithm 4.5; Algorithm 3.27 (pp.
        77-78) and Algorithm 4.8, Equations (4.40)-(4.43), pp. 106-107] with the
        fifth-degree rule.

    """
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
    )
    forward = _forward(transition, observe, model)
    n = len(model.m0)
    steps = len(model.data)
    s_means: list[Vector] = [forward.filtered_means[steps]]
    s_covs: list[Matrix] = [forward.filtered_covariances[steps]]
    gains: list[Matrix] = []
    for k in range(steps - 1, -1, -1):
        mean_k, cov_k = forward.filtered_means[k], forward.filtered_covariances[k]
        pm, pc, cross = _predict(transition, mean_k, cov_k, model.q)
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
