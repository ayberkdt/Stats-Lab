"""Cubature Kalman filter and Rauch-Tung-Striebel smoother on the degree-seven rule.

The additive-noise cubature filter and smoother of
:mod:`uncertis.measurement.estimation.cubature_smoother` use the third-degree rule and
those of :mod:`uncertis.measurement.estimation.cubature_fifth_degree` the fifth-degree
rule. This module runs the same recursions on the fully symmetric rule of
degree seven of :mod:`uncertis.measurement.estimation.cubature_seventh_degree`
[EQ-MEAS-FUS-090], so that the predicted moments, the measurement moments and
the smoother cross-covariance are exact for polynomial maps of the degrees
named below.

Derivation (derived here). A Gaussian filter replaces ``x ~ N(m, P)`` by the
points ``X_i = m + L xi_i`` and the weights ``w_i`` of the rule and evaluates
three moments of a map ``g``: ``mu = sum w_i g(X_i)``,
``S = sum w_i (g(X_i) - mu)(g(X_i) - mu)'`` and
``C = sum w_i (X_i - m)(g(X_i) - mu)'`` [EQ-MEAS-FUS-091]. The prediction is
``(mu, S + Q, C)`` with ``g = f``; the update uses ``g = h`` with the
innovation covariance ``S + R``, the gain ``K = C (S + R)^-1``, the filtered
mean ``m + K (y - mu)`` and covariance ``P - K (S + R) K'``, and the log
density ``N(y; mu, S + R)`` [EQ-MEAS-FUS-100]. The backward pass of the
Rauch-Tung-Striebel smoother repeats the prediction from every filtered
moment, forms ``G = C (P^-)^-1`` and sets ``m^s = m + G (m^s_next - m^-)`` and
``P^s = P + G (P^s_next - P^-) G'`` [EQ-MEAS-FUS-101]. Nothing in these
recursions depends on the rule except the points and the weights, so the
rule is exact where the moments of the map are integrals of monomials of
total degree at most seven: the mean of a map of degree at most seven, the
covariance ``S`` and the cross-covariance ``C`` of a map of degree at most
three (the covariance is an integral of a product of two components) and
the cross-covariance of a map of degree at most six. On a linear model every
moment is exact for every rule, so the filter and the smoother equal the
Kalman filter and the Rauch-Tung-Striebel smoother. In one dimension the rule
is four-point Gauss-Hermite.

The rule is available in one to six dimensions with real nodes (the pair
weight is negative from six dimensions on, and the computed covariances can
then lose positive semidefiniteness, which the Cholesky factorization of the
next step refuses as in the other filters). Conventions are those of
:mod:`uncertis.measurement.estimation.cubature_smoother`: additive Gaussian noise,
``x_0 ~ N(m_0, P_0)``, the ``k``-th observation belongs to ``x_k``, ``None``
for a prediction-only step, and the result types are its dataclasses.

Not provided: non-additive noise (see
:mod:`uncertis.measurement.estimation.augmented_smoother`), rules of degree ten or more
(a degree-nine rule is in :mod:`uncertis.measurement.estimation.cubature_ninth_degree`,
without a filter) and a free choice of the family parameter of the rule.

References:
    [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-101], [EQ-MEAS-FUS-090],
    [EQ-MEAS-FUS-091], [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.cubature_seventh_degree import (
    _place,
    seventh_degree_rule,
)
from uncertis.measurement.estimation.cubature_smoother import (
    CubatureFiltered,
    CubatureSmoothed,
    _Model,
    _validate,
)
from uncertis.measurement.estimation.unscented_smoother import (
    _LOG_TWO_PI,
    _moments,
    _right_divide,
    _symmetric,
)
from uncertis.numerics.linalg import log_det_spd, solve_spd
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "cubature7_kalman_filter",
    "cubature7_rts_smoother",
]


@_equation("EQ-MEAS-FUS-091")
@_equation("EQ-MEAS-FUS-100")
def _predict(
    f: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    q: Matrix,
) -> tuple[Vector, Matrix, Matrix]:
    """Degree-seven prediction through ``f`` with additive noise ``Q``.

    Args:
        f: Transition map.
        mean: Filtered mean.
        covariance: Filtered covariance.
        q: Process covariance.

    Returns:
        ``(m^-, P^-, C)`` with the cross-covariance ``C`` of the state and
        its image.

    Raises:
        ValueError: If a shape disagrees or the covariance is not positive
            semidefinite.

    References:
        [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-091].

    """
    n = len(mean)
    rule = seventh_degree_rule(n)
    points = _place(mean, covariance, rule)
    images = [_vector(f(p), "f(x)") for p in points]
    if len(images[0]) != n:
        raise ValueError("f must return a vector of the state dimension")
    mu, spread, cross = _moments(points, images, mean, rule.weights, rule.weights)
    pred = tuple(tuple(spread[i][j] + q[i][j] for j in range(n)) for i in range(n))
    return mu, pred, cross


@_equation("EQ-MEAS-FUS-091")
@_equation("EQ-MEAS-FUS-100")
def _update(
    h: Callable[[Vector], Sequence[float]],
    mean: Vector,
    covariance: Matrix,
    r: Matrix,
    y: Vector,
) -> tuple[Vector, Matrix, float]:
    """Degree-seven measurement update with additive noise ``R``.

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
        [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-091].

    """
    n = len(mean)
    rule = seventh_degree_rule(n)
    points = _place(mean, covariance, rule)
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


@_equation("EQ-MEAS-FUS-100")
def _forward(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    model: _Model,
) -> CubatureFiltered:
    """Run the filter over all observations with the degree-seven rule.

    Args:
        transition: Map ``f``.
        observe: Map ``h``.
        model: The validated model.

    Returns:
        Filtered and predicted moments and the log-likelihood.

    Raises:
        ValueError: If a covariance loses positive (semi)definiteness.

    References:
        [EQ-MEAS-FUS-100].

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


@_equation("EQ-MEAS-FUS-100")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 3.3.2, Algorithm 3.21",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the additive Gaussian filtering recurrence. This seventh-degree "
        "rule is separately sourced."
    ),
)
@_scientific_method(
    "uncertis.cubature7_kalman_filter",
    operation="measurement.estimation.state_filtering",
)
def cubature7_kalman_filter(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureFiltered:
    """Run the additive cubature Kalman filter with the degree-seven rule.

    The recursion is that of
    :func:`uncertis.measurement.estimation.cubature_smoother.cubature_kalman_filter`
    with the points and weights of
    :func:`uncertis.measurement.estimation.cubature_seventh_degree.seventh_degree_rule`.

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
        ValueError: If shapes disagree, ``observations`` is empty, the state
            dimension has no real rule, or a covariance loses positive
            (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-100].

    References:
        [EQ-MEAS-FUS-100]; [REF-SARKKA-2012-BOOKLET, Section 3.3.2, Algorithm 3.21;
        Algorithm 3.27, pp. 77-78] with the degree-seven rule.

    """
    model = _validate(
        process_covariance,
        observation_covariance,
        initial_mean,
        initial_covariance,
        observations,
    )
    return _forward(transition, observe, model)


@_equation("EQ-MEAS-FUS-101")
@_source(
    "REF-SARKKA-2012-BOOKLET",
    where="Section 4.3.1, Algorithm 4.5",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the additive Gaussian smoothing recurrence. This seventh-degree "
        "rule is separately sourced."
    ),
)
@_scientific_method(
    "uncertis.cubature7_rts_smoother",
    operation="measurement.estimation.cubature_rts_smoothing",
)
def cubature7_rts_smoother(
    transition: Callable[[Vector], Sequence[float]],
    observe: Callable[[Vector], Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    observation_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float] | None],
) -> CubatureSmoothed:
    """Run the filter and the Rauch-Tung-Striebel pass with the degree-seven rule.

    The backward pass is that of
    :func:`uncertis.measurement.estimation.cubature_smoother.cubature_rts_smoother`
    with the degree-seven points and weights.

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
        ValueError: If shapes disagree, ``observations`` is empty, the state
            dimension has no real rule, or a covariance loses positive
            (semi)definiteness.

    Equation:
        [EQ-MEAS-FUS-101].

    References:
        [EQ-MEAS-FUS-101]; [REF-SARKKA-2012-BOOKLET, Section 4.3.1, Algorithm 4.5;
        Algorithm 3.27 (pp. 77-78) and Algorithm 4.8, Equations (4.40)-(4.43), pp.
        106-107] with the degree-seven rule.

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
