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

from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation.cubature_seventh_degree import (
    _place,
    seventh_degree_rule,
)
from uncertis.measurement.estimation.cubature_smoother import (
    CubatureFiltered,
    CubatureSmoothed,
    _forward,
    _smoothed,
    _validate,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "cubature7_kalman_filter",
    "cubature7_rts_smoother",
]


@_equation("EQ-MEAS-FUS-100")
def _nodes(mean: Vector, covariance: Matrix) -> tuple[list[Vector], Vector]:
    """Return the points and weights of the rule of degree seven.

    References:
        [EQ-MEAS-FUS-100]. The rule is placed at a mean and a covariance.

    """
    rule = seventh_degree_rule(len(mean))
    return _place(mean, covariance, rule), rule.weights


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
    return _forward(transition, observe, model, _nodes)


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
    return _smoothed(transition, observe, model, _nodes)
