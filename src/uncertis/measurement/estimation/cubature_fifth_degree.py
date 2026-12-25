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
    _forward,
    _smoothed,
    _validate,
)
from uncertis.measurement.estimation.unscented_smoother import (
    _matrix,
)
from uncertis.numerics.linalg import cholesky_semidefinite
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
def _nodes(mean: Vector, covariance: Matrix) -> tuple[list[Vector], Vector]:
    """Return the points and weights of the rule of degree five.

    References:
        [EQ-MEAS-FUS-053]. The rule is placed at a mean and a covariance.

    """
    rule = fifth_degree_rule(len(mean))
    return _points(mean, covariance, rule), rule.weights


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
    return _forward(transition, observe, model, _nodes)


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
    return _smoothed(transition, observe, model, _nodes)
