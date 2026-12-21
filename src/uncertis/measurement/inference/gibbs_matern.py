"""A Matern correlation with an input-dependent length scale (Gibbs type).

:mod:`uncertis.measurement.inference.nonstationary_correlation` has the Gibbs form of
the squared-exponential correlation. This module gives the same construction for the
Matern family of smoothness ``nu = 1/2, 3/2, 5/2``: with the length ``l_d(x)`` of each
coordinate,

``C_ik = prod_d sqrt(2 l_d(x_i) l_d(x_k) / (l_d(x_i)^2 + l_d(x_k)^2))
rho_nu(r_ik)``, ``r_ik^2 = sum_d 2 (x_id - x_kd)^2 / (l_d(x_i)^2 + l_d(x_k)^2)``,

with ``rho_(1/2)(r) = exp(-r)``, ``rho_(3/2)(r) = (1 + sqrt(3) r) exp(-sqrt(3)
r)`` and ``rho_(5/2)(r) = (1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)``
[EQ-MEAS-FUS-112]. For a constant length ``ell`` every prefactor is one and
``r = ||x_i - x_k|| / ell``, the stationary Matern correlation of
:class:`uncertis.stats.processes.CovarianceKernel` (and, for ``nu = 1/2``, of
:func:`uncertis.measurement.inference.correlation_builders.exponential_correlation`).

The construction (a stationary correlation of the squared distance
``Q_ik = 2 sum_d (x_id - x_kd)^2 / (l_d(x_i)^2 + l_d(x_k)^2)`` multiplied by the
prefactor) is the one of Gibbs and of Paciorek and Schervish for a family of
kernels that are positive definite in every dimension. It is classical and
was not read for this module. It is not relied on: the covariance builder
checks positive definiteness by a Cholesky factorization like the other
builders, and the tests check positive semidefiniteness by the smallest
eigenvalue of dense matrices on random inputs.

Not provided: a length scale that is itself random, other smoothness values
and a fitted length function.

References:
    [EQ-MEAS-FUS-112], [EQ-MEAS-FUS-092], [EQ-PROC-KER-002],
    [EQ-PROC-KER-003], [EQ-PROC-KER-004].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.inference.correlation_builders import _scale
from uncertis.measurement.inference.nonstationary_correlation import _positions, _scales
from uncertis.numerics.linalg.dense import Matrix

__all__ = [
    "gibbs_matern_correlation",
    "gibbs_matern_covariance",
]

_SMOOTHNESS_VALUES: tuple[float, ...] = (0.5, 1.5, 2.5)


@_equation("EQ-MEAS-FUS-112")
@_equation("EQ-PROC-KER-002")
@_equation("EQ-PROC-KER-003")
@_equation("EQ-PROC-KER-004")
def _profile(smoothness: float, r: float) -> float:
    """Return the Matern correlation of a scaled distance.

    Args:
        smoothness: ``nu`` in ``0.5, 1.5, 2.5``.
        r: Non-negative scaled distance.

    Returns:
        ``rho_nu(r)``.

    References:
        [EQ-MEAS-FUS-112], [EQ-PROC-KER-002], [EQ-PROC-KER-003],
        [EQ-PROC-KER-004].

    """
    if smoothness == 0.5:
        return math.exp(-r)
    if smoothness == 1.5:
        a = math.sqrt(3.0) * r
        return (1.0 + a) * math.exp(-a)
    a = math.sqrt(5.0) * r
    return (1.0 + a + a * a / 3.0) * math.exp(-a)


@_equation("EQ-MEAS-FUS-112")
def _check_smoothness(smoothness: float) -> float:
    """Return the smoothness if it is one of the supported values.

    Args:
        smoothness: Candidate ``nu``.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not 0.5, 1.5 or 2.5.

    References:
        [EQ-MEAS-FUS-112]. No mathematical equation is evaluated.

    """
    if isinstance(smoothness, bool) or smoothness not in _SMOOTHNESS_VALUES:
        raise ValueError(f"smoothness must be one of {_SMOOTHNESS_VALUES}")
    return float(smoothness)


@_equation("EQ-MEAS-FUS-112")
@_scientific_method(
    "uncertis.gibbs_matern_correlation",
    operation="measurement.inference.correlation_matrix",
)
def gibbs_matern_correlation(
    positions: Sequence[float | Sequence[float]],
    length_scale: Callable[[tuple[float, ...]], float | Sequence[float]],
    smoothness: float = 1.5,
) -> Matrix:
    """Return the Matern correlation with a varying length scale.

    Args:
        positions: One position per reading, a number or a coordinate
            sequence; all of one length.
        length_scale: Map from a position (a tuple) to a positive length, or
            to one positive length per coordinate.
        smoothness: ``nu`` of the Matern family: 0.5, 1.5 or 2.5.

    Returns:
        The ``N x N`` symmetric matrix with a unit diagonal.

    Raises:
        ValueError: If the smoothness is not supported, the positions are
            empty, differ in length or are not finite, or a length is not
            positive and finite.

    Equation:
        [EQ-MEAS-FUS-112].

    References:
        [EQ-MEAS-FUS-112]; classical Gibbs and Paciorek-Schervish
        construction, not read.

    """
    nu = _check_smoothness(smoothness)
    pts = _positions(positions)
    lengths = _scales(pts, length_scale)
    size = len(pts)
    rows = [[1.0] * size for _ in range(size)]
    for i in range(size):
        for k in range(i + 1, size):
            log_prefactor = 0.0
            squared = 0.0
            for d, (xi, xk) in enumerate(zip(pts[i], pts[k], strict=True)):
                li, lk = lengths[i][d], lengths[k][d]
                total = li * li + lk * lk
                log_prefactor += 0.5 * math.log(2.0 * li * lk / total)
                squared += 2.0 * (xi - xk) ** 2 / total
            rows[i][k] = rows[k][i] = math.exp(log_prefactor) * _profile(
                nu, math.sqrt(squared)
            )
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-FUS-062")
@_equation("EQ-MEAS-FUS-112")
@_scientific_method(
    "uncertis.gibbs_matern_covariance",
    operation="measurement.inference.correlated_error_covariance",
)
def gibbs_matern_covariance(
    standard_deviations: Sequence[float],
    positions: Sequence[float | Sequence[float]],
    length_scale: Callable[[tuple[float, ...]], float | Sequence[float]],
    smoothness: float = 1.5,
    *,
    independent_variances: Sequence[float] | None = None,
) -> Matrix:
    """Return the covariance of readings with the Gibbs-Matern correlation.

    ``Sigma_ik = sigma_i sigma_k C_ik + delta_ik v_i`` with ``C`` from
    :func:`gibbs_matern_correlation`.

    Args:
        standard_deviations: ``sigma_i >= 0`` of the correlated part.
        positions: One position per reading.
        length_scale: Map from a position to a positive length or to one
            length per coordinate.
        smoothness: ``nu``: 0.5, 1.5 or 2.5.
        independent_variances: ``v_i >= 0`` added on the diagonal.

    Returns:
        The ``N x N`` joint covariance in reading order.

    Raises:
        ValueError: If shapes disagree, a value is out of range or the matrix
            is not positive definite.

    Equation:
        [EQ-MEAS-FUS-112].

    References:
        [EQ-MEAS-FUS-112]; [EQ-MEAS-FUS-062] for the scaling and the check.

    """
    corr = gibbs_matern_correlation(positions, length_scale, smoothness)
    return _scale(corr, standard_deviations, independent_variances)
