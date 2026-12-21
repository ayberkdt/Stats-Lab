"""Builders of cross-reading error covariance: distance decay and AR(1) in index.

:func:`uncertis.measurement.estimation.fusion_correlated.common_mode_covariance` models
errors that share one systematic offset per sensor. Two other structures are
common when the readings come from points of a line, a plane or a time axis:

* an exponential distance-decay structure, ``rho_ik = exp(-d_ik / ell)`` with
  ``d_ik`` the Euclidean distance between the positions of readings ``i`` and
  ``k`` [EQ-MEAS-FUS-062];
* an autoregressive structure in the reading index,
  ``rho_ik = phi^|i - k|`` [EQ-MEAS-FUS-063].

Both return the joint covariance ``Sigma = D C D + diag(v)`` of ``N``
readings, with ``D = diag(sigma_i)`` the standard deviations, ``C`` the
correlation matrix and ``v_i >= 0`` an optional independent variance (a
nugget). The matrix is in the stacking order of
:func:`uncertis.measurement.estimation.fusion_correlated.correlated_gls_fusion`, which
takes it directly. Positive definiteness is checked by a Cholesky
factorization and a matrix that fails is refused, not repaired.

Both structures are derived here. The statement that the exponential kernel is
positive semidefinite for points of any Euclidean space (positive definite for
distinct points) is a classical fact that was not read for this module; the
code relies only on the Cholesky check, and the tests verify the matrix by an
independent route (the Markov recursion for points on a line).

References:
    [EQ-MEAS-FUS-062], [EQ-MEAS-FUS-063], [EQ-MEAS-FUS-043],
    [EQ-MEAS-FUS-044].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.numerics.linalg import cholesky
from uncertis.numerics.linalg.dense import Matrix

__all__ = [
    "ar1_correlation",
    "ar1_index_covariance",
    "exponential_correlation",
    "exponential_decay_covariance",
]


@_equation("EQ-MEAS-FUS-062")
def _point(value: float | Sequence[float]) -> tuple[float, ...]:
    """Return a position as a finite tuple of coordinates.

    Args:
        value: A number or a sequence of numbers.

    Returns:
        The coordinates.

    Raises:
        ValueError: If a coordinate is not finite or the sequence is empty.

    References:
        [EQ-MEAS-FUS-062]. No mathematical equation is evaluated.

    """
    coords = (
        (float(value),)
        if isinstance(value, (int, float))
        else tuple(float(v) for v in value)
    )
    if not coords or any(not math.isfinite(v) for v in coords):
        raise ValueError("positions must be finite and non-empty")
    return coords


@_equation("EQ-MEAS-FUS-062")
@_scientific_method(
    "uncertis.exponential_correlation",
    operation="measurement.inference.correlation_matrix",
)
def exponential_correlation(
    positions: Sequence[float | Sequence[float]], length_scale: float
) -> Matrix:
    """Return the exponential distance-decay correlation matrix.

    ``C_ik = exp(-||x_i - x_k|| / ell)``, with ones on the diagonal.

    Args:
        positions: One position per reading, a number or a coordinate
            sequence; all of one length.
        length_scale: Decay length ``ell > 0`` in the units of the positions.

    Returns:
        The ``N x N`` symmetric matrix.

    Raises:
        ValueError: If the positions are empty, differ in length or are not
            finite, or ``length_scale`` is not positive and finite.

    Equation:
        [EQ-MEAS-FUS-062].

    References:
        [EQ-MEAS-FUS-062]; derived here.

    """
    pts = [_point(p) for p in positions]
    if not pts:
        raise ValueError("at least one position is required")
    if any(len(p) != len(pts[0]) for p in pts):
        raise ValueError("positions must share one dimension")
    if not (math.isfinite(length_scale) and length_scale > 0.0):
        raise ValueError("length_scale must be positive and finite")
    size = len(pts)
    rows = [[1.0] * size for _ in range(size)]
    for i in range(size):
        for k in range(i + 1, size):
            dist = math.sqrt(
                math.fsum((a - b) ** 2 for a, b in zip(pts[i], pts[k], strict=True))
            )
            rows[i][k] = rows[k][i] = math.exp(-dist / length_scale)
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-FUS-063")
@_scientific_method(
    "uncertis.ar1_correlation", operation="measurement.inference.correlation_matrix"
)
def ar1_correlation(
    size: int, phi: float, *, indices: Sequence[int] | None = None
) -> Matrix:
    """Return the AR(1) correlation matrix in the reading index.

    ``C_ik = phi^|t_i - t_k|`` with ``t_i = i`` unless ``indices`` is given.

    Args:
        size: Number of readings, at least one.
        phi: Lag-one correlation, ``-1 < phi < 1``.
        indices: Integer index ``t_i`` of each reading (readings missing from
            a regular series), ``size`` entries; default ``0 .. size - 1``.

    Returns:
        The ``N x N`` symmetric matrix.

    Raises:
        ValueError: If ``size`` is below one, ``phi`` is outside ``(-1, 1)`` or
            ``indices`` has the wrong length.

    Equation:
        [EQ-MEAS-FUS-063].

    References:
        [EQ-MEAS-FUS-063]; derived here.

    """
    if size < 1:
        raise ValueError("size must be at least one")
    if not (math.isfinite(phi) and -1.0 < phi < 1.0):
        raise ValueError("phi must lie strictly between -1 and 1")
    t = list(range(size)) if indices is None else [int(v) for v in indices]
    if len(t) != size:
        raise ValueError("indices must have one entry per reading")
    return tuple(
        tuple(1.0 if i == k else phi ** abs(t[i] - t[k]) for k in range(size))
        for i in range(size)
    )


@_equation("EQ-MEAS-FUS-062")
@_equation("EQ-MEAS-FUS-063")
def _scale(
    correlation: Matrix,
    standard_deviations: Sequence[float],
    independent_variances: Sequence[float] | None,
) -> Matrix:
    """Return ``D C D + diag(v)`` and check positive definiteness.

    Args:
        correlation: The correlation matrix ``C``.
        standard_deviations: ``sigma_i >= 0``.
        independent_variances: ``v_i >= 0`` or ``None`` for zeros.

    Returns:
        The covariance matrix.

    Raises:
        ValueError: If a length disagrees, a value is negative or not finite,
            or the matrix is not positive definite.

    Equation:
        [EQ-MEAS-FUS-062].

    References:
        [EQ-MEAS-FUS-062], [EQ-MEAS-FUS-063].

    """
    size = len(correlation)
    sigma = tuple(float(s) for s in standard_deviations)
    nugget = (
        (0.0,) * size
        if independent_variances is None
        else tuple(float(v) for v in independent_variances)
    )
    if len(sigma) != size or len(nugget) != size:
        raise ValueError("one standard deviation and one variance per reading")
    if any(not math.isfinite(s) or s < 0.0 for s in sigma):
        raise ValueError("standard_deviations must be finite and non-negative")
    if any(not math.isfinite(v) or v < 0.0 for v in nugget):
        raise ValueError("independent_variances must be finite and non-negative")
    joint = tuple(
        tuple(
            sigma[i] * sigma[k] * correlation[i][k] + (nugget[i] if i == k else 0.0)
            for k in range(size)
        )
        for i in range(size)
    )
    try:
        cholesky(joint)
    except ValueError as error:
        raise ValueError(
            "the joint covariance is not positive definite; use distinct "
            "positions or add an independent variance"
        ) from error
    return joint


@_equation("EQ-MEAS-FUS-062")
@_scientific_method(
    "uncertis.exponential_decay_covariance",
    operation="measurement.inference.correlated_error_covariance",
)
def exponential_decay_covariance(
    standard_deviations: Sequence[float],
    positions: Sequence[float | Sequence[float]],
    length_scale: float,
    *,
    independent_variances: Sequence[float] | None = None,
) -> Matrix:
    """Return the covariance of readings whose correlation decays with distance.

    ``Sigma_ik = sigma_i sigma_k exp(-||x_i - x_k|| / ell) + delta_ik v_i``.

    Args:
        standard_deviations: ``sigma_i >= 0`` of the correlated part.
        positions: One position per reading.
        length_scale: Decay length ``ell > 0``.
        independent_variances: ``v_i >= 0`` added on the diagonal.

    Returns:
        The ``N x N`` joint covariance in reading order.

    Raises:
        ValueError: If shapes disagree, a value is out of range or the matrix
            is not positive definite (for example two readings at one
            position without an independent variance).

    Equation:
        [EQ-MEAS-FUS-062].

    References:
        [EQ-MEAS-FUS-062]; derived here.

    """
    corr = exponential_correlation(positions, length_scale)
    return _scale(corr, standard_deviations, independent_variances)


@_equation("EQ-MEAS-FUS-063")
@_scientific_method(
    "uncertis.ar1_index_covariance",
    operation="measurement.inference.correlated_error_covariance",
)
def ar1_index_covariance(
    standard_deviations: Sequence[float],
    phi: float,
    *,
    indices: Sequence[int] | None = None,
    independent_variances: Sequence[float] | None = None,
) -> Matrix:
    """Return the covariance of readings with AR(1) correlation in the index.

    ``Sigma_ik = sigma_i sigma_k phi^|t_i - t_k| + delta_ik v_i``.

    Args:
        standard_deviations: ``sigma_i >= 0`` of the correlated part.
        phi: Lag-one correlation, ``-1 < phi < 1``.
        indices: Integer index of each reading; default ``0 .. N - 1``.
        independent_variances: ``v_i >= 0`` added on the diagonal.

    Returns:
        The ``N x N`` joint covariance in reading order.

    Raises:
        ValueError: If shapes disagree, a value is out of range or the matrix
            is not positive definite (two readings with one index and no
            independent variance).

    Equation:
        [EQ-MEAS-FUS-063].

    References:
        [EQ-MEAS-FUS-063]; derived here.

    """
    corr = ar1_correlation(len(standard_deviations), phi, indices=indices)
    return _scale(corr, standard_deviations, independent_variances)
