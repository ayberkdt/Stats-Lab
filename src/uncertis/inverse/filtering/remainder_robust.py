"""Measurement updates that stay valid when the measurement is nonlinear.

An extended Kalman filter replaces ``h(x)`` by its linear part. The neglected
remainder ``r`` depends on the state error, so it is neither independent nor
zero-mean, and treating it as noise can leave the filter with a variance far
below its true error. This module uses one number about ``r``, a bound ``b``
on its mean square, and allows any dependence on the state error.

For a scalar measurement whose linear part has the prior variance ``q``:

- the measurement can be guaranteed to reduce the error if and only if
  ``b < q``. The noise variance does not enter: nonlinearity decides whether
  the measurement may be used, noise only decides how much
  [EQ-FILT-REM-001];
- with ``c = sqrt(b / q)`` the gain of smallest guaranteed error is the Kalman
  gain for the noise ``R / (1 - c)^2``, divided by ``1 - c`` and limited to
  one [EQ-FILT-REM-002].

Both statements are proved in Lean
(``formal/StatsLabFormal/NonlinearMeasurement.lean``). They are the scalar
case of split covariance intersection, whose optimality is proved in
[REF-CROS-ETAL-2023]. :func:`remainder_robust_update` applies split covariance
intersection to a state vector and returns a covariance that bounds the true
one in every direction [EQ-FILT-REM-003].

Assumptions and validity.
    The prior covariance is the true second moment of the prior error, or a
    bound of it; the noise is independent of the state with known variance;
    ``b`` bounds ``E r^2``, mean included. No distribution is assumed. The
    guarantee is a worst case: when the remainder is small or really
    independent, an ordinary update is slightly more accurate.
    :func:`gaussian_remainder_bound` computes ``b`` from a curvature bound for
    a Gaussian prior error; for other priors ``b`` must be supplied.

Experimental (added in 0.28).

References:
    [EQ-FILT-REM-001], [EQ-FILT-REM-002], [EQ-FILT-REM-003],
    [REF-CROS-ETAL-2023], [REF-ZANETTI-DEMARS-BISHOP-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Matrix, Vector
from uncertis.numerics.optimize.root_finding import brent_root

__all__ = [
    "RemainderRobustGain",
    "RemainderRobustUpdate",
    "gaussian_remainder_bound",
    "remainder_robust_gain",
    "remainder_robust_update",
]


@dataclass(frozen=True, slots=True)
class RemainderRobustGain:
    """The gain of smallest guaranteed error for a scalar measurement.

    Attributes:
        gain: Fraction of the innovation applied to the measured quantity,
            between zero and one.
        guaranteed_variance: Largest possible mean-square error after the
            update.
        usable: Whether an improvement can be guaranteed.

    References:
        [EQ-FILT-REM-002].

    """

    gain: float
    guaranteed_variance: float
    usable: bool


@dataclass(frozen=True, slots=True)
class RemainderRobustUpdate:
    """A state update with a covariance bound.

    Attributes:
        mean: Updated state estimate.
        covariance: Bound of the second moment of its error.
        gain: State gain; zero when the measurement was refused.
        usable: Whether the measurement was used.

    References:
        [EQ-FILT-REM-003].

    """

    mean: Vector
    covariance: Matrix
    gain: Vector
    usable: bool


@_equation("EQ-FILT-REM-001")
def _non_negative(value: float, *, name: str) -> float:
    """Return a finite non-negative number.

    References:
        [EQ-FILT-REM-001]. No equation is evaluated.

    """
    number = require_finite_real(value, name=name)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


@_equation("EQ-FILT-REM-003")
def _covariance(value: Sequence[Sequence[float]], size: int | None = None) -> Matrix:
    """Return a square symmetric matrix with a non-negative diagonal.

    References:
        [EQ-FILT-REM-003]. No equation is evaluated.

    """
    rows = tuple(
        tuple(require_finite_real(c, name="covariance") for c in row) for row in value
    )
    n = len(rows) if size is None else size
    if n == 0 or len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError("covariance must be square and match the state")
    largest = max(abs(c) for row in rows for c in row)
    for i in range(n):
        if rows[i][i] < 0.0:
            raise ValueError("covariance must have a non-negative diagonal")
        for j in range(i):
            if abs(rows[i][j] - rows[j][i]) > 1e-9 * largest:
                raise ValueError("covariance must be symmetric")
    return rows


@_equation("EQ-FILT-REM-001")
@_equation("EQ-FILT-REM-002")
@_scientific_method(
    "uncertis.remainder_robust_gain", operation="filtering.update.robust_gain"
)
def remainder_robust_gain(
    prior_variance: float, noise_variance: float, remainder_mean_square: float
) -> RemainderRobustGain:
    """Return the gain with the smallest worst-case error.

    The worst case over every remainder with ``E r^2 <= b`` is
    ``(|1 - g| sqrt(q) + |g| sqrt(b))^2 + g^2 R``.

    Args:
        prior_variance: Prior variance ``q`` of the measured quantity,
            positive.
        noise_variance: Variance ``R`` of the measurement noise.
        remainder_mean_square: Bound ``b`` on the mean square of the neglected
            remainder.

    Returns:
        The gain and its guaranteed error. For ``b >= q`` the gain is zero.

    Raises:
        ValueError: If ``q`` is not positive or another value is negative.

    Equation:
        [EQ-FILT-REM-001], [EQ-FILT-REM-002].

    References:
        [EQ-FILT-REM-001], [EQ-FILT-REM-002].

    """
    q = _non_negative(prior_variance, name="prior_variance")
    noise = _non_negative(noise_variance, name="noise_variance")
    b = _non_negative(remainder_mean_square, name="remainder_mean_square")
    if q == 0.0:
        raise ValueError("prior_variance must be positive")
    if b >= q:
        return RemainderRobustGain(0.0, q, False)
    keep = 1.0 - math.sqrt(b / q)
    if noise > q:
        # Divide by the noise, so its ratio to ``q`` cannot overflow.
        inverse = q / noise
        denominator = 1.0 + keep * keep * inverse
        return RemainderRobustGain(keep * inverse / denominator, q / denominator, True)
    ratio = noise / q
    denominator = keep * keep + ratio
    if keep >= denominator:
        return RemainderRobustGain(1.0, b + noise, True)
    return RemainderRobustGain(keep / denominator, noise / denominator, True)


@_equation("EQ-FILT-REM-003")
@_source(
    "REF-ZANETTI-DEMARS-BISHOP-2010",
    where="Second-order terms of the update",
    relation="background",
)
@_scientific_method(
    "uncertis.gaussian_remainder_bound", operation="filtering.update.remainder_bound"
)
def gaussian_remainder_bound(
    curvature: float, covariance: Sequence[Sequence[float]]
) -> float:
    """Bound the mean square of a second-order remainder for a Gaussian error.

    The error has mean zero.
    If every second directional derivative of the measurement is at most
    ``L`` in size, then ``|r| <= L |e|^2 / 2`` and
    ``E r^2 <= L^2 ((tr P)^2 + 2 tr P^2) / 4``.

    Args:
        curvature: Bound ``L`` of the spectral norm of the Hessian of the
            measurement. For a range it is one over the smallest range.
        covariance: Covariance ``P`` of the state components on which the
            measurement depends nonlinearly.

    Returns:
        The bound ``b``.

    Raises:
        ValueError: If the curvature is negative or the covariance is not
            square and symmetric with a non-negative diagonal.

    Equation:
        [EQ-FILT-REM-003].

    References:
        [EQ-FILT-REM-003], [REF-ZANETTI-DEMARS-BISHOP-2010].

    """
    bound = _non_negative(curvature, name="curvature")
    p = _covariance(covariance)
    trace = math.fsum(p[i][i] for i in range(len(p)))
    square = math.fsum(c * c for row in p for c in row)
    return 0.25 * bound * bound * (trace * trace + 2.0 * square)


@_equation("EQ-FILT-REM-003")
def _split(q: float, noise: float, b: float, size: int) -> float:
    """Return the share ``x`` of least determinant, or zero to refuse.

    The logarithm of the determinant falls by
    ``(n - 1) log(1 - x) + log(N) - log(b + R x)`` with
    ``N = (1 - x) (b + R x) + q x``. It is concave, so its derivative has at
    most one root, and it starts with the slope ``q / b - n``.

    References:
        [EQ-FILT-REM-003].

    """
    if b * size >= q:
        return 0.0

    def slope(x: float) -> float:
        """Return the derivative of the gain in log-determinant.

        References:
            [EQ-FILT-REM-003].

        """
        effective = b + noise * x
        total = (1.0 - x) * effective + q * x
        change = q - effective + (1.0 - x) * noise
        value = change / total - noise / effective
        return value if size == 1 else value - (size - 1) / (1.0 - x)

    upper = 1.0 if size == 1 else 1.0 - 1e-9
    if slope(upper) >= 0.0:
        return upper
    return brent_root(slope, 0.0, upper, tolerance=1e-15).root


@_equation("EQ-FILT-REM-003")
@_source("REF-CROS-ETAL-2023", where="Theorem 2", relation="background")
@_scientific_method(
    "uncertis.remainder_robust_update", operation="filtering.update.robust_state"
)
def remainder_robust_update(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    sensitivity: Sequence[float],
    innovation: float,
    noise_variance: float,
    remainder_mean_square: float,
) -> RemainderRobustUpdate:
    """Update a state from one nonlinear measurement, with a covariance bound.

    For every ``x`` in ``(0, 1)`` the Kalman update with the prior covariance
    ``P / (1 - x)`` and the noise variance ``b / x + R`` has a covariance that
    bounds the true one. The ``x`` of least determinant is used, so the choice
    does not depend on the units of the state.

    Args:
        mean: Prior estimate.
        covariance: Prior covariance ``P``, or a bound of it.
        sensitivity: Gradient ``h`` of the measurement at the estimate.
        innovation: Measured value minus predicted value.
        noise_variance: Variance ``R`` of the measurement noise.
        remainder_mean_square: Bound ``b`` on the mean square of the remainder.

    Returns:
        The updated mean and covariance bound. With ``n`` states and
        ``q = h P h'`` the measurement is refused, and the prior returned,
        when ``n b >= q``: no ``x`` then reduces the determinant. The variance
        of a direction that is not measured may exceed its prior value.

    Raises:
        ValueError: If the shapes do not agree, the covariance is not
            symmetric, a variance is negative or ``q`` is not positive.

    Equation:
        [EQ-FILT-REM-003].

    References:
        [EQ-FILT-REM-003], [REF-CROS-ETAL-2023].

    """
    x = tuple(require_finite_real(c, name="mean") for c in mean)
    n = len(x)
    p = _covariance(covariance, n)
    h = tuple(require_finite_real(c, name="sensitivity") for c in sensitivity)
    if len(h) != n:
        raise ValueError("sensitivity must match the state")
    delta = require_finite_real(innovation, name="innovation")
    noise = _non_negative(noise_variance, name="noise_variance")
    b = _non_negative(remainder_mean_square, name="remainder_mean_square")
    cross = [math.fsum(p[i][j] * h[j] for j in range(n)) for i in range(n)]
    q = math.fsum(h[i] * cross[i] for i in range(n))
    if q <= 0.0:
        raise ValueError("the measurement must have a positive prior variance")
    share, scaled_noise = 0.0, noise
    if b > 0.0:
        share = _split(q, noise, b, n)
        if share == 0.0:
            return RemainderRobustUpdate(x, p, (0.0,) * n, False)
        if share == 1.0:
            # One state and an accurate sensor: the measurement replaces it.
            replaced = (b + noise) / (h[0] * h[0])
            return RemainderRobustUpdate(
                (x[0] + delta / h[0],), ((replaced,),), (1.0 / h[0],), True
            )
        scaled_noise = (1.0 - share) * (b / share + noise)
    total = q + scaled_noise
    k = tuple(c / total for c in cross)
    # The Joseph form keeps the bound positive semidefinite.
    left = [[float(i == j) - k[i] * h[j] for j in range(n)] for i in range(n)]
    half = [
        [math.fsum(left[i][m] * p[m][j] for m in range(n)) for j in range(n)]
        for i in range(n)
    ]
    bound = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = math.fsum(half[i][m] * left[j][m] for m in range(n))
            value = (value + scaled_noise * k[i] * k[j]) / (1.0 - share)
            bound[i][j] = bound[j][i] = value
    return RemainderRobustUpdate(
        tuple(x[i] + k[i] * delta for i in range(n)),
        tuple(tuple(row) for row in bound),
        k,
        True,
    )
