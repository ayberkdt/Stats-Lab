"""Propagation of correlated input posteriors through a nonlinear model.

Inputs whose estimates come from one shared calibration (a straight-line
fit, a common reference, a common instrument) are not independent: the joint
posterior has a covariance matrix with off-diagonal terms. This module takes
such a joint posterior as a Gaussian ``N(m, S)`` (given by its means and
covariance, or by its standard uncertainties and correlation matrix, or
moment-matched to joint draws, or from a straight-line fit
[EQ-MEAS-GUM-076]) and propagates it through a model ``Y = f(X_1, ..., X_m)``
by two routes that share nothing but the joint posterior:

* a **tensor Gauss-Hermite quadrature** for one to three inputs: with the
  lower Cholesky factor ``L`` of ``S`` and ``x = m + L z``, the mean, the
  standard deviation and the skewness of ``Y`` are finite sums over the
  product of one-dimensional Gauss-Hermite rules for ``z ~ N(0, I)``
  [EQ-MEAS-GUM-074];
* **sampling** of ``z`` (or direct use of given joint draws) with batch
  Monte Carlo standard errors for the mean, the standard deviation and the
  ends of the shortest interval [EQ-MEAS-GUM-075].

With zero correlation the quadrature is the product of the independent
one-dimensional rules, and for a linear model its mean and variance equal
the law of propagation with correlation, ``f(m)`` and ``c' S c``.

References:
    [EQ-MEAS-GUM-074], [EQ-MEAS-GUM-075], [EQ-MEAS-GUM-076],
    [EQ-MEAS-GUM-003].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.numerics.linalg import cholesky_semidefinite, symmetric_eigen
from uncertis.uq.bayesian.nonlinear import SampledOutput, _batch_se, _shortest_of_draws

__all__ = [
    "CorrelatedOutput",
    "GaussianJointPosterior",
    "gauss_hermite_rule",
    "gaussian_joint_posterior",
    "joint_posterior_from_samples",
    "propagate_correlated_quadrature",
    "propagate_correlated_sampling",
    "propagate_joint_samples",
    "straight_line_posterior",
]

_MAX_ORDER = 40
_BATCHES = 20
_SYMMETRY = 1e-10


@_equation("EQ-MEAS-GUM-074")
def _orthonormal(order: int, x: float) -> tuple[float, float]:
    """Return the orthonormal Hermite values ``p_order(x)`` and ``p_{order-1}(x)``.

    ``p_0 = 1``, ``p_1 = x`` and ``p_{k+1} = (x p_k - sqrt(k) p_{k-1}) /
    sqrt(k + 1)``, orthonormal for the standard normal weight.

    Args:
        order: Degree, at least 1.
        x: Point.

    Returns:
        ``(p_order(x), p_{order-1}(x))``.

    Equation:
        [EQ-MEAS-GUM-074].

    References:
        [EQ-MEAS-GUM-074].

    """
    previous, current = 1.0, x
    for k in range(1, order):
        previous, current = (
            current,
            (x * current - math.sqrt(k) * previous) / math.sqrt(k + 1),
        )
    return current, previous


@_equation("EQ-MEAS-GUM-074")
@cache
def gauss_hermite_rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss-Hermite rule for the standard normal weight.

    The nodes are the eigenvalues of the symmetric tridiagonal matrix with
    off-diagonal ``sqrt(k)``, ``k = 1, ..., order - 1`` (the Golub-Welsch
    construction, classical and not re-read here), polished by Newton steps
    on ``p_order``; the weight is ``1 / (order p_{order-1}(x)^2)``.

    Args:
        order: Number of nodes, 1 to 40.

    Returns:
        Ascending nodes and positive weights summing to one; the rule is
        exact for ``E[g(Z)]`` with ``g`` a polynomial of degree at most
        ``2 order - 1``.

    Raises:
        ValueError: If ``order`` is not an integer from 1 to 40.

    Equation:
        [EQ-MEAS-GUM-074].

    References:
        [EQ-MEAS-GUM-074].

    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 1 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 1 and {_MAX_ORDER}")
    if order == 1:
        return (0.0,), (1.0,)
    matrix = [[0.0] * order for _ in range(order)]
    for k in range(1, order):
        matrix[k - 1][k] = matrix[k][k - 1] = math.sqrt(k)
    values, _ = symmetric_eigen(tuple(tuple(row) for row in matrix))
    nodes = []
    for x in values:
        for _ in range(3):
            p_n, p_prev = _orthonormal(order, x)
            x -= p_n / (math.sqrt(order) * p_prev)
        nodes.append(x)
    nodes.sort()
    weights = [1.0 / (order * _orthonormal(order, x)[1] ** 2) for x in nodes]
    total = math.fsum(weights)
    return tuple(nodes), tuple(w / total for w in weights)


@dataclass(frozen=True)
class GaussianJointPosterior:
    """Gaussian joint posterior of several inputs.

    Args:
        means: Posterior means ``m``.
        covariance: Posterior covariance ``S`` (symmetric, positive
            semidefinite).
        factor: Lower factor ``L`` with ``S = L L'``.

    References:
        [EQ-MEAS-GUM-074].

    """

    means: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    factor: tuple[tuple[float, ...], ...]

    @property
    @_equation("EQ-MEAS-GUM-074")
    def dimension(self) -> int:
        """Return the number of inputs.

        Returns:
            ``len(means)``.

        References:
            [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

        """
        return len(self.means)

    @property
    @_equation("EQ-MEAS-GUM-074")
    def standard_uncertainties(self) -> tuple[float, ...]:
        """Return the posterior standard deviations of the inputs.

        Returns:
            ``sqrt(S_ii)``.

        References:
            [EQ-MEAS-GUM-074].

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(self.dimension))

    @property
    @_equation("EQ-MEAS-GUM-074")
    def correlation(self) -> tuple[tuple[float, ...], ...]:
        """Return the correlation matrix of the inputs.

        Returns:
            ``S_ij / sqrt(S_ii S_jj)`` (an input with zero variance has
            correlation zero with the others).

        References:
            [EQ-MEAS-GUM-074].

        """
        u = self.standard_uncertainties
        return tuple(
            tuple(
                (1.0 if i == j else 0.0)
                if u[i] == 0.0 or u[j] == 0.0
                else self.covariance[i][j] / (u[i] * u[j])
                for j in range(self.dimension)
            )
            for i in range(self.dimension)
        )


@_equation("EQ-MEAS-GUM-074")
def _square(
    matrix: Sequence[Sequence[float]], size: int, name: str
) -> list[list[float]]:
    """Validate a square symmetric matrix of the given size.

    Args:
        matrix: Rows.
        size: Required dimension.
        name: Name used in messages.

    Returns:
        The matrix as lists.

    Raises:
        ValueError: If it is not square of the given size, not finite or not
            symmetric to ``1e-10`` of its largest entry.

    References:
        [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

    """
    rows = [[require_finite_real(v, name=name) for v in row] for row in matrix]
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f"{name} must be a {size} by {size} matrix")
    scale = max((abs(v) for row in rows for v in row), default=0.0)
    for i in range(size):
        for j in range(i):
            if abs(rows[i][j] - rows[j][i]) > _SYMMETRY * max(scale, 1e-300):
                raise ValueError(f"{name} must be symmetric")
    return rows


@_equation("EQ-MEAS-GUM-074")
def _joint(
    means: Sequence[float], covariance: Sequence[Sequence[float]]
) -> GaussianJointPosterior:
    """Build the posterior from validated means and covariance.

    Args:
        means: Finite means.
        covariance: Covariance of the same dimension.

    Returns:
        The posterior with its Cholesky factor.

    Raises:
        ValueError: If the covariance is not symmetric positive
            semidefinite or its dimension differs.

    Equation:
        [EQ-MEAS-GUM-074].

    References:
        [EQ-MEAS-GUM-074].

    """
    m = tuple(require_finite_real(v, name="means") for v in means)
    if not m:
        raise ValueError("at least one input is required")
    cov = _square(covariance, len(m), "covariance")
    sym = [
        [0.5 * (cov[i][j] + cov[j][i]) for j in range(len(m))] for i in range(len(m))
    ]
    if any(sym[i][i] < 0.0 for i in range(len(m))):
        raise ValueError("covariance diagonal must be non-negative")
    factor = cholesky_semidefinite(tuple(tuple(r) for r in sym))
    return GaussianJointPosterior(
        m,
        tuple(tuple(r) for r in sym),
        tuple(tuple(float(v) for v in r) for r in factor),
    )


@_equation("EQ-MEAS-GUM-074")
@_scientific_method(
    "uncertis.gaussian_joint_posterior",
    operation="uq.bayesian.joint_posterior_construction",
)
def gaussian_joint_posterior(
    means: Sequence[float],
    covariance: Sequence[Sequence[float]] | None = None,
    *,
    uncertainties: Sequence[float] | None = None,
    correlation: Sequence[Sequence[float]] | None = None,
) -> GaussianJointPosterior:
    """Return a Gaussian joint posterior from a covariance or from ``u`` and ``r``.

    Give either ``covariance`` or ``uncertainties`` (standard deviations)
    with an optional ``correlation`` matrix (identity if omitted).

    Args:
        means: Posterior means.
        covariance: Covariance matrix.
        uncertainties: Standard deviations, non-negative.
        correlation: Symmetric correlation matrix with unit diagonal.

    Returns:
        The posterior.

    Raises:
        ValueError: If both or neither of ``covariance`` and
            ``uncertainties`` are given, a correlation is not a valid
            correlation matrix, or the covariance is not positive
            semidefinite.

    Equation:
        [EQ-MEAS-GUM-074].

    References:
        [EQ-MEAS-GUM-074].

    """
    if (covariance is None) == (uncertainties is None):
        raise ValueError("give exactly one of covariance and uncertainties")
    size = len(tuple(means))
    if covariance is not None:
        if correlation is not None:
            raise ValueError("correlation goes with uncertainties")
        return _joint(means, covariance)
    assert uncertainties is not None
    u = [require_finite_real(v, name="uncertainties") for v in uncertainties]
    if len(u) != size or any(v < 0.0 for v in u):
        raise ValueError("uncertainties must be non-negative, one per input")
    r = (
        _square(correlation, size, "correlation")
        if correlation is not None
        else [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    )
    for i in range(size):
        if abs(r[i][i] - 1.0) > 1e-12:
            raise ValueError("correlation must have a unit diagonal")
        if any(abs(r[i][j]) > 1.0 + 1e-12 for j in range(size)):
            raise ValueError("correlation entries must lie in [-1, 1]")
    cov = [[r[i][j] * u[i] * u[j] for j in range(size)] for i in range(size)]
    return _joint(means, cov)


@_equation("EQ-MEAS-GUM-075")
@_scientific_method(
    "uncertis.joint_posterior_from_samples",
    operation="uq.bayesian.posterior_from_draws",
)
def joint_posterior_from_samples(
    samples: Sequence[Sequence[float]],
) -> GaussianJointPosterior:
    """Return the Gaussian with the mean and covariance of joint draws.

    Args:
        samples: At least three rows, each one draw of all inputs.

    Returns:
        The posterior with the sample mean and the sample covariance
        (divisor ``N - 1``).

    Raises:
        ValueError: If there are fewer than three rows or the rows differ in
            length.

    Equation:
        [EQ-MEAS-GUM-075].

    References:
        [EQ-MEAS-GUM-075].

    """
    rows = [[require_finite_real(v, name="samples") for v in row] for row in samples]
    if len(rows) < 3:
        raise ValueError("at least three joint draws are required")
    m = len(rows[0])
    if m == 0 or any(len(row) != m for row in rows):
        raise ValueError("every draw must have the same positive length")
    n = len(rows)
    means = [math.fsum(row[i] for row in rows) / n for i in range(m)]
    cov = [
        [
            math.fsum((row[i] - means[i]) * (row[j] - means[j]) for row in rows)
            / (n - 1)
            for j in range(m)
        ]
        for i in range(m)
    ]
    return _joint(means, cov)


@_equation("EQ-MEAS-GUM-076")
@_scientific_method(
    "uncertis.straight_line_posterior",
    operation="uq.bayesian.linear_calibration_posterior",
)
def straight_line_posterior(
    x: Sequence[float], y: Sequence[float], sigma: float | None = None
) -> GaussianJointPosterior:
    """Return the Gaussian posterior of ``(intercept, slope)`` of a line fit.

    For ``y_i = a + b x_i + e_i`` with ``e_i ~ N(0, sigma^2)`` and a flat
    prior on ``(a, b)`` the posterior is Gaussian with mean the least-squares
    fit and covariance ``sigma^2 (X' X)^-1``. If ``sigma`` is omitted the
    residual standard deviation with ``n - 2`` degrees of freedom replaces it
    (a plug-in Gaussian approximation of the bivariate ``t`` posterior). The
    residuals are formed from the deviations of both coordinates from their
    means, so the slope and its variance do not depend on a common offset of
    the abscissae; the intercept, an extrapolation to zero, does.

    Args:
        x: Abscissae, at least two distinct values.
        y: Ordinates, one per abscissa (at least three if ``sigma`` is
            omitted).
        sigma: Known error standard deviation, positive.

    Returns:
        The posterior of ``(a, b)``.

    Raises:
        ValueError: If the lengths differ, the abscissae are all equal, too
            few points are given or ``sigma`` is not positive.

    Equation:
        [EQ-MEAS-GUM-076].

    References:
        [EQ-MEAS-GUM-076].

    """
    xs = [require_finite_real(v, name="x") for v in x]
    ys = [require_finite_real(v, name="y") for v in y]
    n = len(xs)
    if n != len(ys) or n < 2:
        raise ValueError("x and y need the same length, at least two")
    xbar = math.fsum(xs) / n
    ybar = math.fsum(ys) / n
    sxx = math.fsum((v - xbar) ** 2 for v in xs)
    if not sxx > 0.0:
        raise ValueError("the abscissae must not all be equal")
    slope = (
        math.fsum((u - xbar) * (v - ybar) for u, v in zip(xs, ys, strict=True)) / sxx
    )
    intercept = ybar - slope * xbar
    if sigma is None:
        if n < 3:
            raise ValueError("at least three points are needed to estimate sigma")
        rss = math.fsum(
            ((v - ybar) - slope * (u - xbar)) ** 2
            for u, v in zip(xs, ys, strict=True)
        )
        var = rss / (n - 2)
    else:
        s = require_finite_real(sigma, name="sigma")
        if s <= 0.0:
            raise ValueError("sigma must be positive")
        var = s * s
    cov = [
        [var * (1.0 / n + xbar * xbar / sxx), -var * xbar / sxx],
        [-var * xbar / sxx, var / sxx],
    ]
    return _joint((intercept, slope), cov)


@dataclass(frozen=True)
class CorrelatedOutput:
    """Moments of ``Y = f(X)`` for a Gaussian joint posterior by quadrature.

    Args:
        mean: ``E[Y]``.
        standard_deviation: ``sd(Y)``.
        skewness: ``E[(Y - E Y)^3] / sd^3``, ``nan`` for a constant output.
        order: Gauss-Hermite nodes per input.
        evaluations: Number of model evaluations, ``order ** m``.

    References:
        [EQ-MEAS-GUM-074].

    """

    mean: float
    standard_deviation: float
    skewness: float
    order: int
    evaluations: int


@_equation("EQ-MEAS-GUM-074")
def _value(model: Callable[..., float], *args: float) -> float:
    """Evaluate the model and require a finite number.

    Args:
        model: The measurement function.
        *args: Input values.

    Returns:
        ``model(*args)``.

    Raises:
        ValueError: If the value is not a finite real number.

    References:
        [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

    """
    y = model(*args)
    if isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(y):
        raise ValueError("the model must return a finite real number")
    return float(y)


@_equation("EQ-MEAS-GUM-074")
@_scientific_method(
    "uncertis.propagate_correlated_quadrature",
    operation="uq.propagation.correlated_output_summary",
)
def propagate_correlated_quadrature(
    model: Callable[..., float], joint: GaussianJointPosterior, order: int = 12
) -> CorrelatedOutput:
    """Propagate a Gaussian joint posterior by tensor Gauss-Hermite quadrature.

    ``x = m + L z`` and ``E g(Y) = sum_k w_k g(f(m + L z_k))`` over the
    product nodes ``z_k`` and weights ``w_k``; exact for a model that is a
    polynomial of degree at most ``2 order - 1`` in each input.

    Args:
        model: Function of ``joint.dimension`` real arguments.
        joint: The joint posterior of one to three inputs.
        order: Nodes per input, 2 to 40.

    Returns:
        Mean, standard deviation and skewness of the output.

    Raises:
        ValueError: If the dimension is not 1 to 3, ``order`` is out of range
            or the model returns a non-finite value.

    Equation:
        [EQ-MEAS-GUM-074].

    References:
        [EQ-MEAS-GUM-074].

    """
    m = joint.dimension
    if not 1 <= m <= 3:
        raise ValueError("the tensor quadrature supports one to three inputs")
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError("order must be an integer of at least 2")
    nodes, weights = gauss_hermite_rule(order)
    ys: list[float] = []
    ws: list[float] = []
    index = [0] * m
    while True:
        z = [nodes[k] for k in index]
        w = math.prod(weights[k] for k in index)
        x = [
            joint.means[i] + math.fsum(joint.factor[i][j] * z[j] for j in range(i + 1))
            for i in range(m)
        ]
        ys.append(_value(model, *x))
        ws.append(w)
        position = m - 1
        while position >= 0:
            index[position] += 1
            if index[position] < order:
                break
            index[position] = 0
            position -= 1
        if position < 0:
            break
    total = math.fsum(ws)
    mean = math.fsum(w * y for w, y in zip(ws, ys, strict=True)) / total
    var = math.fsum(w * (y - mean) ** 2 for w, y in zip(ws, ys, strict=True)) / total
    sd = math.sqrt(var)
    third = math.fsum(w * (y - mean) ** 3 for w, y in zip(ws, ys, strict=True)) / total
    skew = third / sd**3 if sd > 0.0 else math.nan
    return CorrelatedOutput(mean, sd, skew, order, order**m)


@_equation("EQ-MEAS-GUM-075")
def _summary(ys: Sequence[float], probability: float) -> SampledOutput:
    """Return the sampled summary of an output with batch standard errors.

    Args:
        ys: Output draws, at least 400.
        probability: Coverage of the shortest interval.

    Returns:
        Mean, standard deviation, shortest window of ``ceil(p N)`` order
        statistics, with batch standard errors from 20 equal batches.

    Equation:
        [EQ-MEAS-GUM-075].

    References:
        [EQ-MEAS-GUM-075].

    """
    n = len(ys)
    mean = math.fsum(ys) / n
    sd = math.sqrt(math.fsum((y - mean) ** 2 for y in ys) / (n - 1))
    interval = _shortest_of_draws(sorted(ys), probability)
    per = n // _BATCHES
    sds: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for b in range(_BATCHES):
        chunk = ys[b * per : (b + 1) * per]
        cm = math.fsum(chunk) / per
        sds.append(math.sqrt(math.fsum((y - cm) ** 2 for y in chunk) / (per - 1)))
        lo, hi = _shortest_of_draws(sorted(chunk), probability)
        lows.append(lo)
        highs.append(hi)
    return SampledOutput(
        n,
        mean,
        sd / math.sqrt(n),
        sd,
        _batch_se(sds),
        probability,
        interval,
        (_batch_se(lows), _batch_se(highs)),
    )


@_equation("EQ-MEAS-GUM-075")
@_scientific_method(
    "uncertis.propagate_correlated_sampling",
    operation="uq.propagation.correlated_output_summary",
)
def propagate_correlated_sampling(
    model: Callable[..., float],
    joint: GaussianJointPosterior,
    size: int,
    seed: int | RandomStream,
    probability: float = 0.95,
) -> SampledOutput:
    """Propagate a Gaussian joint posterior through ``model`` by sampling.

    Args:
        model: Function of ``joint.dimension`` real arguments.
        joint: The joint posterior (any number of inputs).
        size: Number of draws, at least 400.
        seed: Root seed or stream.
        probability: Coverage of the shortest interval.

    Returns:
        The sampled summary with batch standard errors.

    Raises:
        ValueError: If ``size < 400`` or ``probability`` is not in ``(0, 1)``.

    Equation:
        [EQ-MEAS-GUM-075].

    References:
        [EQ-MEAS-GUM-075].

    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 400:
        raise ValueError("size must be an integer of at least 400")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    gen = resolve_stream(seed).child("correlated").generator()
    m = joint.dimension
    ys = []
    for _ in range(size):
        z = [gen.gauss(0.0, 1.0) for _ in range(m)]
        x = [
            joint.means[i] + math.fsum(joint.factor[i][j] * z[j] for j in range(i + 1))
            for i in range(m)
        ]
        ys.append(_value(model, *x))
    return _summary(ys, probability)


@_equation("EQ-MEAS-GUM-075")
@_scientific_method(
    "uncertis.propagate_joint_samples",
    operation="uq.propagation.correlated_output_summary",
)
def propagate_joint_samples(
    model: Callable[..., float],
    samples: Sequence[Sequence[float]],
    probability: float = 0.95,
) -> SampledOutput:
    """Propagate given joint draws of the inputs through ``model``.

    Args:
        model: Function of as many real arguments as a draw has entries.
        samples: At least 400 joint draws, one row each.
        probability: Coverage of the shortest interval.

    Returns:
        The sampled summary; the standard errors assume independent rows
        (draws of a Markov chain need thinning first).

    Raises:
        ValueError: If fewer than 400 rows are given, the rows differ in
            length or ``probability`` is not in ``(0, 1)``.

    Equation:
        [EQ-MEAS-GUM-075].

    References:
        [EQ-MEAS-GUM-075].

    """
    rows = [[require_finite_real(v, name="samples") for v in row] for row in samples]
    if len(rows) < 400:
        raise ValueError("at least 400 joint draws are required")
    if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("every draw must have the same positive length")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    return _summary([_value(model, *row) for row in rows], probability)
