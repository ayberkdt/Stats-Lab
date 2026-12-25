"""Fusion of estimates, the Kalman baseline and identifiability checks.

Several sensors or several calibrations estimate the same quantity. This
module keeps what the combination is entitled to claim:

- fusion of independent estimates in information form, whose variance is only
  valid when the errors really are independent [EQ-MEAS-FUS-001];
- covariance intersection for unknown cross-correlation, with the weight that
  minimizes the trace or the log-determinant and the variance that independent
  fusion would wrongly have claimed [EQ-MEAS-FUS-002], [EQ-MEAS-FUS-003];
- the steady-state gain and variance of a random walk observed in white noise,
  by the closed form, by the Riccati iteration and by a simulated filter
  [EQ-MEAS-FUS-004];
- the rank and null space of a whitened, nondimensionalized Jacobian, and the
  offset-versus-intercept design that is rank deficient until a calibration
  anchor is added [EQ-MEAS-FUS-005], [EQ-MEAS-FUS-006].

References:
    [REF-JULIER-UHLMANN-1997], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001],
    [REF-RAUE-ETAL-2009], [REF-KENNEDY-OHAGAN-2001],
    [REF-BRYNJARSDOTTIR-OHAGAN-2014].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number, seeded_generator
from uncertis.measurement.estimation._shared import matrix as _matrix
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    log_abs_determinant,
    matmul,
    matvec,
    singular_value_decomposition,
    solve_lower,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "CovarianceIntersection",
    "FusionResult",
    "IdentifiabilityReport",
    "RandomWalkSteadyState",
    "SimulatedFilterError",
    "covariance_intersection",
    "fisher_information",
    "fuse_independent",
    "identifiability_report",
    "offset_intercept_jacobian",
    "random_walk_riccati",
    "random_walk_steady_state",
    "simulate_random_walk_filter",
]


@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def _covariance(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Validate a symmetric positive-definite covariance matrix.

    Args:
        values: Rows of the covariance.
        name: Name used in diagnostics.

    Returns:
        The matrix as a tuple of tuples of floats.

    Raises:
        ValueError: If it is not square, symmetric or positive definite.

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. No mathematical equation is
        evaluated.

    """
    mat = _matrix(values, name)
    n = len(mat)
    if any(len(r) != n for r in mat):
        raise ValueError(f"{name} must be square")
    scale = max(abs(v) for row in mat for v in row)
    for i in range(n):
        for j in range(i):
            if abs(mat[i][j] - mat[j][i]) > 1e-12 * max(scale, 1e-300):
                raise ValueError(f"{name} must be symmetric")
    try:
        cholesky(mat)
    except ValueError as error:
        raise ValueError(f"{name} must be positive definite") from error
    return mat


@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def _vector(values: Sequence[float], size: int, name: str) -> Vector:
    """Validate a finite real vector of a given length.

    Args:
        values: Entries.
        size: Required length.
        name: Name used in diagnostics.

    Returns:
        The vector as a tuple of floats.

    Raises:
        ValueError: If the length differs or an entry is not finite.

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. No mathematical equation is
        evaluated.

    """
    vec = tuple(float(v) for v in values)
    if len(vec) != size or any(not math.isfinite(v) for v in vec):
        raise ValueError(f"{name} must be finite with length {size}")
    return vec


@_equation("EQ-MEAS-FUS-002")
def _add(left: Matrix, right: Matrix, wl: float = 1.0, wr: float = 1.0) -> Matrix:
    """Return ``wl * left + wr * right`` entrywise, symmetrized.

    Args:
        left: First square matrix.
        right: Second square matrix of the same size.
        wl: Weight of the first matrix.
        wr: Weight of the second matrix.

    Returns:
        The weighted sum, averaged with its transpose.

    References:
        [EQ-MEAS-FUS-002]. No mathematical equation is evaluated.

    """
    n = len(left)
    raw = [[wl * left[i][j] + wr * right[i][j] for j in range(n)] for i in range(n)]
    return tuple(
        tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(n)) for i in range(n)
    )


@dataclass(frozen=True)
class FusionResult:
    """A fused estimate with its stated covariance.

    Attributes:
        mean: Fused estimate.
        covariance: Covariance claimed for it, valid only under the stated
            assumption about the cross-correlation of the inputs.
        assumption: ``"independent"`` or the rule that produced it.

    References:
        [EQ-MEAS-FUS-001]. No mathematical equation is evaluated.

    """

    mean: Vector
    covariance: Matrix
    assumption: str


@_equation("EQ-MEAS-FUS-001")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.fuse_independent",
    operation="measurement.estimation.independent_information_fusion",
)
def fuse_independent(
    estimates: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
) -> FusionResult:
    """Fuse estimates whose errors are independent.

    Args:
        estimates: Estimates of the same vector.
        covariances: Their covariances, one per estimate.

    Returns:
        ``P = (sum P_i^-1)^-1`` and ``x = P sum P_i^-1 x_i``.

    Raises:
        ValueError: If fewer than two estimates are given or any input is
            inconsistent.

    Equation:
        [EQ-MEAS-FUS-001].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. Correlated errors (a shared
        calibration, a shared reference) make this variance too small; use
        :func:`covariance_intersection` when the correlation is unknown.

    """
    if len(estimates) != len(covariances) or len(estimates) < 2:
        raise ValueError("need at least two estimates with matching covariances")
    mats = [_covariance(c, f"covariances[{i}]") for i, c in enumerate(covariances)]
    n = len(mats[0])
    if any(len(m) != n for m in mats):
        raise ValueError("covariances must have equal size")
    vecs = [_vector(x, n, f"estimates[{i}]") for i, x in enumerate(estimates)]
    info = tuple(tuple(0.0 for _ in range(n)) for _ in range(n))
    weighted = [0.0] * n
    for x, m in zip(vecs, mats, strict=True):
        inv = inverse_spd(m)
        info = _add(info, inv)
        for i, v in enumerate(matvec(inv, x)):
            weighted[i] += v
    cov = inverse_spd(info)
    return FusionResult(matvec(cov, tuple(weighted)), cov, "independent")


@dataclass(frozen=True)
class CovarianceIntersection:
    """Covariance intersection of two estimates.

    Attributes:
        weight: Weight ``w`` of the first estimate in ``P^-1 = w P1^-1 +
            (1 - w) P2^-1``.
        mean: Fused estimate.
        covariance: Consistent covariance for every cross-correlation.
        independent: What independent fusion would claim (for comparison
            only; it is not consistent when the errors are correlated).
        objective: ``"trace"`` or ``"logdet"``.
        objective_value: The minimized objective of ``covariance``.

    References:
        [EQ-MEAS-FUS-002]. No mathematical equation is evaluated.

    """

    weight: float
    mean: Vector
    covariance: Matrix
    independent: Matrix
    objective: str
    objective_value: float


@_equation("EQ-MEAS-FUS-003")
def _ci_gradient(a: Matrix, b: Matrix, weight: float, objective: str) -> float:
    """Return the derivative of the objective with respect to the weight.

    Args:
        a: Information matrix ``P1^-1``.
        b: Information matrix ``P2^-1``.
        weight: Weight in ``[0, 1]``.
        objective: ``"trace"`` or ``"logdet"``.

    Returns:
        ``-tr(M^-1 (A - B) M^-1)`` for the trace and ``-tr(M^-1 (A - B))``
        for the log-determinant of ``P``, with ``M = w A + (1 - w) B``.

    References:
        [EQ-MEAS-FUS-003]. No mathematical equation is evaluated.

    """
    n = len(a)
    m_inv = inverse_spd(_add(a, b, weight, 1.0 - weight))
    diff = tuple(tuple(a[i][j] - b[i][j] for j in range(n)) for i in range(n))
    if objective == "trace":
        prod = matmul(matmul(m_inv, diff), m_inv)
    else:
        prod = matmul(m_inv, diff)
    return -sum(prod[i][i] for i in range(n))


@_equation("EQ-MEAS-FUS-002")
@_equation("EQ-MEAS-FUS-003")
@_source("REF-JULIER-UHLMANN-1997", where=None, relation="background")
@_scientific_method(
    "uncertis.covariance_intersection",
    operation="measurement.estimation.unknown_correlation_fusion",
)
def covariance_intersection(
    mean1: Sequence[float],
    covariance1: Sequence[Sequence[float]],
    mean2: Sequence[float],
    covariance2: Sequence[Sequence[float]],
    *,
    objective: str = "trace",
) -> CovarianceIntersection:
    """Fuse two estimates whose cross-correlation is unknown.

    Both objectives are convex in the weight, so the weight is the root of
    the monotone derivative, found by bisection.

    Args:
        mean1: First estimate.
        covariance1: Its covariance.
        mean2: Second estimate of the same vector.
        covariance2: Its covariance.
        objective: ``"trace"`` or ``"logdet"``.

    Returns:
        The weight, fused estimate and covariance, and the covariance that
        independent fusion would have claimed.

    Raises:
        ValueError: If the objective is unknown or an input is invalid.

    Equation:
        [EQ-MEAS-FUS-002], [EQ-MEAS-FUS-003].

    References:
        [REF-JULIER-UHLMANN-1997]. The result is consistent under the
        assumptions of that reference; it is not a general optimal Bayesian
        fusion.

    """
    if objective not in ("trace", "logdet"):
        raise ValueError("objective must be 'trace' or 'logdet'")
    p1 = _covariance(covariance1, "covariance1")
    p2 = _covariance(covariance2, "covariance2")
    n = len(p1)
    if len(p2) != n:
        raise ValueError("covariances must have equal size")
    x1 = _vector(mean1, n, "mean1")
    x2 = _vector(mean2, n, "mean2")
    a, b = inverse_spd(p1), inverse_spd(p2)

    def grad(weight: float) -> float:
        """Return the objective derivative at ``weight``.

        Args:
            weight: Weight in ``[0, 1]``.

        Returns:
            Derivative of the objective.

        References:
            [EQ-MEAS-FUS-003]. No mathematical equation is evaluated.

        """
        return _ci_gradient(a, b, weight, objective)

    g0, g1 = grad(0.0), grad(1.0)
    flat = 1e-13 * (sum(a[i][i] for i in range(n)) + sum(b[i][i] for i in range(n)))
    if abs(g0) <= flat and abs(g1) <= flat:
        w = 0.5  # the objective does not depend on the weight
    elif g0 >= 0.0:
        w = 0.0
    elif g1 <= 0.0:
        w = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if grad(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        w = 0.5 * (lo + hi)
    cov = inverse_spd(_add(a, b, w, 1.0 - w))
    left = matvec(a, x1)
    right = matvec(b, x2)
    mean = matvec(
        cov, tuple(w * lf + (1.0 - w) * rt for lf, rt in zip(left, right, strict=True))
    )
    value = (
        sum(cov[i][i] for i in range(n))
        if objective == "trace"
        else log_abs_determinant(cov)
    )
    independent = inverse_spd(_add(a, b))
    return CovarianceIntersection(w, mean, cov, independent, objective, value)


# --------------------------------------------------------------- Kalman


@dataclass(frozen=True)
class RandomWalkSteadyState:
    """Steady state of a scalar random walk in white noise.

    Attributes:
        prior_variance: Predicted variance ``P^-``.
        gain: Kalman gain ``K = P^- / (P^- + r)``.
        posterior_variance: Filtered variance ``(1 - K) P^-``.
        iterations: Riccati iterations used (0 for the closed form).

    References:
        [EQ-MEAS-FUS-004]. No mathematical equation is evaluated.

    """

    prior_variance: float
    gain: float
    posterior_variance: float
    iterations: int


@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def _positive(value: float, name: str) -> float:
    """Validate a positive finite number.

    Args:
        value: Candidate value.
        name: Name used in diagnostics.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not positive and finite.

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. No mathematical equation is
        evaluated.

    """
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


@_equation("EQ-MEAS-FUS-004")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.random_walk_steady_state",
    operation="measurement.estimation.steady_state_random_walk",
)
def random_walk_steady_state(q: float, r: float) -> RandomWalkSteadyState:
    """Return the closed-form steady state of ``x' = x + w``, ``z = x + v``.

    Args:
        q: Process-noise variance.
        r: Measurement-noise variance.

    Returns:
        The positive root of ``P^2 - q P - q r = 0`` as the predicted
        variance, with the gain and the filtered variance.

    Raises:
        ValueError: If ``q`` or ``r`` is not positive and finite.

    Equation:
        [EQ-MEAS-FUS-004].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    qv, rv = _positive(q, "q"), _positive(r, "r")
    prior = 0.5 * (qv + math.sqrt(qv * qv + 4.0 * qv * rv))
    gain = prior / (prior + rv)
    return RandomWalkSteadyState(prior, gain, (1.0 - gain) * prior, 0)


@_equation("EQ-MEAS-FUS-004")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.random_walk_riccati",
    operation="measurement.estimation.steady_state_random_walk",
)
def random_walk_riccati(
    q: float,
    r: float,
    *,
    initial_variance: float = 1.0,
    tolerance: float = 1e-14,
    max_iterations: int = 100000,
) -> RandomWalkSteadyState:
    """Iterate the Riccati recursion of the scalar random walk.

    Args:
        q: Process-noise variance.
        r: Measurement-noise variance.
        initial_variance: Filtered variance before the first step.
        tolerance: Relative change of the prior variance that stops it.
        max_iterations: Iteration limit.

    Returns:
        The steady state reached.

    Raises:
        ValueError: If an argument is invalid.
        RuntimeError: If the iteration does not converge.

    Equation:
        [EQ-MEAS-FUS-004].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    known_number(tolerance, "tolerance")
    qv, rv = _positive(q, "q"), _positive(r, "r")
    post = _positive(initial_variance, "initial_variance")
    prior = post + qv
    for k in range(1, max_iterations + 1):
        gain = prior / (prior + rv)
        post = (1.0 - gain) * prior
        new_prior = post + qv
        if abs(new_prior - prior) <= tolerance * new_prior:
            prior = new_prior
            gain = prior / (prior + rv)
            return RandomWalkSteadyState(prior, gain, (1.0 - gain) * prior, k)
        prior = new_prior
    raise RuntimeError("Riccati iteration did not converge")


@dataclass(frozen=True)
class SimulatedFilterError:
    """Empirical error of a Kalman filter run on simulated data.

    Attributes:
        error_variance: Mean squared filtering error after the burn-in.
        standard_error: Batch-means standard error of that mean.
        steps: Steps used after the burn-in.

    References:
        [EQ-MEAS-FUS-004]. No mathematical equation is evaluated.

    """

    error_variance: float
    standard_error: float
    steps: int


@_equation("EQ-MEAS-FUS-004")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.simulate_random_walk_filter",
    operation="uq.simulation.filter_error_variance",
)
def simulate_random_walk_filter(
    q: float,
    r: float,
    steps: int,
    *,
    seed: int,
    burn_in: int = 100,
    batches: int = 50,
) -> SimulatedFilterError:
    """Run the steady-gain filter on a simulated random walk.

    The filter error is serially correlated, so the standard error is the
    one of the batch means, not of the individual squared errors.

    Args:
        q: Process-noise variance.
        r: Measurement-noise variance.
        steps: Number of steps after the burn-in (at least ``batches``).
        seed: Seed of the generator.
        burn_in: Steps discarded before the errors are collected.
        batches: Number of batches for the standard error.

    Returns:
        The empirical error variance and its standard error.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-FUS-004].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    ss = random_walk_steady_state(q, r)
    if steps < batches or batches < 2 or burn_in < 0:
        raise ValueError("need steps >= batches >= 2 and burn_in >= 0")
    rng = seeded_generator(seed)
    sq, sr = math.sqrt(q), math.sqrt(r)
    truth, estimate = 0.0, 0.0
    squares: list[float] = []
    for k in range(burn_in + steps):
        truth += rng.gauss(0.0, sq)
        z = truth + rng.gauss(0.0, sr)
        # The prior mean of a random walk is the previous estimate.
        estimate += ss.gain * (z - estimate)
        if k >= burn_in:
            squares.append((estimate - truth) ** 2)
    size = steps // batches
    means = [sum(squares[b * size : (b + 1) * size]) / size for b in range(batches)]
    grand = sum(means) / batches
    var = sum((m - grand) ** 2 for m in means) / (batches - 1)
    return SimulatedFilterError(sum(squares) / steps, math.sqrt(var / batches), steps)


# -------------------------------------------------------- identifiability


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Local identifiability from a whitened, scaled Jacobian.

    Attributes:
        singular_values: Singular values in descending order (one per
            parameter).
        rank: Number of singular values above ``tolerance * sigma_1``.
        tolerance: Relative threshold used.
        null_directions: Unit vectors of the numerical null space, in the
            scaled parameters, sign fixed so that the first nonzero entry is
            positive.
        identifiable: Whether the rank equals the number of parameters.
        scope: Always ``"local"``: full local rank is no proof of global
            identifiability.

    References:
        [EQ-MEAS-FUS-005]. No mathematical equation is evaluated.

    """

    singular_values: Vector
    rank: int
    tolerance: float
    null_directions: tuple[Vector, ...]
    identifiable: bool
    scope: str = "local"


@_equation("EQ-MEAS-FUS-005")
def _whiten(jacobian: Matrix, covariance: Matrix | None) -> Matrix:
    """Return ``L^-1 J`` with ``L L' = Sigma`` (or ``J`` if no covariance).

    Args:
        jacobian: Sensitivity matrix, rows are observations.
        covariance: Observation covariance or ``None``.

    Returns:
        The whitened Jacobian.

    Raises:
        ValueError: If the sizes disagree.

    References:
        [EQ-MEAS-FUS-005]. No mathematical equation is evaluated.

    """
    if covariance is None:
        return jacobian
    if len(covariance) != len(jacobian):
        raise ValueError("covariance must match the number of observations")
    lower = cholesky(covariance)
    cols = [
        solve_lower(lower, tuple(row[j] for row in jacobian))
        for j in range(len(jacobian[0]))
    ]
    return tuple(
        tuple(cols[j][i] for j in range(len(cols))) for i in range(len(jacobian))
    )


@_equation("EQ-MEAS-FUS-005")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.fusion.fisher_information",
    operation="measurement.identifiability.information_matrix",
)
def fisher_information(
    jacobian: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[float]] | None = None,
) -> Matrix:
    """Return the Gaussian Fisher information ``J' Sigma^-1 J``.

    Args:
        jacobian: Sensitivity of the observations to the parameters.
        covariance: Observation covariance; ``None`` for unit variances.

    Returns:
        The information matrix of the parameters.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-005].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    jac = _matrix(jacobian, "jacobian")
    cov = None if covariance is None else _covariance(covariance, "covariance")
    white = _whiten(jac, cov)
    return matmul(transpose(white), white)


@_equation("EQ-MEAS-FUS-005")
@_source("REF-RAUE-ETAL-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.fusion.identifiability_report",
    operation="measurement.estimation.local_identifiability",
)
def identifiability_report(
    jacobian: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[float]] | None = None,
    *,
    parameter_scales: Sequence[float] | None = None,
    tolerance: float | None = None,
) -> IdentifiabilityReport:
    """Report the rank and null space of the whitened scaled Jacobian.

    Column ``j`` is multiplied by ``parameter_scales[j]`` so that the
    singular values do not depend on the units of the parameters. The
    default threshold is ``max(m, n) 2^-52`` relative to the largest
    singular value; state a threshold justified by the numerical scale of
    the problem when the Jacobian itself carries finite-difference error.

    Args:
        jacobian: Sensitivity of the observations to the parameters.
        covariance: Observation covariance; ``None`` for unit variances.
        parameter_scales: Positive typical size of each parameter.
        tolerance: Relative singular-value threshold in ``[0, 1)``.

    Returns:
        The singular values, rank, null directions and a local verdict.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-005].

    References:
        [REF-RAUE-ETAL-2009]. Rank is not detectable signal: a nonzero
        singular value may still be below the noise level.

    """
    jac = _matrix(jacobian, "jacobian")
    m, n = len(jac), len(jac[0])
    cov = None if covariance is None else _covariance(covariance, "covariance")
    white = _whiten(jac, cov)
    if parameter_scales is not None:
        scales = _vector(parameter_scales, n, "parameter_scales")
        if any(s <= 0.0 for s in scales):
            raise ValueError("parameter_scales must be positive")
        white = tuple(tuple(r[j] * scales[j] for j in range(n)) for r in white)
    padded = white + tuple((0.0,) * n for _ in range(max(0, n - m)))
    svd = singular_value_decomposition(padded)
    sigma = svd.singular_values
    tol = max(m, n) * 2.0**-52 if tolerance is None else float(tolerance)
    if not 0.0 <= tol < 1.0:
        raise ValueError("tolerance must lie in [0, 1)")
    top = sigma[0] if sigma else 0.0
    rank = sum(1 for s in sigma if s > tol * top)
    nulls: list[Vector] = []
    for k in range(rank, n):
        column = [svd.v[i][k] for i in range(n)]
        first = next((c for c in column if abs(c) > 1e-12), 0.0)
        sign = -1.0 if first < 0.0 else 1.0
        nulls.append(tuple(sign * c for c in column))
    return IdentifiabilityReport(tuple(sigma), rank, tol, tuple(nulls), rank == n)


@_equation("EQ-MEAS-FUS-006")
@_source("REF-BRYNJARSDOTTIR-OHAGAN-2014", where=None, relation="background")
@_source("REF-KENNEDY-OHAGAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.offset_intercept_jacobian",
    operation="measurement.estimation.offset_design_matrix",
)
def offset_intercept_jacobian(readings: int, *, anchor: bool = False) -> Matrix:
    """Return the Jacobian of ``z_i = c + b + e_i`` with respect to ``(c, b)``.

    With ``anchor=True`` a calibration reading ``z_cal = b + e`` is appended.

    Args:
        readings: Number of readings of the physical quantity.
        anchor: Whether to add the calibration anchor row ``(0, 1)``.

    Returns:
        Rows ``(1, 1)`` for each reading, plus ``(0, 1)`` for the anchor.

    Raises:
        ValueError: If ``readings`` is less than one.

    Equation:
        [EQ-MEAS-FUS-006].

    References:
        [REF-KENNEDY-OHAGAN-2001], [REF-BRYNJARSDOTTIR-OHAGAN-2014].

    """
    if readings < 1:
        raise ValueError("readings must be at least 1")
    rows = [(1.0, 1.0)] * readings
    if anchor:
        rows.append((0.0, 1.0))
    return tuple(rows)
