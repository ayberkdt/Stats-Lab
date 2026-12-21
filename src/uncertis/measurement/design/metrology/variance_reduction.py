"""Quasi-Monte Carlo, control-variate and importance-sampling study estimators.

Research direction R-C of the measurement roadmap asks how estimators of an
expected-information-gain integral behave. :mod:`uncertis.measurement.design.
measurement_research` measures the nested estimator against the closed form.
This module adds three further estimators of an expectation over a standard
normal vector, each reporting its own standard error, and the outer-loop
integrand of the gain of a linear-Gaussian design for which the inner
expectation is known exactly, so that every estimator has an exact answer to
be measured against. Nothing here claims a new method; the estimators are
textbook and are checked against closed forms, brute force and seeded
simulation.

Gain integrand (EQ-MEAS-DES-039, derived here). For a design with rows ``F``,
noise ``C = R + s 1 1'`` (independent variances ``R`` and a shared offset
variance ``s``) and prior ``theta ~ N(0, S)``, write ``y = F theta + e`` with
``e ~ N(0, C)``, ``K = C + F S F'``. The log density ratio
``ln p(y | theta) - ln p(y)`` equals
``g = (1/2) y' K^-1 y - (1/2) e' C^-1 e + (1/2) ln(det K / det C)``,
and ``E g = (1/2) ln(det K / det C)``, the physics-only gain with the offset
marginalized, because both quadratic forms have expectation ``n``. Written in
the standard normal vector ``z = (z_theta, z_e)`` (``theta = L_S z_theta``,
``e = L_C z_e``) the term ``e' C^-1 e`` is ``|z_e|^2`` and ``y' K^-1 y`` is
``|L_K^-1 y|^2``. Two centred quadratic forms ``(|z_theta|^2 - p) / 2`` and
``(|z_e|^2 - n) / 2`` of known mean zero are offered as control variates.

Randomized quasi-Monte Carlo (EQ-MEAS-DES-036, derived here). Points of a
randomized rule on the unit cube (the randomly shifted lattice or the Halton
points with random digit permutations of :func:`uncertis.uq.sampling.rqmc_mean`)
are mapped coordinate by coordinate through the standard normal inverse
distribution function. Every randomized point is uniform on the cube, hence
every replicate mean is unbiased for the expectation, and the replicates are
independent, so the sample variance of the ``R`` replicate means divided by
``R`` is an unbiased estimate of the variance of their average. The error
estimate comes from the replicates only; no rate of convergence is assumed
or claimed.

Control variates (EQ-MEAS-DES-037, derived here). For ``q`` controls
``h_j`` with known means ``m_j``, the adjusted contribution is
``g - b'(h - m)`` and its mean has variance ``(sigma^2 - c' H^-1 c) / N`` for
the optimal coefficient ``b = H^-1 c`` (``H`` the covariance of the controls,
``c`` their covariance with ``g``, ``sigma^2`` the variance of ``g``). The
coefficient is estimated from the same sample, which makes the estimator
biased by an amount of order ``1 / N`` and the reported standard error
slightly optimistic; the closed form is the limit of the estimated one.

Importance sampling (EQ-MEAS-DES-038, derived here). Draws ``x = m + s e``
from a diagonal normal proposal (``e`` standard normal) get the weight
``w = phi(x) / q(x)``; ``mean(w g)`` is unbiased and the self-normalised
``sum(w g) / sum(w)`` is biased by order ``1 / N`` and ratio-consistent. The
effective sample size is ``(sum w)^2 / sum w^2``. With the nominal proposal
(shift 0, scale 1) every weight is exactly one and both forms equal plain
Monte Carlo on the same stream.

Main entry points:
    ``gain_integrand``: the exact-inner outer integrand of a design's gain.
    ``plain_normal_mean``: plain Monte Carlo over a standard normal vector.
    ``randomized_qmc_normal_mean``: randomized quasi-Monte Carlo with the
        error estimate from independent replicates.
    ``control_variate_normal_mean``, ``optimal_control_variate``: the
        control-variate estimator with the estimated coefficient and its
        closed-form variance.
    ``importance_sampling_normal_mean``: plain and self-normalised
        importance sampling with the effective sample size.
    ``reduction_error_study``: root-mean-square error, bias and reported
        standard error of named estimators over seeds, with their ratios.

Assumptions:
    Finite variance of the integrand under the nominal law (and, for the
    importance weights, finite second moment of the weighted contribution).
    The gain integrand is for a zero prior mean, which does not change the
    gain of a linear model.

Common pitfalls:
    - Fix the evaluation budget before comparing estimators. A ratio of
      errors holds for the integrand, dimension and budget measured, not as
      a rate.
    - The estimated control coefficient makes the estimate slightly biased
      and the reported standard error slightly small; use the closed form
      for planning and a few hundred samples or more for reporting.
    - The self-normalised importance estimate is biased at small ``N`` and a
      small effective sample size means the weights are degenerate.

References:
    [REF-OWEN-2013], [REF-GLASSERMAN-2003], [REF-L-ECUYER-2018]. These
    general references were not read for this module; every formula above
    is derived here and checked by an independent route in the tests.

"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    cholesky,
    cholesky_solve,
    dot,
    log_det_spd,
    matmul,
    matvec,
    solve_lower,
    transpose,
)
from uncertis.uq.sampling import rqmc_mean

__all__ = [
    "ControlVariateMean",
    "GainIntegrand",
    "ImportanceSamplingMean",
    "NormalMeanEstimate",
    "OptimalControlVariate",
    "ReductionErrorRow",
    "ReductionErrorStudy",
    "control_variate_normal_mean",
    "gain_integrand",
    "importance_sampling_normal_mean",
    "optimal_control_variate",
    "plain_normal_mean",
    "randomized_qmc_normal_mean",
    "reduction_error_study",
]

Integrand = Callable[[tuple[float, ...]], float]
_NORMAL = NormalDist()
_MAX_DIMENSION = 1024


# ---------------------------------------------------------------------------
# Validation and drawing helpers
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-036")
def _count(value: object, name: str, *, minimum: int) -> int:
    """Return an integer at least ``minimum``.

    References:
        [EQ-MEAS-DES-036]. No mathematical equation is evaluated.

    """
    checked = require_non_negative_integer(value, name=name)
    if checked < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return checked


@_equation("EQ-MEAS-DES-036")
def _dimension(value: object) -> int:
    """Return a dimension between 1 and 1024.

    References:
        [EQ-MEAS-DES-036]. No mathematical equation is evaluated.

    """
    checked = _count(value, "dimension", minimum=1)
    if checked > _MAX_DIMENSION:
        raise ValueError(f"dimension must be at most {_MAX_DIMENSION}")
    return checked


@_equation("EQ-MEAS-DES-036")
def _callable(function: object, name: str) -> None:
    """Raise ``TypeError`` unless ``function`` is callable.

    References:
        [EQ-MEAS-DES-036]. No mathematical equation is evaluated.

    """
    if not callable(function):
        raise TypeError(f"{name} must be callable")


@_equation("EQ-MEAS-DES-036")
def _value(function: Integrand, point: tuple[float, ...]) -> float:
    """Return a finite integrand value.

    References:
        [EQ-MEAS-DES-036]. No mathematical equation is evaluated.

    """
    return require_finite_real(function(point), name="integrand value")


@_equation("EQ-MEAS-DES-036")
def _standard_normal_draws(
    stream: RandomStream, samples: int, dimension: int
) -> list[tuple[float, ...]]:
    """Return ``samples`` independent standard normal vectors.

    References:
        [EQ-MEAS-DES-036]. Draws from the Mersenne Twister of the stream.

    """
    rng = stream.generator()
    return [
        tuple(rng.gauss(0.0, 1.0) for _ in range(dimension)) for _ in range(samples)
    ]


@_equation("EQ-MEAS-DES-036")
def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the standard error ``sd / sqrt(N)`` of a sample.

    References:
        [EQ-MEAS-DES-036]. Evaluates the sample mean and ``s / sqrt(N)``.

    """
    count = len(values)
    mean = math.fsum(values) / count
    return mean, statistics.stdev(values) / math.sqrt(count)


@_equation("EQ-MEAS-DES-038")
def _vector_argument(
    value: float | Sequence[float], dimension: int, name: str
) -> Vector:
    """Return a scalar broadcast or a sequence as a vector of the dimension.

    References:
        [EQ-MEAS-DES-038]. No mathematical equation is evaluated.

    """
    if isinstance(value, (int, float)):
        return (require_finite_real(value, name=name),) * dimension
    result = tuple(require_finite_real(v, name=name) for v in value)
    if len(result) != dimension:
        raise ValueError(f"{name} must have length {dimension}")
    return result


# ---------------------------------------------------------------------------
# Gain integrand
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GainIntegrand:
    """The outer-loop integrand of a linear-Gaussian design's gain.

    Args:
        function: ``g(z)`` on a standard normal vector of length ``dimension``.
        dimension: ``p + n`` (coefficients, then readings).
        exact: ``E g = (1/2) ln(det K / det C)`` in nats.
        controls: Centred quadratic forms ``(|z_theta|^2 - p) / 2`` and
            ``(|z_e|^2 - n) / 2``.
        control_means: Their expectations, both zero.
        coefficients: ``p``.
        readings: ``n``.

    References:
        [EQ-MEAS-DES-039].

    """

    function: Integrand
    dimension: int
    exact: float
    controls: tuple[Integrand, Integrand]
    control_means: tuple[float, float]
    coefficients: int
    readings: int


@_equation("EQ-MEAS-DES-012")
@_equation("EQ-MEAS-DES-039")
@_scientific_method(
    "uncertis.gain_integrand", operation="measurement.design.expected_information_gain"
)
def gain_integrand(
    rows: Sequence[Sequence[float]],
    noise_variances: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    *,
    offset_variance: float = 0.0,
) -> GainIntegrand:
    """Return the exact-inner outer integrand of a design's physics-only gain.

    ``g = (1/2) y' K^-1 y - (1/2) e' C^-1 e + (1/2) ln(det K / det C)`` with
    ``y = F theta + e``, ``theta = L_S z_theta``, ``e = L_C z_e``,
    ``C = R + s 1 1'`` and ``K = C + F S F'`` (derived here, EQ-MEAS-DES-039).
    Its expectation is the closed-form gain, which is returned as ``exact``.

    Args:
        rows: Regression rows ``F`` (``n`` rows of ``p`` values).
        noise_variances: Positive independent noise variances (``n`` values).
        prior_covariance: Symmetric positive-definite ``S`` (``p`` by ``p``).
        offset_variance: Shared offset variance ``s >= 0``.

    Returns:
        The integrand, its dimension, the exact gain and two controls.

    Raises:
        ValueError: For inconsistent shapes, a non-positive variance, a
            negative offset variance or a matrix that is not positive
            definite.

    Equation:
        [EQ-MEAS-DES-039].

    References:
        [EQ-MEAS-DES-012].

    """
    design = as_matrix(rows, name="rows")
    n, p = len(design), len(design[0])
    variances = tuple(float(v) for v in noise_variances)
    if len(variances) != n or any(v <= 0.0 or not math.isfinite(v) for v in variances):
        raise ValueError("noise_variances must be positive, one per row")
    offset = require_finite_real(offset_variance, name="offset_variance")
    if offset < 0.0:
        raise ValueError("offset_variance must be non-negative")
    prior = as_matrix(prior_covariance, name="prior_covariance")
    if len(prior) != p or any(len(r) != p for r in prior):
        raise ValueError("prior_covariance must be p by p")
    noise: Matrix = tuple(
        tuple(offset + (variances[i] if i == j else 0.0) for j in range(n))
        for i in range(n)
    )
    prior_factor = cholesky(prior)
    noise_factor = cholesky(noise)
    explained = matmul(matmul(design, prior), transpose(design))
    total: Matrix = tuple(
        tuple(noise[i][j] + explained[i][j] for j in range(n)) for i in range(n)
    )
    total_factor = cholesky(total)
    exact = 0.5 * (log_det_spd(total) - log_det_spd(noise))

    def split(z: tuple[float, ...]) -> tuple[Vector, Vector]:
        """Return ``(theta, e)`` from a standard normal vector.

        References:
            [EQ-MEAS-DES-039].

        """
        if len(z) != p + n:
            raise ValueError(f"z must have length {p + n}")
        return (
            matvec(prior_factor, tuple(z[:p])),
            matvec(noise_factor, tuple(z[p:])),
        )

    def function(z: tuple[float, ...]) -> float:
        """Return ``g(z)``.

        References:
            [EQ-MEAS-DES-039].

        """
        theta, error = split(z)
        reading = tuple(dot(design[i], theta) + error[i] for i in range(n))
        whitened = solve_lower(total_factor, reading)
        return 0.5 * dot(whitened, whitened) - 0.5 * dot(z[p:], z[p:]) + exact

    def theta_control(z: tuple[float, ...]) -> float:
        """Return ``(|z_theta|^2 - p) / 2``.

        References:
            [EQ-MEAS-DES-039].

        """
        return 0.5 * (dot(z[:p], z[:p]) - p)

    def error_control(z: tuple[float, ...]) -> float:
        """Return ``(|z_e|^2 - n) / 2``.

        References:
            [EQ-MEAS-DES-039].

        """
        return 0.5 * (dot(z[p:], z[p:]) - n)

    return GainIntegrand(
        function=function,
        dimension=p + n,
        exact=exact,
        controls=(theta_control, error_control),
        control_means=(0.0, 0.0),
        coefficients=p,
        readings=n,
    )


# ---------------------------------------------------------------------------
# Plain and randomized quasi-Monte Carlo
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NormalMeanEstimate:
    """An estimate of an expectation over a standard normal vector.

    Args:
        value: The estimate.
        standard_error: Its estimated standard error.
        method: ``"monte-carlo"`` or the randomized rule used.
        evaluations: Integrand evaluations.
        replicate_estimates: The replicate means for a randomized rule; empty
            for plain Monte Carlo.

    References:
        [EQ-MEAS-DES-036].

    """

    value: float
    standard_error: float
    method: str
    evaluations: int
    replicate_estimates: tuple[float, ...]


@_equation("EQ-MEAS-DES-036")
@_source(
    "REF-OWEN-2013",
    where="Sections 2.1-2.2, pp. 15-20",
    review="equation_read",
    relation="background",
    note=(
        "Gives the independent sample-average estimator and its variance and "
        "estimated standard error."
    ),
)
@_scientific_method(
    "uncertis.plain_normal_mean", operation="uq.integration.normal_expectation"
)
def plain_normal_mean(
    function: Integrand,
    dimension: int,
    samples: int,
    *,
    seed: int | RandomStream | None = None,
) -> NormalMeanEstimate:
    """Estimate ``E f(Z)``, ``Z ~ N(0, I)``, by plain Monte Carlo.

    Args:
        function: Integrand of a point of ``dimension`` coordinates.
        dimension: Dimension of ``Z``.
        samples: Number of independent draws (at least two).
        seed: Integer seed or stream.

    Returns:
        The sample mean and ``sd / sqrt(N)``.

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: For an invalid dimension or sample count or a non-finite
            integrand value.

    Equation:
        [EQ-MEAS-DES-036].

    References:
        [REF-OWEN-2013].

    """
    _callable(function, "function")
    d = _dimension(dimension)
    n = _count(samples, "samples", minimum=2)
    draws = _standard_normal_draws(resolve_stream(seed), n, d)
    mean, error = _mean_and_error([_value(function, z) for z in draws])
    return NormalMeanEstimate(mean, error, "monte-carlo", n, ())


@_equation("EQ-MEAS-DES-036")
@_source("REF-L-ECUYER-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.randomized_qmc_normal_mean", operation="uq.integration.normal_expectation"
)
def randomized_qmc_normal_mean(
    function: Integrand,
    dimension: int,
    points: int,
    *,
    replicates: int = 10,
    method: str = "halton",
    seed: int | RandomStream | None = None,
) -> NormalMeanEstimate:
    """Estimate ``E f(Z)`` by randomized quasi-Monte Carlo with a replicate error.

    The unit-cube points of :func:`uncertis.uq.sampling.rqmc_mean` are mapped
    through the standard normal inverse distribution function. Each
    replicate mean is unbiased and the replicates are independent, so
    ``s / sqrt(R)`` estimates the error of their average (derived here,
    EQ-MEAS-DES-036). The cost is ``R * points`` evaluations.

    Args:
        function: Integrand of a point of ``dimension`` coordinates.
        dimension: Dimension of ``Z``.
        points: Points per replicate.
        replicates: Independent randomizations (at least two).
        method: ``"halton"`` (random digit permutations) or ``"lattice"``
            (random shift of a rank-1 lattice; ``points`` must be prime).
        seed: Integer seed or stream.

    Returns:
        The mean of the replicate means, ``s / sqrt(R)`` and the replicates.

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: For an invalid argument or an unknown method.

    Equation:
        [EQ-MEAS-DES-036].

    References:
        [REF-L-ECUYER-2018].

    """
    _callable(function, "function")
    d = _dimension(dimension)

    def mapped(u: tuple[float, ...]) -> float:
        """Return ``f(Phi^-1(u))``.

        References:
            [EQ-MEAS-DES-036].

        """
        return _value(function, tuple(_NORMAL.inv_cdf(v) for v in u))

    result = rqmc_mean(
        mapped,
        d,
        points,
        replicates=replicates,
        method=method,
        seed=seed,
    )
    error = result.standard_error
    assert error is not None
    return NormalMeanEstimate(
        result.estimate,
        error,
        result.method,
        result.evaluations,
        result.replicate_estimates,
    )


# ---------------------------------------------------------------------------
# Control variates
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OptimalControlVariate:
    """Optimal control-variate coefficients and the residual variance.

    Args:
        coefficients: ``b = H^-1 c``.
        residual_variance: ``sigma^2 - c' H^-1 c``, per sample.
        variance_ratio: ``residual_variance / sigma^2``, that is ``1 - R^2``.

    References:
        [EQ-MEAS-DES-037].

    """

    coefficients: Vector
    residual_variance: float
    variance_ratio: float


@_equation("EQ-MEAS-DES-037")
@_source(
    "REF-OWEN-2013",
    where="Section 8.9, Eq. (8.31), pp. 29-31",
    review="equation_read",
    relation="background",
    note=(
        "Minimization of the adjusted variance gives the covariance-based "
        "coefficient and residual variance."
    ),
)
@_scientific_method(
    "uncertis.optimal_control_variate",
    operation="numerics.integration.control_variate_coefficients",
)
def optimal_control_variate(
    variance: float,
    cross: Sequence[float],
    control_covariance: Sequence[Sequence[float]],
) -> OptimalControlVariate:
    """Return the optimal coefficients and the closed-form residual variance.

    ``b = H^-1 c`` and ``Var(g - b'(h - m)) = sigma^2 - c' H^-1 c`` (derived
    here: the variance is a convex quadratic in ``b`` with this minimizer).

    Args:
        variance: ``sigma^2 > 0`` of the integrand.
        cross: ``c``, covariances of the integrand with the controls.
        control_covariance: Symmetric positive-definite ``H``.

    Returns:
        Coefficients, residual variance and the variance ratio.

    Raises:
        ValueError: For a non-positive variance, inconsistent shapes, an
            indefinite ``H`` or a ``c`` that implies a negative variance.

    Equation:
        [EQ-MEAS-DES-037].

    References:
        [REF-OWEN-2013].

    """
    sigma2 = require_finite_real(variance, name="variance")
    if sigma2 <= 0.0:
        raise ValueError("variance must be positive")
    c = tuple(require_finite_real(v, name="cross") for v in cross)
    h = as_matrix(control_covariance, name="control_covariance")
    if len(h) != len(c) or any(len(r) != len(c) for r in h):
        raise ValueError("control_covariance must be q by q for q cross terms")
    beta = cholesky_solve(cholesky(h), c)
    residual = sigma2 - dot(c, beta)
    if residual < -1e-12 * sigma2:
        raise ValueError("cross and control_covariance imply a negative variance")
    residual = max(residual, 0.0)
    return OptimalControlVariate(beta, residual, residual / sigma2)


@dataclass(frozen=True, slots=True)
class ControlVariateMean:
    """A control-variate estimate with the coefficients fitted on the sample.

    Args:
        value: The adjusted mean.
        standard_error: ``sd(adjusted) / sqrt(N)``.
        coefficients: The fitted coefficients.
        plain_value: The unadjusted mean of the same draws.
        plain_standard_error: Its standard error.
        variance_ratio: Sample variance of the adjusted contributions over
            that of the plain ones.
        samples: ``N``.

    References:
        [EQ-MEAS-DES-037].

    """

    value: float
    standard_error: float
    coefficients: Vector
    plain_value: float
    plain_standard_error: float
    variance_ratio: float
    samples: int


@_equation("EQ-MEAS-DES-037")
@_source(
    "REF-OWEN-2013",
    where="Section 8.9, Eqs. (8.30)-(8.31)",
    review="equation_read",
    relation="background",
    note=(
        "Establishes adjustment by the centered controls and their "
        "least-squares calibration."
    ),
)
@_scientific_method(
    "uncertis.control_variate_normal_mean",
    operation="measurement.variance_reduction.control_variate_mean",
)
def control_variate_normal_mean(
    function: Integrand,
    controls: Sequence[Integrand],
    control_means: Sequence[float],
    dimension: int,
    samples: int,
    *,
    seed: int | RandomStream | None = None,
) -> ControlVariateMean:
    """Estimate ``E f(Z)`` with controls of known mean and fitted coefficients.

    The coefficient vector is ``S_hh^-1 s_hf`` from the sample covariances of
    the same draws, so the estimate is biased by order ``1 / N`` and its
    standard error is slightly optimistic (derived here, EQ-MEAS-DES-037).

    Args:
        function: Integrand of a point of ``dimension`` coordinates.
        controls: Control functions of the same point.
        control_means: Their exact expectations under ``N(0, I)``.
        dimension: Dimension of ``Z``.
        samples: Number of draws, more than the number of controls plus one.
        seed: Integer seed or stream.

    Returns:
        The adjusted estimate, its standard error and the diagnostics.

    Raises:
        TypeError: If a function is not callable.
        ValueError: For mismatched lengths, too few samples or controls with
            a singular sample covariance.

    Equation:
        [EQ-MEAS-DES-037].

    References:
        [REF-OWEN-2013].

    """
    _callable(function, "function")
    funcs = tuple(controls)
    for item in funcs:
        _callable(item, "control")
    means = tuple(require_finite_real(m, name="control mean") for m in control_means)
    q = len(funcs)
    if q == 0 or len(means) != q:
        raise ValueError("provide one control mean for each of at least one control")
    d = _dimension(dimension)
    n = _count(samples, "samples", minimum=q + 2)
    draws = _standard_normal_draws(resolve_stream(seed), n, d)
    values = [_value(function, z) for z in draws]
    table = [
        tuple(_value(c, z) - m for c, m in zip(funcs, means, strict=True))
        for z in draws
    ]
    mean_value = math.fsum(values) / n
    centre = [math.fsum(row[j] for row in table) / n for j in range(q)]
    scale = 1.0 / (n - 1)
    h: Matrix = tuple(
        tuple(
            scale
            * math.fsum((row[i] - centre[i]) * (row[j] - centre[j]) for row in table)
            for j in range(q)
        )
        for i in range(q)
    )
    cross = tuple(
        scale
        * math.fsum(
            (v - mean_value) * (row[j] - centre[j])
            for v, row in zip(values, table, strict=True)
        )
        for j in range(q)
    )
    try:
        beta = cholesky_solve(cholesky(h), cross)
    except ValueError as error:
        raise ValueError("the controls have a singular sample covariance") from error
    adjusted = [v - dot(beta, row) for v, row in zip(values, table, strict=True)]
    value, error_adjusted = _mean_and_error(adjusted)
    plain_value, plain_error = _mean_and_error(values)
    raw = statistics.variance(values)
    ratio = statistics.variance(adjusted) / raw if raw > 0.0 else 1.0
    return ControlVariateMean(
        value, error_adjusted, beta, plain_value, plain_error, ratio, n
    )


# ---------------------------------------------------------------------------
# Importance sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportanceSamplingMean:
    """Plain and self-normalised importance-sampling estimates.

    Args:
        value: Self-normalised estimate ``sum(w g) / sum(w)``.
        standard_error: ``sqrt(sum w^2 (g - value)^2) / sum(w)``.
        plain_value: Unbiased ``mean(w g)``.
        plain_standard_error: ``sd(w g) / sqrt(N)``.
        effective_sample_size: ``(sum w)^2 / sum w^2``.
        weights: The importance weights ``phi(x) / q(x)``.
        samples: ``N``.

    References:
        [EQ-MEAS-DES-038].

    """

    value: float
    standard_error: float
    plain_value: float
    plain_standard_error: float
    effective_sample_size: float
    weights: tuple[float, ...]
    samples: int


@_equation("EQ-MEAS-DES-038")
@_source(
    "REF-OWEN-2013",
    where="Section 9.1, Eq. (9.3) and Theorem 9.1",
    review="equation_read",
    relation="background",
    note=(
        "Gives the arithmetic average of the forward outputs times the "
        "target-to-proposal ratio, with normal densities in this "
        "implementation."
    ),
)
@_scientific_method(
    "uncertis.importance_sampling_normal_mean",
    operation="numerics.integration.normal_expectation",
)
def importance_sampling_normal_mean(
    function: Integrand,
    dimension: int,
    samples: int,
    *,
    shift: float | Sequence[float] = 0.0,
    scale: float | Sequence[float] = 1.0,
    seed: int | RandomStream | None = None,
) -> ImportanceSamplingMean:
    """Estimate ``E f(Z)``, ``Z ~ N(0, I)``, with a diagonal normal proposal.

    Draws ``x = m + s e`` with ``e`` the draws of :func:`plain_normal_mean`
    on the same stream, weights ``w = phi(x) / q(x)`` with
    ``ln w = sum(-x^2 / 2 + ln s + e^2 / 2)``. With the nominal proposal
    (``m = 0``, ``s = 1``) every weight is exactly one and both estimates
    equal the plain Monte Carlo mean (derived here, EQ-MEAS-DES-038).

    Args:
        function: Integrand of a point of ``dimension`` coordinates.
        dimension: Dimension of ``Z``.
        samples: Number of draws (at least two).
        shift: Proposal mean ``m`` (a scalar or one value per coordinate).
        scale: Proposal standard deviation ``s > 0`` (a scalar or a vector).
        seed: Integer seed or stream.

    Returns:
        Both estimates, their standard errors, the effective sample size
        and the weights.

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: For an invalid argument, a non-positive scale, a weight
            that is not finite or all-zero weights.

    Equation:
        [EQ-MEAS-DES-038].

    References:
        [REF-OWEN-2013].

    """
    _callable(function, "function")
    d = _dimension(dimension)
    n = _count(samples, "samples", minimum=2)
    mean = _vector_argument(shift, d, "shift")
    sd = _vector_argument(scale, d, "scale")
    if any(s <= 0.0 for s in sd):
        raise ValueError("scale must be positive")
    draws = _standard_normal_draws(resolve_stream(seed), n, d)
    weights: list[float] = []
    values: list[float] = []
    for e in draws:
        x = tuple(m + s * v for m, s, v in zip(mean, sd, e, strict=True))
        log_w = math.fsum(
            -0.5 * xk * xk + math.log(s) + 0.5 * v * v
            for xk, s, v in zip(x, sd, e, strict=True)
        )
        weights.append(math.exp(log_w))
        values.append(_value(function, x))
    if any(not math.isfinite(w) for w in weights):
        raise ValueError("an importance weight is not finite")
    total = math.fsum(weights)
    if total <= 0.0:
        raise ValueError("the importance weights sum to zero")
    contributions = [w * v for w, v in zip(weights, values, strict=True)]
    plain, plain_error = _mean_and_error(contributions)
    ratio = math.fsum(contributions) / total
    squares = math.fsum(w * w for w in weights)
    spread = math.fsum(
        (w * (v - ratio)) ** 2 for w, v in zip(weights, values, strict=True)
    )
    return ImportanceSamplingMean(
        value=ratio,
        standard_error=math.sqrt(spread) / total,
        plain_value=plain,
        plain_standard_error=plain_error,
        effective_sample_size=total * total / squares,
        weights=tuple(weights),
        samples=n,
    )


# ---------------------------------------------------------------------------
# Error study over seeds
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReductionErrorRow:
    """Error of one estimator over repetitions.

    Args:
        name: Estimator name.
        repetitions: Number of repetitions.
        bias: Mean error against the exact value.
        bias_mcse: ``sd(error) / sqrt(repetitions)``.
        rmse: ``sqrt(mean(error^2))``.
        mean_standard_error: Mean of the reported standard errors.

    References:
        [EQ-MEAS-DES-040].

    """

    name: str
    repetitions: int
    bias: float
    bias_mcse: float
    rmse: float
    mean_standard_error: float


@dataclass(frozen=True, slots=True)
class ReductionErrorStudy:
    """Errors of several estimators against an exact value.

    Args:
        rows: One row per estimator, in the order given.
        exact: The exact value.

    References:
        [EQ-MEAS-DES-040].

    """

    rows: tuple[ReductionErrorRow, ...]
    exact: float

    @_equation("EQ-MEAS-DES-040")
    def row(self, name: str) -> ReductionErrorRow:
        """Return the row of an estimator by name.

        Args:
            name: Estimator name.

        Returns:
            The row.

        Raises:
            KeyError: If no estimator has that name.

        References:
            [EQ-MEAS-DES-040]. No mathematical equation is evaluated.

        """
        for item in self.rows:
            if item.name == name:
                return item
        raise KeyError(name)

    @_equation("EQ-MEAS-DES-040")
    def rmse_ratio(self, numerator: str, denominator: str) -> float:
        """Return ``rmse(numerator) / rmse(denominator)``.

        Args:
            numerator: Estimator name.
            denominator: Estimator name.

        Returns:
            The ratio of root-mean-square errors, a measurement at the
            stated budget and seeds.

        Raises:
            KeyError: If a name is unknown.
            ValueError: If the denominator error is zero.

        References:
            [EQ-MEAS-DES-040]. Evaluates the ratio of two RMSE values.

        """
        bottom = self.row(denominator).rmse
        if bottom == 0.0:
            raise ValueError("the denominator error is zero")
        return self.row(numerator).rmse / bottom


@_equation("EQ-MEAS-DES-040")
@_source(
    "REF-OWEN-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The source discusses Monte Carlo error and variance reductions, but a "
        "source passage for this exact-reference multi-estimator study was not "
        "found."
    ),
)
@_scientific_method(
    "uncertis.reduction_error_study",
    operation="numerics.integration.estimator_error_study",
)
def reduction_error_study(
    estimators: Mapping[str, Callable[[RandomStream], tuple[float, float]]],
    exact: float,
    *,
    repetitions: int = 50,
    seed: int | RandomStream | None = 0,
) -> ReductionErrorStudy:
    """Measure the error of named estimators against an exact value over seeds.

    Each estimator takes a stream and returns ``(value, standard_error)``;
    repetition ``r`` of estimator ``name`` uses the stream
    ``seed / "estimator" / name / "repetition" / r``, so the estimators are
    independent of one another. The comparison is fair only at equal
    evaluation budgets, which the caller fixes (derived here, EQ-MEAS-DES-040).

    Args:
        estimators: Name to estimator.
        exact: The exact expectation.
        repetitions: Repetitions per estimator (at least two).
        seed: Integer seed or stream.

    Returns:
        One row per estimator.

    Raises:
        ValueError: For no estimators, fewer than two repetitions or a
            non-finite exact value.

    Equation:
        [EQ-MEAS-DES-040].

    References:
        [REF-OWEN-2013].

    """
    if not estimators:
        raise ValueError("provide at least one estimator")
    truth = require_finite_real(exact, name="exact")
    reps = _count(repetitions, "repetitions", minimum=2)
    root = resolve_stream(seed)
    rows: list[ReductionErrorRow] = []
    for name, estimator in estimators.items():
        errors: list[float] = []
        reported: list[float] = []
        for r in range(reps):
            value, error = estimator(root.child("estimator", name, "repetition", r))
            errors.append(value - truth)
            reported.append(error)
        rows.append(
            ReductionErrorRow(
                name=name,
                repetitions=reps,
                bias=math.fsum(errors) / reps,
                bias_mcse=statistics.stdev(errors) / math.sqrt(reps),
                rmse=math.sqrt(math.fsum(e * e for e in errors) / reps),
                mean_standard_error=math.fsum(reported) / reps,
            )
        )
    return ReductionErrorStudy(tuple(rows), truth)
