"""Profile-likelihood adapter, robust fusion and simulation-based calibration.

Three checks that a fused or inferred result needs beyond the point estimate
and its covariance (work package 11):

- a profile-likelihood adapter on top of
  :func:`uncertis.inverse.identification.profile.profile_likelihood`: one
  parameter is profiled over a grid with the others re-optimized, the
  likelihood-ratio interval is read from the profile, a Wald interval from
  the numerical Hessian is returned beside it, and a flatness diagnostic
  separates an identified parameter from a practically non-identifiable one
  (the profile rises but does not cross the threshold inside the grid) and
  from a flat profile (a structural candidate, as for a sensor offset added
  to a physical intercept) [EQ-MEAS-FUS-015];
- robust fusion of independent laboratory estimates with a declared error
  model, either a Student ``t`` law with fixed degrees of freedom or a
  two-component scale mixture, by expectation-maximization (iteratively
  reweighted least squares); an outlying laboratory is downweighted, and
  with no outlier the result stays within a derived bound of generalized
  least squares [EQ-MEAS-FUS-016];
- simulation-based calibration of a Bayesian posterior (Talts et al.): the
  rank of a prior draw among posterior draws is uniform when the posterior
  is correct; a chi-square test of the binned ranks and two standardized
  moment statistics flag a wrong one [EQ-MEAS-FUS-017].

Not provided: correlated laboratory errors. A robust model with an
estimated degrees-of-freedom parameter is in
:mod:`uncertis.measurement.estimation.fusion_student_t` and the rank-based SBC
diagnostics for vector parameters are in
:mod:`uncertis.measurement.inference.sbc_vector`.

References:
    [EQ-MEAS-FUS-015], [EQ-MEAS-FUS-016], [EQ-MEAS-FUS-017],
    [REF-RAUE-ETAL-2009], [REF-LANGE-LITTLE-TAYLOR-1989],
    [REF-DEMPSTER-LAIRD-RUBIN-1977], [REF-TALTS-ETAL-2018].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.core._checks import known_number
from uncertis.inverse.identification.profile import profile_interval, profile_likelihood
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "ProfileAdapterResult",
    "RobustFusion",
    "SbcResult",
    "conjugate_normal_sbc",
    "numerical_hessian",
    "profile_adapter",
    "robust_fusion",
    "sbc_from_ranks",
    "simulation_based_calibration",
]

_NORMAL = NormalDist()


# ------------------------------------------------------------ profile adapter


@dataclass(frozen=True)
class ProfileAdapterResult:
    """Profile likelihood of one parameter with its diagnostics.

    Args:
        index: Profiled coordinate.
        estimate: The supplied estimate.
        grid: Grid values of the profiled parameter.
        profile_nll: Profile negative log-likelihood per grid point.
        likelihood_ratio: ``2 (profile - minimum)`` per grid point.
        level: Nominal level of the intervals.
        threshold: ``chi2_{1, level}`` quantile.
        lower: Lower endpoint of the likelihood-ratio interval, or ``None``.
        upper: Upper endpoint, or ``None``.
        lower_status: ``"bounded"``, ``"unbounded_within_grid"`` or
            ``"undetermined_nonfinite"``.
        upper_status: Same for the upper side.
        connected: ``False`` if grid points outside the reported component
            are also below the threshold (multimodality).
        flatness: Largest finite likelihood ratio on the grid.
        flat_tolerance: Relative flatness threshold used.
        classification: ``"identified"``, ``"practically_nonidentifiable"``
            (a side of the interval is not bounded inside the grid) or
            ``"flat_profile"`` (the profile never exceeds
            ``flat_tolerance * threshold``).
        wald_standard_error: ``sqrt((H^-1)_ii)`` from the numerical Hessian
            of the negative log-likelihood, or ``None`` if it is not
            positive definite.
        wald_lower: ``estimate - z se`` or ``None``.
        wald_upper: ``estimate + z se`` or ``None``.
        all_converged: Whether every nuisance optimization converged.
        improved_estimate_found: Whether a profile value fell below the
            supplied estimate's value (the estimate is not the minimum).

    References:
        [EQ-MEAS-FUS-015], [REF-RAUE-ETAL-2009].

    """

    index: int
    estimate: Vector
    grid: Vector
    profile_nll: Vector
    likelihood_ratio: Vector
    level: float
    threshold: float
    lower: float | None
    upper: float | None
    lower_status: str
    upper_status: str
    connected: bool
    flatness: float
    flat_tolerance: float
    classification: str
    wald_standard_error: float | None
    wald_lower: float | None
    wald_upper: float | None
    all_converged: bool
    improved_estimate_found: bool


@_equation("EQ-MEAS-FUS-015")
@_source("REF-RAUE-ETAL-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.profile_likelihood_sbc.numerical_hessian",
    operation="numerics.derivative.second_derivative_matrix",
)
def numerical_hessian(
    function: Callable[[Vector], float],
    point: Sequence[float],
    *,
    relative_step: float = 1e-4,
) -> Matrix:
    """Return the Hessian of a scalar function by central differences.

    The step of coordinate ``i`` is ``relative_step (1 + |x_i|)``. For a
    quadratic function the result is exact up to rounding.

    Args:
        function: ``theta -> float``.
        point: Evaluation point.
        relative_step: Relative step, positive.

    Returns:
        The symmetric ``n x n`` matrix of second derivatives.

    Raises:
        ValueError: If the point is empty or the step is not positive.

    Equation:
        [EQ-MEAS-FUS-015].

    References:
        [REF-RAUE-ETAL-2009]. The central second difference has error of
        order the square of the step.

    """
    x = tuple(require_finite_real(v, name="point") for v in point)
    n = len(x)
    if n == 0:
        raise ValueError("point must not be empty")
    if not require_finite_real(relative_step, name="relative_step") > 0.0:
        raise ValueError("relative_step must be positive")
    h = [relative_step * (1.0 + abs(v)) for v in x]

    def shifted(shifts: dict[int, float]) -> float:
        """Evaluate the function at the point with some coordinates moved.

        References:
            [EQ-MEAS-FUS-015]. No mathematical equation is evaluated.

        """
        moved = list(x)
        for i, s in shifts.items():
            moved[i] += s
        return float(function(tuple(moved)))

    centre = shifted({})
    rows = [[0.0] * n for _ in range(n)]
    for i in range(n):
        rows[i][i] = (shifted({i: h[i]}) - 2.0 * centre + shifted({i: -h[i]})) / h[
            i
        ] ** 2
        for j in range(i + 1, n):
            value = (
                shifted({i: h[i], j: h[j]})
                - shifted({i: h[i], j: -h[j]})
                - shifted({i: -h[i], j: h[j]})
                + shifted({i: -h[i], j: -h[j]})
            ) / (4.0 * h[i] * h[j])
            rows[i][j] = value
            rows[j][i] = value
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-FUS-015")
@_source("REF-RAUE-ETAL-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.profile_adapter", operation="stats.inference.profile_likelihood_interval"
)
def profile_adapter(
    negative_log_likelihood: Callable[[Vector], float],
    estimate: Sequence[float],
    index: int,
    grid: Sequence[float],
    *,
    level: float = 0.95,
    flat_tolerance: float = 1e-3,
    lower: Sequence[float | None] | None = None,
    upper: Sequence[float | None] | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 400,
) -> ProfileAdapterResult:
    """Profile one parameter and report the interval and identifiability.

    ``nll_prof(t) = min over the other parameters of nll(theta)`` with
    ``theta_i = t`` is computed on ``grid`` by
    :func:`uncertis.inverse.identification.profile.profile_likelihood`; the
    interval is ``{t : 2 (nll_prof(t) - nll_min) <= chi2_{1, level}}``. A
    Wald interval from the numerical Hessian is returned for comparison; in
    a linear-Gaussian model the two coincide.

    A grid cannot prove structural non-identifiability: a profile that stays
    below ``flat_tolerance * threshold`` over the whole grid is a flat
    profile, a candidate for a structural cause that should be confirmed by
    the rank of the Jacobian.

    Args:
        negative_log_likelihood: ``theta -> float``, a true negative
            log-likelihood (not a penalized one).
        estimate: Maximum-likelihood estimate.
        index: Coordinate to profile.
        grid: Strictly increasing grid bracketing ``estimate[index]``.
        level: Confidence level in ``(0, 1)``.
        flat_tolerance: Relative flatness threshold in ``(0, 1)``.
        lower: Optional lower bounds of the parameters.
        upper: Optional upper bounds.
        tolerance: Gradient tolerance of the nuisance optimizations.
        max_iterations: Iteration limit of each optimization.

    Returns:
        The profile, the interval, the classification and the Wald interval.

    Raises:
        ValueError: If an option is out of range.

    Equation:
        [EQ-MEAS-FUS-015].

    References:
        [REF-RAUE-ETAL-2009]: a flat profile signals structural and a
        profile that rises without crossing the threshold signals practical
        non-identifiability.

    """
    lev = require_probability(level, name="level")
    flat = require_finite_real(flat_tolerance, name="flat_tolerance")
    if not 0.0 < flat < 1.0:
        raise ValueError("flat_tolerance must lie in (0, 1)")
    theta = tuple(require_finite_real(v, name="estimate") for v in estimate)
    result = profile_likelihood(
        negative_log_likelihood,
        theta,
        index,
        grid,
        lower=lower,
        upper=upper,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    interval = profile_interval(result, lev)
    ratios = [r for r in result.likelihood_ratio if math.isfinite(r)]
    flatness = max(ratios) if ratios else math.inf
    if flatness <= flat * interval.threshold:
        label = "flat_profile"
    elif interval.lower_status != "bounded" or interval.upper_status != "bounded":
        label = "practically_nonidentifiable"
    else:
        label = "identified"
    se: float | None
    try:
        hessian = numerical_hessian(negative_log_likelihood, theta)
        se = math.sqrt(inverse_spd(hessian)[index][index])
    except ValueError:
        se = None
    z = _NORMAL.inv_cdf(0.5 * (1.0 + lev))
    return ProfileAdapterResult(
        index=index,
        estimate=theta,
        grid=result.grid,
        profile_nll=result.profile_values,
        likelihood_ratio=result.likelihood_ratio,
        level=lev,
        threshold=interval.threshold,
        lower=interval.lower,
        upper=interval.upper,
        lower_status=interval.lower_status,
        upper_status=interval.upper_status,
        connected=interval.connected,
        flatness=flatness,
        flat_tolerance=flat,
        classification=label,
        wald_standard_error=se,
        wald_lower=None if se is None else theta[index] - z * se,
        wald_upper=None if se is None else theta[index] + z * se,
        all_converged=result.all_converged,
        improved_estimate_found=result.improved_estimate_found,
    )


# ------------------------------------------------------------- robust fusion


@dataclass(frozen=True)
class RobustFusion:
    """Robust common mean of independent laboratory estimates.

    Args:
        model: ``"student_t"`` or ``"mixture"``.
        estimate: Robust estimate of the common mean.
        standard_uncertainty: ``1 / sqrt(-l'')`` from the numerical second
            derivative of the marginal log-likelihood at the estimate, or
            ``None`` if that curvature is not negative.
        weights: Final weight of each laboratory relative to its declared
            variance (``1`` is full weight).
        outlier_probabilities: Posterior probability of the inflated
            component for each laboratory (mixture only).
        standardized_residuals: ``(y_i - estimate) / s_i``.
        gls_estimate: Weighted mean with weights ``1 / s_i^2``.
        gls_standard_uncertainty: ``1 / sqrt(sum 1 / s_i^2)``.
        dof: Degrees of freedom of the ``t`` model (``None`` for mixture).
        inflation: Variance inflation of the outlier component (mixture).
        contamination: Weight of the outlier component (mixture); the
            estimated value unless it was fixed.
        iterations: EM iterations used.
        converged: Whether the estimate moved by less than the tolerance.

    References:
        [EQ-MEAS-FUS-016].

    """

    model: str
    estimate: float
    standard_uncertainty: float | None
    weights: tuple[float, ...]
    outlier_probabilities: tuple[float, ...] | None
    standardized_residuals: tuple[float, ...]
    gls_estimate: float
    gls_standard_uncertainty: float
    dof: float | None
    inflation: float | None
    contamination: float | None
    iterations: int
    converged: bool


@_equation("EQ-MEAS-FUS-016")
def _weighted_mean(
    values: Sequence[float], variances: Sequence[float], weights: Sequence[float]
) -> float:
    """Return ``sum w y / s^2 / sum w / s^2``.

    Args:
        values: Estimates ``y_i``.
        variances: Declared variances ``s_i^2``.
        weights: Weights ``w_i``.

    Returns:
        The weighted mean.

    References:
        [EQ-MEAS-FUS-016].

    """
    num = math.fsum(
        w * y / v for w, y, v in zip(weights, values, variances, strict=True)
    )
    den = math.fsum(w / v for w, v in zip(weights, variances, strict=True))
    return num / den


@_equation("EQ-MEAS-FUS-016")
def _log_t(z: float, dof: float) -> float:
    """Return the log of the standard ``t`` density at ``z``.

    Args:
        z: Standardized value.
        dof: Degrees of freedom.

    Returns:
        ``log f_nu(z)``.

    References:
        [EQ-MEAS-FUS-016].

    """
    return (
        math.lgamma(0.5 * (dof + 1.0))
        - math.lgamma(0.5 * dof)
        - 0.5 * math.log(dof * math.pi)
        - 0.5 * (dof + 1.0) * math.log1p(z * z / dof)
    )


@_equation("EQ-MEAS-FUS-016")
def _log_mixture(z: float, contamination: float, inflation: float) -> float:
    """Return the log density of the two-component normal scale mixture.

    Args:
        z: Standardized value ``(y - mu) / s``.
        contamination: Weight ``pi`` of the inflated component.
        inflation: Variance factor ``kappa`` of that component.

    Returns:
        ``log[(1 - pi) phi(z) + pi phi(z / sqrt(kappa)) / sqrt(kappa)]``.

    References:
        [EQ-MEAS-FUS-016].

    """
    a = math.log1p(-contamination) - 0.5 * z * z if contamination < 1.0 else -math.inf
    b = (
        math.log(contamination) - 0.5 * z * z / inflation - 0.5 * math.log(inflation)
        if contamination > 0.0
        else -math.inf
    )
    top = max(a, b)
    return (
        top
        + math.log(math.exp(a - top) + math.exp(b - top))
        - 0.5 * math.log(2.0 * math.pi)
    )


@_equation("EQ-MEAS-FUS-016")
@_source("REF-DEMPSTER-LAIRD-RUBIN-1977", where=None, relation="background")
@_source("REF-LANGE-LITTLE-TAYLOR-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.robust_fusion", operation="measurement.fusion.robust_estimate"
)
def robust_fusion(
    estimates: Sequence[float],
    standard_uncertainties: Sequence[float],
    *,
    model: str = "student_t",
    dof: float = 4.0,
    inflation: float = 25.0,
    contamination: float | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 10000,
) -> RobustFusion:
    """Fuse independent estimates of one quantity with a robust error model.

    Laboratory ``i`` reports ``y_i`` with declared standard uncertainty
    ``s_i`` and independent error. Two declared models:

    - ``"student_t"``: ``y_i ~ mu + s_i t_dof``. The EM step gives the weight
      ``w_i = (dof + 1) / (dof + z_i^2)`` with ``z_i = (y_i - mu) / s_i``.
    - ``"mixture"``: ``y_i ~ (1 - pi) N(mu, s_i^2) + pi N(mu, inflation
      s_i^2)``; the weight is ``(1 - g_i) + g_i / inflation`` with ``g_i`` the
      posterior probability of the inflated component, and ``pi`` is
      estimated as the mean of ``g_i`` unless ``contamination`` fixes it.

    The mean is the weighted mean with weights ``w_i / s_i^2``; with all
    weights equal to one this is generalized least squares. The standard
    uncertainty comes from the numerical curvature of the marginal
    log-likelihood and is asymptotic.

    Args:
        estimates: Laboratory estimates.
        standard_uncertainties: Declared positive standard uncertainties.
        model: ``"student_t"`` or ``"mixture"``.
        dof: Degrees of freedom of the ``t`` model, positive.
        inflation: Variance factor of the outlier component, above one.
        contamination: Fixed ``pi`` in ``[0, 1)``, or ``None`` to estimate
            it from a start of 0.1 (capped at 0.5).
        tolerance: Absolute change of the estimate that ends the iteration,
            relative to the smallest declared uncertainty.
        max_iterations: Iteration limit.

    Returns:
        The robust estimate, weights and the generalized-least-squares
        comparison.

    Raises:
        ValueError: If the inputs are inconsistent or an option is invalid.

    Equation:
        [EQ-MEAS-FUS-016].

    References:
        [REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977]. The
        error model is a declaration, not something the data prove.

    """
    y = tuple(require_finite_real(v, name="estimates") for v in estimates)
    s = tuple(
        require_finite_real(v, name="standard_uncertainties")
        for v in standard_uncertainties
    )
    if len(y) < 3 or len(y) != len(s):
        raise ValueError("need at least three estimates with one uncertainty each")
    if any(v <= 0.0 for v in s):
        raise ValueError("standard uncertainties must be positive")
    if model not in ("student_t", "mixture"):
        raise ValueError("model must be 'student_t' or 'mixture'")
    nu = require_finite_real(dof, name="dof")
    kappa = require_finite_real(inflation, name="inflation")
    if not nu > 0.0:
        raise ValueError("dof must be positive")
    if not kappa > 1.0:
        raise ValueError("inflation must exceed one")
    fixed = contamination
    if (
        fixed is not None
        and not 0.0 <= require_finite_real(fixed, name="contamination") < 1.0
    ):
        raise ValueError("contamination must lie in [0, 1)")
    var = tuple(v * v for v in s)
    n = len(y)
    gls = _weighted_mean(y, var, (1.0,) * n)
    gls_u = 1.0 / math.sqrt(math.fsum(1.0 / v for v in var))
    mu = gls
    pi = 0.1 if fixed is None else fixed

    def expectation(
        centre: float, weight: float
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the E-step weights and outlier probabilities at a mean.

        References:
            [EQ-MEAS-FUS-016]. No mathematical equation is evaluated.

        """
        zs = [(yi - centre) / si for yi, si in zip(y, s, strict=True)]
        if model == "student_t":
            return tuple((nu + 1.0) / (nu + zi * zi) for zi in zs), ()
        gs = []
        for zi in zs:
            a = (1.0 - weight) * math.exp(-0.5 * zi * zi)
            b = weight * math.exp(-0.5 * zi * zi / kappa) / math.sqrt(kappa)
            gs.append(b / (a + b) if a + b > 0.0 else 1.0)
        return tuple((1.0 - g) + g / kappa for g in gs), tuple(gs)

    converged = False
    used = 0
    step_scale = min(s)
    for _ in range(max_iterations):
        used += 1
        weights, gammas = expectation(mu, pi)
        if model == "mixture" and fixed is None:
            pi = min(0.5, math.fsum(gammas) / n)
        new = _weighted_mean(y, var, weights)
        moved = abs(new - mu)
        mu = new
        if moved <= tolerance * step_scale:
            converged = True
            break
    weights, gammas = expectation(mu, pi)
    z = [(yi - mu) / si for yi, si in zip(y, s, strict=True)]

    def loglik(centre: float) -> float:
        """Return the marginal log-likelihood of the common mean.

        References:
            [EQ-MEAS-FUS-016]. No mathematical equation is evaluated.

        """
        total = 0.0
        for yi, si in zip(y, s, strict=True):
            zi = (yi - centre) / si
            density = (
                _log_t(zi, nu) if model == "student_t" else _log_mixture(zi, pi, kappa)
            )
            total += density - math.log(si)
        return total

    h = 1e-3 * step_scale
    curvature = (loglik(mu + h) - 2.0 * loglik(mu) + loglik(mu - h)) / (h * h)
    u = 1.0 / math.sqrt(-curvature) if curvature < 0.0 else None
    return RobustFusion(
        model=model,
        estimate=mu,
        standard_uncertainty=u,
        weights=weights,
        outlier_probabilities=gammas if model == "mixture" else None,
        standardized_residuals=tuple(z),
        gls_estimate=gls,
        gls_standard_uncertainty=gls_u,
        dof=nu if model == "student_t" else None,
        inflation=kappa if model == "mixture" else None,
        contamination=pi if model == "mixture" else None,
        iterations=used,
        converged=converged,
    )


# ----------------------------------------------- simulation-based calibration


@dataclass(frozen=True)
class SbcResult:
    """Rank statistics of a simulation-based calibration run.

    Args:
        ranks: Rank of each prior draw among its posterior draws, in
            ``0 .. posterior_draws``.
        replications: Number of prior-data-posterior cycles.
        posterior_draws: Posterior draws ``S`` per cycle.
        bins: Number of equal-probability rank bins.
        counts: Ranks per bin.
        expected: Expected count per bin, ``replications / bins``.
        chi_square: ``sum (count - expected)^2 / expected``.
        dof: ``bins - 1``.
        p_value: Upper-tail chi-square probability.
        alpha: Significance level of the flag.
        flagged: ``p_value < alpha``.
        expected_count_ok: Whether ``expected >= 5``, the usual condition of
            the chi-square approximation.
        mean_z: Standardized mean of the normalized ranks (zero when the
            posterior is unbiased).
        spread_z: Standardized mean squared deviation of the normalized
            ranks from one half (positive for a U shape).
        patterns: Human-readable tags: ``"posterior_too_low"``,
            ``"posterior_too_high"``, ``"overconfident"`` (U-shaped ranks)
            or ``"underconfident"`` (hump-shaped ranks), each at
            ``|z| > 3``.
        ties: Number of cycles where a posterior draw equalled the prior
            draw (broken at random).

    References:
        [EQ-MEAS-FUS-017], [REF-TALTS-ETAL-2018].

    """

    ranks: tuple[int, ...]
    replications: int
    posterior_draws: int
    bins: int
    counts: tuple[int, ...]
    expected: float
    chi_square: float
    dof: int
    p_value: float
    alpha: float
    flagged: bool
    expected_count_ok: bool
    mean_z: float
    spread_z: float
    patterns: tuple[str, ...]
    ties: int


@_equation("EQ-MEAS-FUS-017")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 4.1, Theorem 1 and Algorithm 1",
    review="equation_read",
    relation="background",
    note=(
        "Gives the calibrated rank experiment for scalar projections. The "
        "function implements an omnibus test and diagnostic heuristics on those "
        "ranks."
    ),
)
@_scientific_method(
    "uncertis.profile_likelihood_sbc.simulation_based_calibration",
    operation="stats.inference.posterior_calibration_check",
)
def simulation_based_calibration(
    prior_draw: Callable[[random.Random], float],
    simulate: Callable[[float, random.Random], Any],
    posterior_draws: Callable[[Any, random.Random, int], Sequence[float]],
    *,
    replications: int,
    draws: int,
    bins: int,
    seed: int | RandomStream,
    alpha: float = 0.01,
) -> SbcResult:
    """Run simulation-based calibration for a scalar parameter.

    For each replication a parameter is drawn from the prior, data are
    simulated from it, ``draws`` posterior draws are generated for those
    data, and the rank ``#{posterior draws < prior draw}`` is recorded (ties
    are broken uniformly at random, so the ranks stay uniform for a
    discrete parameter). If the posterior sampler is correct for the prior
    and the simulator, the rank is uniform on ``0 .. draws`` exactly. The
    ranks are binned into ``bins`` equal-probability classes and tested with
    a chi-square statistic, and two standardized moments of the normalized
    ranks name the direction of a failure.

    Args:
        prior_draw: ``rng -> theta`` drawing from the prior.
        simulate: ``(theta, rng) -> data``.
        posterior_draws: ``(data, rng, count) -> sequence of draws``.
        replications: Number of cycles.
        draws: Posterior draws per cycle, ``S``; ``S + 1`` must be a
            multiple of ``bins``.
        bins: Number of rank bins, at least 2.
        seed: Root seed or stream.
        alpha: Significance level of the flag, in ``(0, 1)``.

    Returns:
        The ranks, the bin counts, the test and the shape tags.

    Raises:
        ValueError: If the sizes are not positive integers, ``S + 1`` is not
            a multiple of ``bins``, or the sampler returns the wrong number
            of draws.

    Equation:
        [EQ-MEAS-FUS-017].

    References:
        [REF-TALTS-ETAL-2018]. A passed test is necessary, not sufficient,
        for a correct posterior, and it validates the sampler against the
        stated prior and simulator only.

    """
    for name, value in (
        ("replications", replications),
        ("draws", draws),
        ("bins", bins),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if bins < 2 or (draws + 1) % bins != 0:
        raise ValueError("bins must be at least 2 and divide draws + 1")
    a = require_probability(alpha, name="alpha")
    stream = resolve_stream(seed)
    rng = stream.child("sbc").generator()
    ranks: list[int] = []
    ties = 0
    for _ in range(replications):
        theta = float(prior_draw(rng))
        data = simulate(theta, rng)
        sample = [float(v) for v in posterior_draws(data, rng, draws)]
        if len(sample) != draws:
            raise ValueError("the posterior sampler must return `draws` values")
        for number in (theta, *sample):
            known_number(number, "a prior or posterior draw")
        below = sum(1 for v in sample if v < theta)
        equal = sum(1 for v in sample if v == theta)
        if equal:
            ties += 1
            below += rng.randint(0, equal)
        ranks.append(below)
    return sbc_from_ranks(ranks, draws=draws, bins=bins, alpha=a, ties=ties)


@_equation("EQ-MEAS-FUS-017")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 4.1, Theorem 1 and Algorithm 1",
    review="equation_read",
    relation="background",
    note=(
        "Identifies the discrete uniform histogram null. The Pearson test and "
        "the moment-based failure tags are beyond Algorithm 1."
    ),
)
@_scientific_method(
    "uncertis.sbc_from_ranks", operation="stats.inference.posterior_calibration_check"
)
def sbc_from_ranks(
    ranks: Sequence[int],
    *,
    draws: int,
    bins: int,
    alpha: float = 0.01,
    ties: int = 0,
) -> SbcResult:
    """Summarize SBC ranks with the chi-square test and the moment tags.

    Args:
        ranks: Ranks in ``0 .. draws``, one per replication.
        draws: Posterior draws ``S`` per cycle; ``S + 1`` must be a multiple
            of ``bins``.
        bins: Number of equal-probability rank bins, at least 2.
        alpha: Significance level of the flag, in ``(0, 1)``.
        ties: Number of cycles with tied draws, carried into the result.

    Returns:
        The bin counts, the test and the shape tags.

    Raises:
        ValueError: If the sizes are invalid or a rank is out of range.

    Equation:
        [EQ-MEAS-FUS-017].

    References:
        [REF-TALTS-ETAL-2018].

    """
    if bins < 2 or draws < 1 or (draws + 1) % bins != 0:
        raise ValueError("bins must be at least 2 and divide draws + 1")
    if not ranks or any(r < 0 or r > draws for r in ranks):
        raise ValueError("ranks must be a non-empty sequence in 0 .. draws")
    a = require_probability(alpha, name="alpha")
    replications = len(ranks)
    width = (draws + 1) // bins
    counts = [0] * bins
    for r in ranks:
        counts[r // width] += 1
    expected = replications / bins
    chi = math.fsum((c - expected) ** 2 / expected for c in counts)
    p_value = float(ChiSquare(bins - 1).sf(chi))
    # Exact moments of u = (r + 1/2) / (S + 1) for r uniform on 0 .. S.
    levels = [(r + 0.5) / (draws + 1) for r in range(draws + 1)]
    var_u = math.fsum((u - 0.5) ** 2 for u in levels) / (draws + 1)
    squares = [(u - 0.5) ** 2 for u in levels]
    mean_sq = math.fsum(squares) / (draws + 1)
    var_sq = math.fsum((q - mean_sq) ** 2 for q in squares) / (draws + 1)
    obs = [(r + 0.5) / (draws + 1) for r in ranks]
    mean_z = (math.fsum(obs) / replications - 0.5) / math.sqrt(var_u / replications)
    spread_z = (
        math.fsum((u - 0.5) ** 2 for u in obs) / replications - mean_sq
    ) / math.sqrt(var_sq / replications)
    tags = []
    if mean_z > 3.0:
        tags.append("posterior_too_low")
    if mean_z < -3.0:
        tags.append("posterior_too_high")
    if spread_z > 3.0:
        tags.append("overconfident")
    if spread_z < -3.0:
        tags.append("underconfident")
    return SbcResult(
        ranks=tuple(int(r) for r in ranks),
        replications=replications,
        posterior_draws=draws,
        bins=bins,
        counts=tuple(counts),
        expected=expected,
        chi_square=chi,
        dof=bins - 1,
        p_value=p_value,
        alpha=a,
        flagged=p_value < a,
        expected_count_ok=expected >= 5.0,
        mean_z=mean_z,
        spread_z=spread_z,
        patterns=tuple(tags),
        ties=ties,
    )


@_equation("EQ-MEAS-FUS-017")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 2.5, Eq. (2.10)",
    review="locator_checked",
    relation="background",
    note=(
        "Matches the scalar Gaussian update with known noise variance. The rank "
        "calibration and its decision rule come from other sources."
    ),
)
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 4.1, Theorem 1 and Algorithm 1",
    review="equation_read",
    relation="background",
    note=(
        "Gives the prior-truth rank procedure used by this scalar test. The "
        "Gaussian conjugate posterior simulation is supplied separately."
    ),
)
@_scientific_method(
    "uncertis.conjugate_normal_sbc",
    operation="stats.inference.simulation_based_calibration",
)
def conjugate_normal_sbc(
    *,
    prior_mean: float,
    prior_sd: float,
    noise_sd: float,
    observations: int,
    replications: int,
    draws: int,
    bins: int,
    seed: int | RandomStream,
    posterior_sd_factor: float = 1.0,
    posterior_shift: float = 0.0,
    alpha: float = 0.01,
) -> SbcResult:
    """Run SBC for the conjugate normal model with known noise.

    ``theta ~ N(m0, t0^2)``, ``y_i | theta ~ N(theta, s^2)`` for
    ``n = observations`` readings. The exact posterior is
    ``N(m_n, v_n)`` with precision ``1 / v_n = 1 / t0^2 + n / s^2`` and mean
    ``v_n (m0 / t0^2 + sum y_i / s^2)``. The sampler draws from it with the
    standard deviation multiplied by ``posterior_sd_factor`` and the mean
    moved by ``posterior_shift`` posterior standard deviations; the defaults
    are the correct posterior, and any other value is a deliberately wrong
    one that the rank test should flag.

    Args:
        prior_mean: Prior mean ``m0``.
        prior_sd: Prior standard deviation ``t0``, positive.
        noise_sd: Noise standard deviation ``s``, positive.
        observations: Readings per replication.
        replications: Number of cycles.
        draws: Posterior draws per cycle (``draws + 1`` divisible by
            ``bins``).
        bins: Number of rank bins.
        seed: Root seed or stream.
        posterior_sd_factor: Factor on the posterior standard deviation,
            positive; ``1`` is correct.
        posterior_shift: Shift of the posterior mean in posterior standard
            deviations; ``0`` is correct.
        alpha: Significance level of the flag.

    Returns:
        The SBC result.

    Raises:
        ValueError: If a scale is not positive or the sizes are invalid.

    Equation:
        [EQ-MEAS-FUS-017].

    References:
        [REF-TALTS-ETAL-2018], [REF-GELMAN-ETAL-2013].

    """
    m0 = require_finite_real(prior_mean, name="prior_mean")
    t0 = require_finite_real(prior_sd, name="prior_sd")
    s = require_finite_real(noise_sd, name="noise_sd")
    factor = require_finite_real(posterior_sd_factor, name="posterior_sd_factor")
    shift = require_finite_real(posterior_shift, name="posterior_shift")
    if not (t0 > 0.0 and s > 0.0 and factor > 0.0):
        raise ValueError("scales and the factor must be positive")
    if (
        isinstance(observations, bool)
        or not isinstance(observations, int)
        or observations < 1
    ):
        raise ValueError("observations must be a positive integer")
    n = observations
    precision = 1.0 / (t0 * t0) + n / (s * s)
    post_sd = math.sqrt(1.0 / precision)

    def prior(rng: random.Random) -> float:
        """Draw the parameter from the prior.

        References:
            [EQ-MEAS-FUS-017]. No mathematical equation is evaluated.

        """
        return rng.gauss(m0, t0)

    def simulate(theta: float, rng: random.Random) -> float:
        """Return the sum of ``n`` readings, which is sufficient for ``theta``.

        References:
            [EQ-MEAS-FUS-017]. No mathematical equation is evaluated.

        """
        return math.fsum(rng.gauss(theta, s) for _ in range(n))

    def posterior(total: float, rng: random.Random, count: int) -> list[float]:
        """Draw from the (possibly distorted) conjugate posterior.

        References:
            [EQ-MEAS-FUS-017]. No mathematical equation is evaluated.

        """
        centre = (m0 / (t0 * t0) + total / (s * s)) / precision + shift * post_sd
        return [rng.gauss(centre, factor * post_sd) for _ in range(count)]

    return simulation_based_calibration(
        prior,
        simulate,
        posterior,
        replications=replications,
        draws=draws,
        bins=bins,
        seed=seed,
        alpha=alpha,
    )
