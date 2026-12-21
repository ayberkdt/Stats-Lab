"""Scientific interpretation checks for measured data.

A calibrated observation becomes a scientific statement only after a model,
an interval and a decision margin are chosen. This module collects the
checks that keep that step honest, each reproducible from a closed form or a
certified value:

- regression dilution: a noisy regressor attenuates the slope by the
  reliability ratio, and SIMEX extrapolation recovers part of the bias with
  a modelling-dependent extrapolant that is reported with its sensitivity
  [EQ-MEAS-INT-001];
- equivalence versus non-significance: a large two-sided p-value is not
  evidence of equivalence, the two one-sided tests (TOST) and the
  ``1 - 2 alpha`` interval are [EQ-MEAS-INT-002];
- simultaneous bands: the pointwise constant ``1.96`` covers a whole smooth
  curve far less often than ``0.95``, a max-statistic constant does
  [EQ-MEAS-INT-003];
- a prior that dominates the data: the Gaussian update on the log odds
  ratio with the prior weight stated next to the posterior
  [EQ-MEAS-INT-004];
- the difference of two measured values with its standard uncertainty and
  significance, and the atomic weight of a two-isotope element
  [EQ-MEAS-INT-005];
- linear least squares by column-scaled Householder QR or SVD, with the log
  relative error (LRE) against certified values, and the normal-equations
  route kept only to show what it loses [EQ-MEAS-INT-006].

Functional analysis, mixed-model and meta-analysis estimands, model
validation records and interpretation reports are not in this module;
the records and reports are in
:mod:`uncertis.measurement.data.interpretation_reports` and meta-regression with
moderators is in :mod:`uncertis.measurement.comparison.meta_regression`.

References:
    [REF-FULLER-1987], [REF-CARROLL-ET-AL-2006], [REF-COOK-STEFANSKI-1994],
    [REF-SCHUIRMANN-1987], [REF-POSSOLO-2015], [REF-WOOLF-1955],
    [REF-NIST-STRD-LLS].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from operator import mul
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_solve,
    householder_qr,
    singular_value_decomposition,
    symmetric_eigen,
)
from uncertis.stats.distributions import Normal

__all__ = [
    "BandCoverage",
    "DifferenceSignificance",
    "EquivalenceSummary",
    "GaussianUpdate",
    "LeastSquaresFit",
    "OddsRatioShrinkage",
    "SimexFit",
    "SimultaneousBand",
    "attenuated_slope",
    "difference_significance",
    "equivalence_from_summary",
    "gaussian_update",
    "isotope_atomic_weight",
    "isotope_atomic_weight_uncertainty",
    "joint_coverage",
    "least_squares_fit",
    "log_relative_error",
    "pointwise_constant",
    "prior_from_reduction_range",
    "reliability_ratio",
    "sceptical_odds_ratio",
    "simex_extrapolate",
    "simex_sensitivity",
    "simex_slope",
    "simultaneous_constant",
]

_STANDARD_NORMAL = Normal(0.0, 1.0)
_EIGENVALUE_FLOOR = 1e-12


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _real(value: float, name: str) -> float:
    """Validate a finite real number.

    Args:
        value: Value to validate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return require_finite_real(value, name=name)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive(value: float, name: str) -> float:
    """Validate a finite strictly positive real number.

    Args:
        value: Value to validate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If ``value`` is not strictly positive.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    result = _real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


# ------------------------------------------------- regression dilution


@_equation("EQ-MEAS-INT-001")
@_source("REF-CARROLL-ET-AL-2006", where=None, relation="background")
@_source("REF-FULLER-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.reliability_ratio", operation="measurement.data.regression_attenuation"
)
def reliability_ratio(var_x: float, var_u: float) -> float:
    """Return the reliability ratio of an error-prone regressor.

    Args:
        var_x: Variance of the true regressor, positive.
        var_u: Variance of the additive classical measurement error,
            non-negative.

    Returns:
        ``var_x / (var_x + var_u)``, the factor by which the naive slope
        is attenuated.

    Raises:
        ValueError: If ``var_x`` is not positive or ``var_u`` is negative.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-FULLER-1987], [REF-CARROLL-ET-AL-2006].

    """
    vx = _positive(var_x, "var_x")
    vu = _real(var_u, "var_u")
    if vu < 0.0:
        raise ValueError("var_u must be non-negative")
    return vx / (vx + vu)


@_equation("EQ-MEAS-INT-001")
@_source("REF-COOK-STEFANSKI-1994", where=None, relation="background")
@_source("REF-FULLER-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.attenuated_slope", operation="measurement.data.regression_attenuation"
)
def attenuated_slope(
    beta: float, var_x: float, var_u: float, lam: float = 0.0
) -> float:
    """Return the expected naive slope when extra error ``lam`` is added.

    Args:
        beta: True slope.
        var_x: Variance of the true regressor.
        var_u: Variance of the existing measurement error.
        lam: Multiple of ``var_u`` of extra independent error, ``lam >= -1``;
            ``lam = -1`` is the error-free regressor.

    Returns:
        ``beta var_x / (var_x + (1 + lam) var_u)``; it is the rational
        curve that SIMEX extrapolates, and equals ``beta`` at ``lam = -1``.

    Raises:
        ValueError: If ``lam`` is below ``-1`` or the variances are invalid.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-COOK-STEFANSKI-1994], [REF-FULLER-1987].

    """
    b = _real(beta, "beta")
    vx = _positive(var_x, "var_x")
    vu = _real(var_u, "var_u")
    extra = _real(lam, "lam")
    if vu < 0.0 or extra < -1.0:
        raise ValueError("var_u must be non-negative and lam at least -1")
    return b * vx / (vx + (1.0 + extra) * vu)


@_equation("EQ-MEAS-INT-001")
@_source("REF-COOK-STEFANSKI-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.simex_extrapolate", operation="measurement.data.error_free_extrapolation"
)
def simex_extrapolate(
    lambdas: Sequence[float], estimates: Sequence[float], degree: int = 2
) -> float:
    """Extrapolate a SIMEX curve to ``lambda = -1`` by a polynomial.

    The polynomial of the given degree is fitted by least squares through
    Householder QR and evaluated at ``-1``. The choice of ``degree`` is a
    modelling assumption; the exact curve is rational, so no polynomial
    recovers the error-free slope exactly.

    Args:
        lambdas: Added-error multiples, at least ``degree + 1`` distinct
            values.
        estimates: Naive estimate at each multiple.
        degree: Polynomial degree, at least 1.

    Returns:
        The extrapolated estimate at ``lambda = -1``.

    Raises:
        ValueError: If the lengths differ, there are too few distinct
            multiples, or ``degree`` is below 1.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-COOK-STEFANSKI-1994].

    """
    xs = [_real(v, "lambdas") for v in lambdas]
    ys = [_real(v, "estimates") for v in estimates]
    if len(xs) != len(ys) or degree < 1 or len(set(xs)) < degree + 1:
        raise ValueError(
            "need matching lengths and at least degree + 1 distinct points"
        )
    design = tuple(tuple(x**k for k in range(degree + 1)) for x in xs)
    factor = householder_qr(design)
    if not factor.full_rank:
        raise ValueError("the extrapolation design is rank deficient")
    coefficients = factor.solve(tuple(ys))
    return math.fsum(c * (-1.0) ** k for k, c in enumerate(coefficients))


@_equation("EQ-MEAS-INT-001")
@_source("REF-COOK-STEFANSKI-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.simex_sensitivity",
    operation="measurement.interpretation.extrapolation_sensitivity",
)
def simex_sensitivity(
    lambdas: Sequence[float],
    estimates: Sequence[float],
    degrees: Sequence[int] = (1, 2, 3),
) -> dict[int, float]:
    """Return the SIMEX extrapolant for several polynomial degrees.

    Args:
        lambdas: Added-error multiples.
        estimates: Naive estimate at each multiple.
        degrees: Degrees to report.

    Returns:
        Mapping from degree to the estimate at ``lambda = -1``; the spread
        is the extrapolation uncertainty that a report must show.

    Raises:
        ValueError: If a degree cannot be fitted to the points.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-COOK-STEFANSKI-1994].

    """
    return {d: simex_extrapolate(lambdas, estimates, d) for d in degrees}


@dataclass(frozen=True)
class SimexFit:
    """SIMEX slope of a straight-line regression.

    Attributes:
        naive_slope: Least-squares slope on the observed regressor.
        lambdas: Added-error multiples used.
        simulated_slopes: Mean naive slope at each multiple.
        extrapolants: Estimate at ``lambda = -1`` for each polynomial
            degree tried.
        slope: Extrapolant of the requested degree.
        degree: Requested degree.
        replications: Simulated data sets per multiple.

    References:
        [EQ-MEAS-INT-001]. No mathematical equation is evaluated.

    """

    naive_slope: float
    lambdas: tuple[float, ...]
    simulated_slopes: tuple[float, ...]
    extrapolants: dict[int, float]
    slope: float
    degree: int
    replications: int


@_equation("EQ-MEAS-INT-001")
@_source("REF-FULLER-1987", where=None, relation="background")
def _ols_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """Return the least-squares slope of ``y`` on ``x`` with an intercept.

    Args:
        x: Regressor values.
        y: Response values.

    Returns:
        ``Sxy / Sxx`` from centred sums.

    Raises:
        ValueError: If ``x`` is constant.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-FULLER-1987].

    """
    n = len(x)
    mx = math.fsum(x) / n
    my = math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    if sxx == 0.0:
        raise ValueError("the regressor is constant")
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx


@_equation("EQ-MEAS-INT-001")
@_source("REF-CARROLL-ET-AL-2006", where=None, relation="background")
@_source("REF-COOK-STEFANSKI-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.simex_slope",
    operation="measurement.interpretation.errors_in_variables_slope",
)
def simex_slope(
    x: Sequence[float],
    y: Sequence[float],
    error_variance: float,
    *,
    lambdas: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    replications: int = 200,
    degree: int = 2,
    seed: int = 0,
) -> SimexFit:
    """Estimate a straight-line slope by simulation-extrapolation.

    For each multiple ``lambda`` the regressor receives extra Gaussian noise
    of variance ``lambda * error_variance``, the naive slope is averaged
    over ``replications`` draws, and the curve is extrapolated to
    ``lambda = -1``.

    Args:
        x: Observed (error-prone) regressor.
        y: Response.
        error_variance: Known variance of the measurement error of ``x``.
        lambdas: Added-error multiples; ``0.0`` is the naive fit.
        replications: Simulated data sets per positive multiple.
        degree: Degree of the reported extrapolant (degrees 1 to 3 are
            always listed when enough points exist).
        seed: Seed of the pseudo-random generator.

    Returns:
        The naive slope, the simulated curve and the extrapolants.

    Raises:
        ValueError: If lengths differ, ``replications`` is below 1 or the
            multiples are invalid.

    Equation:
        [EQ-MEAS-INT-001].

    References:
        [REF-COOK-STEFANSKI-1994], [REF-CARROLL-ET-AL-2006].

    """
    xs = [_real(v, "x") for v in x]
    ys = [_real(v, "y") for v in y]
    ev = _real(error_variance, "error_variance")
    if len(xs) != len(ys) or len(xs) < 3 or ev < 0.0 or replications < 1:
        raise ValueError("invalid sample sizes or error variance")
    grid = [_real(v, "lambdas") for v in lambdas]
    if any(v < 0.0 for v in grid):
        raise ValueError("lambdas must be non-negative")
    rng = random.Random(seed)
    curve: list[float] = []
    for lam in grid:
        if lam == 0.0:
            curve.append(_ols_slope(xs, ys))
            continue
        sd = math.sqrt(lam * ev)
        slopes = [
            _ols_slope([a + sd * rng.gauss(0.0, 1.0) for a in xs], ys)
            for _ in range(replications)
        ]
        curve.append(math.fsum(slopes) / replications)
    usable = {
        d: simex_extrapolate(grid, curve, d)
        for d in (1, 2, 3)
        if len(set(grid)) >= d + 1
    }
    if degree not in usable:
        usable[degree] = simex_extrapolate(grid, curve, degree)
    return SimexFit(
        _ols_slope(xs, ys),
        tuple(grid),
        tuple(curve),
        usable,
        usable[degree],
        degree,
        replications,
    )


# ---------------------------------------------------------- equivalence


@dataclass(frozen=True)
class EquivalenceSummary:
    """Two-sided test and TOST from a difference and its standard error.

    Attributes:
        difference: Estimated difference.
        standard_error: Standard error of the difference.
        lower_margin: Lower equivalence margin.
        upper_margin: Upper equivalence margin.
        alpha: Level of each one-sided test.
        p_two_sided: p-value of the test of zero difference.
        p_lower: p-value against ``difference <= lower_margin``.
        p_upper: p-value against ``difference >= upper_margin``.
        p_tost: ``max(p_lower, p_upper)``.
        interval: The ``1 - 2 alpha`` normal interval.
        equivalent: Whether the interval lies inside the margins.
        not_different: Whether the two-sided test fails to reject; it is
            not evidence of equivalence.

    References:
        [EQ-MEAS-INT-002]. No mathematical equation is evaluated.

    """

    difference: float
    standard_error: float
    lower_margin: float
    upper_margin: float
    alpha: float
    p_two_sided: float
    p_lower: float
    p_upper: float
    p_tost: float
    interval: tuple[float, float]
    equivalent: bool
    not_different: bool


@_equation("EQ-MEAS-INT-002")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.equivalence_from_summary", operation="measurement.data.equivalence_test"
)
def equivalence_from_summary(
    difference: float,
    standard_error: float,
    margin: float | tuple[float, float],
    *,
    alpha: float = 0.05,
) -> EquivalenceSummary:
    """Compare the two-sided test with TOST for a normal difference.

    Args:
        difference: Estimated difference.
        standard_error: Known standard error, positive.
        margin: Symmetric margin ``Delta > 0`` or the pair
            ``(lower, upper)`` with ``lower < 0 < upper`` not required but
            ``lower < upper``.
        alpha: Level of each one-sided test, below one half.

    Returns:
        Both decisions side by side, so that a large two-sided p-value
        cannot be mistaken for equivalence.

    Raises:
        ValueError: If the standard error is not positive, the margins are
            not ordered or ``alpha`` is not below one half.

    Equation:
        [EQ-MEAS-INT-002].

    References:
        [REF-SCHUIRMANN-1987].

    """
    d = _real(difference, "difference")
    se = _positive(standard_error, "standard_error")
    level = require_probability(alpha, name="alpha")
    if not 0.0 < level < 0.5:
        raise ValueError("alpha must lie in (0, 0.5)")
    if isinstance(margin, tuple):
        low, high = _real(margin[0], "margin"), _real(margin[1], "margin")
    else:
        high = _positive(margin, "margin")
        low = -high
    if not low < high:
        raise ValueError("the lower margin must be below the upper margin")
    p_two = 2.0 * _STANDARD_NORMAL.sf(abs(d) / se)
    p_low = _STANDARD_NORMAL.sf((d - low) / se)
    p_high = _STANDARD_NORMAL.cdf((d - high) / se)
    z = _STANDARD_NORMAL.quantile(1.0 - level)
    interval = (d - z * se, d + z * se)
    p_tost = max(p_low, p_high)
    return EquivalenceSummary(
        d,
        se,
        low,
        high,
        level,
        p_two,
        p_low,
        p_high,
        p_tost,
        interval,
        interval[0] > low and interval[1] < high,
        p_two >= level,
    )


# ------------------------------------------------- simultaneous bands


@_equation("EQ-MEAS-INT-003")
@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
@_scientific_method(
    "uncertis.pointwise_constant", operation="measurement.data.pointwise_band_constant"
)
def pointwise_constant(level: float = 0.95) -> float:
    """Return the two-sided pointwise normal constant.

    Args:
        level: Pointwise coverage in ``(0, 1)``.

    Returns:
        ``z_((1 + level) / 2)``, ``1.959964`` at ``0.95``.

    Raises:
        ValueError: If ``level`` is outside ``(0, 1)``.

    Equation:
        [EQ-MEAS-INT-003].

    References:
        [REF-UNCERTIS-VALIDATION].

    """
    p = require_probability(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return _STANDARD_NORMAL.quantile(0.5 + 0.5 * p)


@lru_cache(maxsize=8)
@_equation("EQ-MEAS-INT-003")
def _eigen(
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return the eigen-decomposition of a symmetric matrix, cached.

    Args:
        matrix: Symmetric matrix as nested tuples (hashable).

    Returns:
        Ascending eigenvalues and the eigenvector matrix (columns).

    References:
        [EQ-MEAS-INT-003]. No mathematical equation is evaluated.

    """
    values, vectors = symmetric_eigen(matrix)
    return tuple(values), tuple(tuple(r) for r in vectors)


class _CurveSampler:
    """Draw standardized Gaussian curves from a covariance matrix.

    Eigenvalues below ``1e-12`` of the largest are dropped; for a smooth
    kernel the dropped variance is far below the Monte Carlo error.

    References:
        [EQ-MEAS-INT-003]. No mathematical equation is evaluated.

    """

    @_equation("EQ-MEAS-INT-003")
    def __init__(self, covariance: Sequence[Sequence[float]], seed: int) -> None:
        """Factor the covariance and seed the generator.

        Args:
            covariance: Symmetric positive semidefinite matrix with a
                positive diagonal.
            seed: Seed of the pseudo-random generator.

        Raises:
            ValueError: If the matrix is not square or has a non-positive
                variance.

        References:
            [EQ-MEAS-INT-003].

        """
        n = len(covariance)
        if n < 1 or any(len(row) != n for row in covariance):
            raise ValueError("covariance must be a non-empty square matrix")
        sd = [math.sqrt(_positive(covariance[i][i], "variance")) for i in range(n)]
        values, vectors = _eigen(tuple(tuple(r) for r in covariance))
        top = max(values)
        keep = [k for k, v in enumerate(values) if v > _EIGENVALUE_FLOOR * top]
        self.rows = [
            tuple(vectors[i][k] * math.sqrt(values[k]) / sd[i] for k in keep)
            for i in range(n)
        ]
        self.rank = len(keep)
        self.rng = random.Random(seed)

    @_equation("EQ-MEAS-INT-003")
    def max_abs(self, draws: int) -> list[float]:
        """Return the maximum absolute standardized deviation per curve.

        Args:
            draws: Number of curves.

        Returns:
            One maximum per simulated curve.

        References:
            [EQ-MEAS-INT-003].

        """
        out: list[float] = []
        gauss = self.rng.gauss
        for _ in range(draws):
            z = [gauss(0.0, 1.0) for _ in range(self.rank)]
            out.append(max(abs(sum(map(mul, row, z))) for row in self.rows))
        return out


@dataclass(frozen=True)
class SimultaneousBand:
    """Max-statistic constant of a simultaneous band.

    Attributes:
        constant: Empirical ``level`` quantile of ``max_t |Z(t)|``.
        pointwise: The pointwise constant at the same level.
        level: Target joint coverage.
        draws: Simulated curves.
        quantile_standard_error: Binomial-based standard error of the
            constant, using a kernel density estimate at the quantile.
        rank: Number of eigen-directions kept.

    References:
        [EQ-MEAS-INT-003]. No mathematical equation is evaluated.

    """

    constant: float
    pointwise: float
    level: float
    draws: int
    quantile_standard_error: float
    rank: int


@_equation("EQ-MEAS-INT-003")
@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
@_scientific_method(
    "uncertis.simultaneous_constant",
    operation="measurement.interpretation.simultaneous_band_constant",
)
def simultaneous_constant(
    covariance: Sequence[Sequence[float]],
    level: float = 0.95,
    *,
    draws: int = 20000,
    seed: int = 13,
) -> SimultaneousBand:
    """Calibrate the max-statistic constant of a simultaneous band.

    Args:
        covariance: Covariance of the curve on its grid (full matrix,
            not only the variances).
        level: Joint coverage target.
        draws: Simulated curves, at least 100.
        seed: Seed of the pseudo-random generator.

    Returns:
        The constant ``c`` with ``P(max_t |Z(t)| <= c) = level`` estimated
        from the sample, and its standard error. A band ``f(t) +- c u(t)``
        covers the whole curve with probability ``level`` under the model.

    Raises:
        ValueError: If the covariance is invalid or ``draws`` is too small.

    Equation:
        [EQ-MEAS-INT-003].

    References:
        [EQ-MEAS-INT-003], [REF-UNCERTIS-VALIDATION].

    """
    p = require_probability(level, name="level")
    if not 0.0 < p < 1.0 or draws < 100:
        raise ValueError("level must lie in (0, 1) and draws must be >= 100")
    sampler = _CurveSampler(covariance, seed)
    maxima = sorted(sampler.max_abs(draws))
    index = min(draws - 1, max(0, math.ceil(p * draws) - 1))
    constant = maxima[index]
    half = max(1, int(round(0.5 * math.sqrt(draws))))
    lo = maxima[max(0, index - half)]
    hi = maxima[min(draws - 1, index + half)]
    density = (2 * half / draws) / (hi - lo) if hi > lo else math.inf
    se = math.sqrt(p * (1.0 - p) / draws) / density if density > 0 else math.inf
    return SimultaneousBand(constant, pointwise_constant(p), p, draws, se, sampler.rank)


@dataclass(frozen=True)
class BandCoverage:
    """Joint coverage of a band constant on independent curves.

    Attributes:
        coverage: Fraction of curves inside the band everywhere.
        mcse: Binomial Monte Carlo standard error of ``coverage``.
        draws: Number of validation curves.

    References:
        [EQ-MEAS-INT-003]. No mathematical equation is evaluated.

    """

    coverage: float
    mcse: float
    draws: int


@_equation("EQ-MEAS-INT-003")
@_scientific_method(
    "uncertis.joint_coverage",
    operation="measurement.interpretation.simultaneous_band_coverage",
)
def joint_coverage(
    covariance: Sequence[Sequence[float]],
    constant: float,
    *,
    draws: int = 20000,
    seed: int = 14,
) -> BandCoverage:
    """Estimate how often ``constant * sd`` contains a whole curve.

    Args:
        covariance: Covariance of the curve on its grid.
        constant: Band half-width in standard deviations.
        draws: Validation curves, at least 100.
        seed: Seed of the pseudo-random generator; use a seed different
            from the calibration seed.

    Returns:
        The joint coverage with its Monte Carlo standard error. When the
        constant was calibrated on a sample of the same size, the
        deviation from the target has standard error ``sqrt(2)`` times
        this value.

    Raises:
        ValueError: If the covariance or ``draws`` is invalid.

    Equation:
        [EQ-MEAS-INT-003].

    References:
        [EQ-MEAS-INT-003].

    """
    c = _positive(constant, "constant")
    if draws < 100:
        raise ValueError("draws must be at least 100")
    maxima = _CurveSampler(covariance, seed).max_abs(draws)
    cover = sum(1 for m in maxima if m <= c) / draws
    return BandCoverage(cover, math.sqrt(cover * (1.0 - cover) / draws), draws)


# ----------------------------------------------- priors and posteriors


@dataclass(frozen=True)
class GaussianUpdate:
    """Conjugate Gaussian update, prior and likelihood side by side.

    Attributes:
        prior_mean: Prior mean.
        prior_sd: Prior standard deviation.
        likelihood_mean: Estimate from the data.
        likelihood_sd: Its standard error.
        posterior_mean: Precision-weighted mean.
        posterior_sd: Posterior standard deviation.
        prior_weight_ratio: ``prior precision / data precision``, how many
            times more weight the prior carries than the data.

    References:
        [EQ-MEAS-INT-004]. No mathematical equation is evaluated.

    """

    prior_mean: float
    prior_sd: float
    likelihood_mean: float
    likelihood_sd: float
    posterior_mean: float
    posterior_sd: float
    prior_weight_ratio: float


@_equation("EQ-MEAS-INT-004")
@_source(
    "REF-POSSOLO-2015",
    where="Example E19, p. 65",
    review="equation_read",
    relation="background",
    note=(
        "Gives the precision-weighted Gaussian update from a Gaussian prior and "
        "Gaussian sampling distribution."
    ),
)
@_scientific_method(
    "uncertis.gaussian_update", operation="measurement.data.gaussian_posterior"
)
def gaussian_update(
    prior_mean: float, prior_sd: float, estimate: float, standard_error: float
) -> GaussianUpdate:
    """Combine a Gaussian prior with a Gaussian likelihood.

    Args:
        prior_mean: Prior mean.
        prior_sd: Prior standard deviation, positive.
        estimate: Data estimate.
        standard_error: Its standard error, positive.

    Returns:
        The posterior and the weight of the prior relative to the data.

    Raises:
        ValueError: If a standard deviation is not positive.

    Equation:
        [EQ-MEAS-INT-004].

    References:
        [REF-POSSOLO-2015].

    """
    m0 = _real(prior_mean, "prior_mean")
    s0 = _positive(prior_sd, "prior_sd")
    est = _real(estimate, "estimate")
    se = _positive(standard_error, "standard_error")
    w0 = 1.0 / s0**2
    w1 = 1.0 / se**2
    return GaussianUpdate(
        m0,
        s0,
        est,
        se,
        (w0 * m0 + w1 * est) / (w0 + w1),
        math.sqrt(1.0 / (w0 + w1)),
        w0 / w1,
    )


@_equation("EQ-MEAS-INT-004")
@_source(
    "REF-POSSOLO-2015",
    where="Example E19, p. 65",
    review="equation_read",
    relation="background",
    note=(
        "Converts elicited lower and upper odds-reduction bounds to a central "
        "Gaussian prior interval on the log-odds scale."
    ),
)
@_scientific_method(
    "uncertis.prior_from_reduction_range", operation="measurement.data.log_odds_prior"
)
def prior_from_reduction_range(
    low: float, high: float, level: float = 0.95
) -> tuple[float, float]:
    """Return the log-odds-ratio prior implied by a range of reductions.

    Args:
        low: Lower end of the central ``level`` range of the reduction in
            the odds, in ``[0, 1)``.
        high: Upper end, above ``low`` and below 1.
        level: Prior mass of the range.

    Returns:
        ``(mean, sd)`` of the Gaussian prior on ``log(odds ratio)`` whose
        central ``level`` interval is ``[log(1 - high), log(1 - low)]``.

    Raises:
        ValueError: If the range is not inside ``[0, 1)`` and ordered.

    Equation:
        [EQ-MEAS-INT-004].

    References:
        [REF-POSSOLO-2015].

    """
    a = _real(low, "low")
    b = _real(high, "high")
    if not 0.0 <= a < b < 1.0:
        raise ValueError("require 0 <= low < high < 1")
    lo, hi = math.log(1.0 - b), math.log(1.0 - a)
    return 0.5 * (lo + hi), (hi - lo) / (
        2.0 * _STANDARD_NORMAL.quantile(0.5 + level / 2)
    )


@dataclass(frozen=True)
class OddsRatioShrinkage:
    """Odds ratio of two groups, Wald result and sceptical posterior.

    Attributes:
        odds_ratio: Sample odds ratio.
        log_odds_ratio: Its logarithm.
        standard_error: Woolf standard error of the log odds ratio.
        z: Wald statistic.
        p_one_sided: Lower-tail p-value of ``z``.
        update: Prior, likelihood and posterior on the log scale.
        posterior_reduction: ``1 - exp(posterior mean)``.
        credible_reduction: Central posterior interval of the reduction.
        wald_reduction: Wald interval of the reduction.

    References:
        [EQ-MEAS-INT-004]. No mathematical equation is evaluated.

    """

    odds_ratio: float
    log_odds_ratio: float
    standard_error: float
    z: float
    p_one_sided: float
    update: GaussianUpdate
    posterior_reduction: float
    credible_reduction: tuple[float, float]
    wald_reduction: tuple[float, float]


@_equation("EQ-MEAS-INT-004")
@_source(
    "REF-POSSOLO-2015",
    where="Example E19, pp. 64-66",
    review="equation_read",
    relation="background",
    note=(
        "Computes a Gaussian likelihood on the log-odds scale and updates it "
        "with the elicited Gaussian prior."
    ),
)
@_source("REF-WOOLF-1955", where=None, relation="background")
@_scientific_method(
    "uncertis.sceptical_odds_ratio",
    operation="measurement.interpretation.odds_ratio_prior_shrinkage",
)
def sceptical_odds_ratio(
    treated: tuple[int, int],
    control: tuple[int, int],
    prior_reduction_range: tuple[float, float],
    *,
    level: float = 0.95,
) -> OddsRatioShrinkage:
    """Shrink the log odds ratio of a two-group trial toward a prior.

    Args:
        treated: ``(events, non_events)`` in the treated group.
        control: ``(events, non_events)`` in the control group.
        prior_reduction_range: Central ``level`` range of the prior
            reduction in the odds, for example ``(0.0, 0.4)``.
        level: Level of the intervals.

    Returns:
        The Wald result, the Gaussian update with the prior's weight, and
        the reductions with their intervals.

    Raises:
        ValueError: If a count is not positive.

    Equation:
        [EQ-MEAS-INT-004].

    References:
        [REF-POSSOLO-2015], [REF-WOOLF-1955].

    """
    a, b = treated
    c, d = control
    if min(a, b, c, d) <= 0:
        raise ValueError("all four counts must be positive")
    log_or = math.log(a * d / (b * c))
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    m0, s0 = prior_from_reduction_range(*prior_reduction_range, level=level)
    update = gaussian_update(m0, s0, log_or, se)
    z = _STANDARD_NORMAL.quantile(0.5 + level / 2)
    post = update.posterior_mean, update.posterior_sd

    def reduction(centre: float, scale: float) -> tuple[float, float]:
        """Return the interval of the reduction ``1 - exp(x)``.

        Args:
            centre: Centre of the log-scale interval.
            scale: Standard deviation on the log scale.

        Returns:
            Lower and upper end of the reduction.

        References:
            [EQ-MEAS-INT-004].

        """
        return 1.0 - math.exp(centre + z * scale), 1.0 - math.exp(centre - z * scale)

    return OddsRatioShrinkage(
        math.exp(log_or),
        log_or,
        se,
        log_or / se,
        _STANDARD_NORMAL.cdf(log_or / se),
        update,
        1.0 - math.exp(post[0]),
        reduction(*post),
        reduction(log_or, se),
    )


# ------------------------------------------- differences of measurands


@dataclass(frozen=True)
class DifferenceSignificance:
    """Difference of two measured values and its significance.

    Attributes:
        difference: ``x1 - x2``.
        standard_uncertainty: Standard uncertainty of the difference.
        z: ``difference / standard_uncertainty``.
        p_two_sided: Two-sided normal p-value of ``z``.
        in_standard_uncertainties: ``|z|``, the separation in standard
            uncertainties.

    References:
        [EQ-MEAS-INT-005]. No mathematical equation is evaluated.

    """

    difference: float
    standard_uncertainty: float
    z: float
    p_two_sided: float
    in_standard_uncertainties: float


@_equation("EQ-MEAS-INT-005")
@_source(
    "REF-POSSOLO-2015",
    where="Example E16, pp. 56-57",
    review="locator_checked",
    relation="background",
    note=(
        "Illustrates standardizing an independent estimate difference by a "
        "quadrature sum of uncertainties. The function allows covariance as "
        "well."
    ),
)
@_scientific_method(
    "uncertis.difference_significance",
    operation="measurement.data.difference_of_measurements",
)
def difference_significance(
    x1: float, u1: float, x2: float, u2: float, correlation: float = 0.0
) -> DifferenceSignificance:
    """Return the difference of two measured values with its significance.

    Args:
        x1: First value.
        u1: Its standard uncertainty, positive.
        x2: Second value.
        u2: Its standard uncertainty, positive.
        correlation: Correlation of the two measurement errors in
            ``(-1, 1)``; shared sources make it positive and shrink the
            uncertainty of the difference.

    Returns:
        The difference, ``sqrt(u1^2 + u2^2 - 2 r u1 u2)`` and the normal
        significance. The sign of the difference is kept, so the
        direction of the effect can be checked.

    Raises:
        ValueError: If an uncertainty is not positive or the correlation
            is outside ``(-1, 1)``.

    Equation:
        [EQ-MEAS-INT-005].

    References:
        [REF-POSSOLO-2015].

    """
    a, b = _real(x1, "x1"), _real(x2, "x2")
    s1, s2 = _positive(u1, "u1"), _positive(u2, "u2")
    r = _real(correlation, "correlation")
    if not -1.0 < r < 1.0:
        raise ValueError("correlation must lie in (-1, 1)")
    u = math.sqrt(s1 * s1 + s2 * s2 - 2.0 * r * s1 * s2)
    diff = a - b
    z = diff / u
    return DifferenceSignificance(diff, u, z, 2.0 * _STANDARD_NORMAL.sf(abs(z)), abs(z))


@_equation("EQ-MEAS-INT-005")
@_source(
    "REF-POSSOLO-2015",
    where="Example E33, pp. 88-89",
    review="equation_read",
    relation="background",
    note=(
        "Defines the relative isotope-ratio delta and the atomic weight as the "
        "isotope-fraction weighted average of the two masses."
    ),
)
def isotope_atomic_weight(
    delta: float, light_fraction_reference: float, light_mass: float, heavy_mass: float
) -> float:
    """Return the atomic weight of a two-isotope element from a delta value.

    The heavy-to-light ratio is ``R = R_ref (1 + delta)`` with
    ``R_ref = (1 - x_ref) / x_ref``, and the weight is
    ``m_light + R / (1 + R) (m_heavy - m_light)``. A positive delta
    increases the weight; a procedure that labels the light-isotope
    fraction as the heavy one inverts that direction.

    Args:
        delta: Delta value as a fraction (per mille divided by 1000).
        light_fraction_reference: Amount fraction of the light isotope in
            the reference, in ``(0, 1)``.
        light_mass: Atomic mass of the light isotope.
        heavy_mass: Atomic mass of the heavy isotope.

    Returns:
        The atomic weight.

    Raises:
        ValueError: If the fraction is outside ``(0, 1)`` or
            ``1 + delta`` is not positive.

    Equation:
        [EQ-MEAS-INT-005].

    References:
        [REF-POSSOLO-2015].

    """
    x = _real(light_fraction_reference, "light_fraction_reference")
    dl = _real(delta, "delta")
    if not 0.0 < x < 1.0 or 1.0 + dl <= 0.0:
        raise ValueError("fraction must lie in (0, 1) and 1 + delta be positive")
    r = (1.0 - x) / x * (1.0 + dl)
    return light_mass + r / (1.0 + r) * (heavy_mass - light_mass)


@_equation("EQ-MEAS-INT-005")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 5.1.2 and 5.2.2, Eqs. (10), (16)",
    review="equation_read",
    relation="background",
    note=(
        "The function uses the first-order sensitivity and covariance law for "
        "its atomic-weight model."
    ),
)
@_source(
    "REF-POSSOLO-2015",
    where="Example E33, pp. 88-90; Section 6, p. 23",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the atomic-weight model and general uncertainty propagation. The "
        "example uses Monte Carlo with uncertain isotope masses; the function "
        "uses a first-order approximation with fixed masses."
    ),
)
def isotope_atomic_weight_uncertainty(
    delta: float,
    u_delta: float,
    light_fraction_reference: float,
    u_fraction: float,
    light_mass: float,
    heavy_mass: float,
) -> float:
    """Return the first-order standard uncertainty of the atomic weight.

    Args:
        delta: Delta value as a fraction.
        u_delta: Its standard uncertainty.
        light_fraction_reference: Reference fraction of the light isotope.
        u_fraction: Its standard uncertainty.
        light_mass: Atomic mass of the light isotope (taken as exact).
        heavy_mass: Atomic mass of the heavy isotope (taken as exact).

    Returns:
        ``sqrt((dw/d delta)^2 u_delta^2 + (dw/dx)^2 u_x^2)``; the atomic
        masses carry no uncertainty here.

    Raises:
        ValueError: If an uncertainty is negative or the inputs are invalid.

    Equation:
        [EQ-MEAS-INT-005].

    References:
        [REF-POSSOLO-2015], [REF-JCGM-100-2008].

    """
    x = _real(light_fraction_reference, "light_fraction_reference")
    dl = _real(delta, "delta")
    ud, ux = _real(u_delta, "u_delta"), _real(u_fraction, "u_fraction")
    if ud < 0.0 or ux < 0.0:
        raise ValueError("uncertainties must be non-negative")
    ratio_ref = (1.0 - x) / x
    r = ratio_ref * (1.0 + dl)
    dw_dr = (heavy_mass - light_mass) / (1.0 + r) ** 2
    dr_ddelta = ratio_ref
    dr_dx = -(1.0 + dl) / x**2
    return math.hypot(dw_dr * dr_ddelta * ud, dw_dr * dr_dx * ux)


# ----------------------------------------- least squares and its LRE


@_equation("EQ-MEAS-INT-006")
@_source("REF-NIST-STRD-LLS", where=None, relation="background")
@_scientific_method(
    "uncertis.log_relative_error", operation="measurement.data.accuracy_digits"
)
def log_relative_error(computed: float, certified: float, cap: float = 15.0) -> float:
    """Return the number of correct digits of a computed value.

    Args:
        computed: Value to judge.
        certified: Certified value, nonzero.
        cap: Value returned for an exact match.

    Returns:
        ``-log10(|computed - certified| / |certified|)``, at most ``cap``.

    Raises:
        ValueError: If ``certified`` is zero.

    Equation:
        [EQ-MEAS-INT-006].

    References:
        [REF-NIST-STRD-LLS].

    """
    c = _real(computed, "computed")
    q = _real(certified, "certified")
    if q == 0.0:
        raise ValueError("certified must be nonzero")
    error = abs(c - q) / abs(q)
    return cap if error == 0.0 else min(cap, -math.log10(error))


@dataclass(frozen=True)
class LeastSquaresFit:
    """Least-squares fit with its covariance-based summaries.

    Attributes:
        coefficients: Estimated coefficients.
        standard_errors: Their standard errors.
        residual_sd: ``sqrt(RSS / (n - p))``.
        r_squared: ``1 - RSS / TSS`` about the mean of the response.
        method: ``"qr"``, ``"svd"`` or ``"normal"``.
        scaled: Whether the columns were scaled to unit norm.

    References:
        [EQ-MEAS-INT-006]. No mathematical equation is evaluated.

    """

    coefficients: tuple[float, ...]
    standard_errors: tuple[float, ...]
    residual_sd: float
    r_squared: float
    method: str
    scaled: bool


@_equation("EQ-MEAS-INT-006")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.3, Algorithm 5.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Householder solution of the ordinary full-rank regression "
        "subproblem."
    ),
)
@_source("REF-NIST-STRD-LLS", where=None, relation="background")
@_scientific_method(
    "uncertis.least_squares_fit", operation="measurement.data.linear_regression_fit"
)
def least_squares_fit(
    design: Sequence[Sequence[float]],
    response: Sequence[float],
    *,
    method: Literal["qr", "svd", "normal"] = "qr",
    scale_columns: bool = True,
) -> LeastSquaresFit:
    """Fit ``y = X b`` by least squares with a numerically stable solver.

    Args:
        design: ``n x p`` design matrix including any intercept column.
        response: Response of length ``n``.
        method: ``"qr"`` (Householder), ``"svd"`` or ``"normal"``. The
            normal equations square the condition number and are kept to
            show the loss, not to be used on ill-conditioned problems.
        scale_columns: Divide each column by its Euclidean norm before
            solving and undo the scaling afterwards.

    Returns:
        Coefficients, standard errors, residual standard deviation and
        ``R^2`` in the original units.

    Raises:
        ValueError: If shapes are invalid, a column is zero or the design
            is numerically rank deficient.

    Equation:
        [EQ-MEAS-INT-006].

    References:
        [REF-GOLUB-VANLOAN-2013], [REF-NIST-STRD-LLS].

    """
    x = tuple(tuple(_real(v, "design") for v in row) for row in design)
    y = tuple(_real(v, "response") for v in response)
    n = len(x)
    p = len(x[0]) if n else 0
    if n <= p or p < 1 or len(y) != n or any(len(r) != p for r in x):
        raise ValueError("need an n x p design with n > p and matching response")
    norms = [math.hypot(*(x[i][j] for i in range(n))) for j in range(p)]
    if any(v == 0.0 for v in norms):
        raise ValueError("a design column is zero")
    scale = norms if scale_columns else [1.0] * p
    xs = tuple(tuple(x[i][j] / scale[j] for j in range(p)) for i in range(n))
    if method == "qr":
        factor = householder_qr(xs)
        if not factor.full_rank:
            raise ValueError("the design is numerically rank deficient")
        beta = factor.solve(y)
        gram_inv = factor.gram_inverse()
    elif method == "svd":
        svd = singular_value_decomposition(xs)
        sv = svd.singular_values
        if sv[-1] <= sv[0] * 1e-14:
            raise ValueError("the design is numerically rank deficient")
        coords = [
            math.fsum(svd.u[i][k] * y[i] for i in range(n)) / sv[k] for k in range(p)
        ]
        beta = tuple(
            math.fsum(svd.v[j][k] * coords[k] for k in range(p)) for j in range(p)
        )
        gram_inv = tuple(
            tuple(
                math.fsum(svd.v[i][k] * svd.v[j][k] / sv[k] ** 2 for k in range(p))
                for j in range(p)
            )
            for i in range(p)
        )
    else:
        gram = tuple(
            tuple(math.fsum(xs[k][i] * xs[k][j] for k in range(n)) for j in range(p))
            for i in range(p)
        )
        rhs = tuple(math.fsum(xs[k][i] * y[k] for k in range(n)) for i in range(p))
        lower = cholesky(gram)
        beta = cholesky_solve(lower, rhs)
        inverse_columns = [
            cholesky_solve(lower, tuple(1.0 if i == j else 0.0 for i in range(p)))
            for j in range(p)
        ]
        gram_inv = tuple(
            tuple(inverse_columns[j][i] for j in range(p)) for i in range(p)
        )
    coefficients = tuple(beta[j] / scale[j] for j in range(p))
    residuals = [
        y[i] - math.fsum(x[i][j] * coefficients[j] for j in range(p)) for i in range(n)
    ]
    rss = math.fsum(r * r for r in residuals)
    sigma = math.sqrt(rss / (n - p))
    mean_y = math.fsum(y) / n
    tss = math.fsum((v - mean_y) ** 2 for v in y)
    errors = tuple(sigma * math.sqrt(gram_inv[j][j]) / scale[j] for j in range(p))
    return LeastSquaresFit(
        coefficients, errors, sigma, 1.0 - rss / tss, method, scale_columns
    )
