"""Structural errors-in-variables line, calibration estimators and dark uncertainty.

Four pieces extend the straight-line calibration of
:mod:`uncertis.measurement.calibration.calibration` (the indication ``z`` as a function
of the reference value ``x``, ``z = a x + b``):

- :func:`structural_line_fit` is the structural errors-in-variables line: the
  true reference values are random with a normal law, the observed pairs are
  bivariate normal, and the maximum-likelihood line is found in closed form for
  a known variance ratio or for known error variances [EQ-MEAS-CAL-024]. Its
  slope equals the functional (Deming) slope; the error-variance estimates
  differ by a factor of two, which the result states.
- :func:`compare_inverse_estimators` and :func:`estimator_error_study` set the
  classical estimator (regress ``z`` on ``x`` and invert) against the inverse
  estimator (regress ``x`` on ``z``, the Krutchkoff alternative)
  [EQ-MEAS-CAL-025].
- :func:`bayesian_inverse_prediction` is the posterior of an unknown ``x0`` for
  a straight line with a declared proper prior on ``x0``, by quadrature on a
  grid [EQ-MEAS-CAL-026].
- :func:`dark_uncertainty_fit` estimates an extra variance between standards
  jointly with the line, by maximum likelihood or restricted maximum
  likelihood, and reports it apart from the stated uncertainties
  [EQ-MEAS-CAL-027]; :func:`dark_uncertainty_posterior` and
  :func:`dark_uncertainty_prior_sensitivity` give its posterior on a grid for a
  declared upper bound [EQ-MEAS-CAL-028].
- :func:`calibration_coverage_study` simulates the coverage of the
  inverse-prediction interval with its Monte Carlo standard error
  [EQ-MEAS-CAL-029].

Standard errors of the structural estimates and the Bayesian
errors-in-variables posterior are in
:mod:`uncertis.measurement.calibration.calibration_structural`. The exact
Lieberman-Miller-Hamilton interval and dark uncertainty with uncertain
references are not implemented: the roadmap names them without giving their
formulas.

The module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-024], [EQ-MEAS-CAL-025], [EQ-MEAS-CAL-026],
    [EQ-MEAS-CAL-027], [EQ-MEAS-CAL-028], [EQ-MEAS-CAL-029],
    [REF-FULLER-1987], [REF-CARROLL-ET-AL-2006], [REF-OSBORNE-1991],
    [REF-HOADLEY-1970], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022],
    [REF-THOMPSON-ELLISON-2011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration import deming_slope, ols_line
from uncertis.measurement.calibration.calibration_nonlinear import (
    calibration_inverse_interval,
)

# ---------------------------------------------------------------- helpers


@_equation("EQ-MEAS-CAL-024")
def _reals(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return a tuple of finite reals.

    Args:
        values: Sequence of numbers.
        name: Name used in error messages.

    Returns:
        The values as floats.

    Raises:
        ValueError: If a value is not finite.

    References:
        [EQ-MEAS-CAL-024]. No mathematical equation is evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


@_equation("EQ-MEAS-CAL-024")
def _line_data(
    x: Sequence[float], z: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate paired calibration data.

    Args:
        x: Reference values.
        z: Indications.

    Returns:
        Both as tuples of floats.

    Raises:
        ValueError: If the lengths differ, fewer than three pairs are given
            or all reference values are equal.

    References:
        [EQ-MEAS-CAL-024]. No mathematical equation is evaluated.

    """
    xs, zs = _reals(x, "x"), _reals(z, "z")
    if len(xs) != len(zs):
        raise ValueError("x and z must have the same length")
    if len(xs) < 3:
        raise ValueError("a straight-line calibration needs at least three points")
    if max(xs) == min(xs):
        raise ValueError("reference values must not all be equal")
    return xs, zs


@_equation("EQ-MEAS-CAL-024")
def _centred_sums(
    xs: Sequence[float], zs: Sequence[float]
) -> tuple[float, float, float, float, float]:
    """Return the means and the centred sums of squares and products.

    Args:
        xs: Reference values.
        zs: Indications.

    Returns:
        ``(mean_x, mean_z, Sxx, Szz, Sxz)``.

    References:
        [EQ-MEAS-CAL-024]. No mathematical equation is evaluated.

    """
    n = len(xs)
    mx, mz = math.fsum(xs) / n, math.fsum(zs) / n
    sxx = math.fsum((v - mx) ** 2 for v in xs)
    szz = math.fsum((v - mz) ** 2 for v in zs)
    sxz = math.fsum((p - mx) * (q - mz) for p, q in zip(xs, zs, strict=True))
    return mx, mz, sxx, szz, sxz


@_equation("EQ-MEAS-CAL-026")
def _level(value: float) -> float:
    """Validate a credible or confidence level.

    Args:
        value: Level.

    Returns:
        The level as a float strictly between zero and one.

    Raises:
        ValueError: If the level is not in ``(0, 1)``.

    References:
        [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

    """
    lv = require_finite_real(value, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    return lv


@_equation("EQ-MEAS-CAL-026")
def _count(value: int, name: str, minimum: int) -> int:
    """Validate an integer count.

    Args:
        value: Candidate count.
        name: Name used in error messages.
        minimum: Smallest allowed value.

    Returns:
        The count.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If it is below ``minimum``.

    References:
        [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class _GridSummary:
    """Summary of a density known on a grid.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation.
        median: Posterior median.
        mode: Grid point of the highest density.
        lower: Lower limit of the equal-tailed interval.
        upper: Upper limit of the equal-tailed interval.
        density: Normalised density at the grid points.
        edge_ratio: Larger end density divided by the maximum.

    References:
        [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

    """

    mean: float
    sd: float
    median: float
    mode: float
    lower: float
    upper: float
    density: tuple[float, ...]
    edge_ratio: float


@_equation("EQ-MEAS-CAL-026")
def _grid_summary(
    grid: Sequence[float],
    log_density: Sequence[float],
    level: float,
    *,
    upper_edge_only: bool = False,
) -> _GridSummary:
    """Normalise a log density on an increasing grid and summarise it.

    The trapezoid rule gives the normalising constant, the mean, the variance
    (about the mean) and the cumulative distribution; quantiles interpolate
    that distribution linearly inside a cell.

    Args:
        grid: Increasing grid points (at least three).
        log_density: Unnormalised log density at the grid points.
        level: Equal-tailed interval level.
        upper_edge_only: Measure the edge density at the upper end only (the
            lower end is a natural boundary of the parameter).

    Returns:
        The summary.

    Raises:
        ValueError: If the density is not finite or has no mass.

    References:
        [EQ-MEAS-CAL-026].

    """
    peak = max(log_density)
    if not math.isfinite(peak):
        raise ValueError("the posterior density is not finite on the grid")
    w = [math.exp(v - peak) for v in log_density]
    h = [grid[i + 1] - grid[i] for i in range(len(grid) - 1)]
    area = math.fsum(0.5 * h[i] * (w[i] + w[i + 1]) for i in range(len(h)))
    if not area > 0.0:
        raise ValueError("the posterior density has no mass on the grid")
    dens = [v / area for v in w]
    mean = math.fsum(
        0.5 * h[i] * (grid[i] * dens[i] + grid[i + 1] * dens[i + 1])
        for i in range(len(h))
    )
    var = math.fsum(
        0.5
        * h[i]
        * ((grid[i] - mean) ** 2 * dens[i] + (grid[i + 1] - mean) ** 2 * dens[i + 1])
        for i in range(len(h))
    )
    cdf = [0.0]
    for i in range(len(h)):
        cdf.append(cdf[-1] + 0.5 * h[i] * (dens[i] + dens[i + 1]))
    total = cdf[-1]

    def quantile(p: float) -> float:
        """Return the grid quantile of probability ``p``.

        Args:
            p: Probability in ``(0, 1)``.

        Returns:
            The value by linear interpolation of the cumulative distribution.

        References:
            [EQ-MEAS-CAL-026].

        """
        target = p * total
        lo, hi = 0, len(cdf) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if cdf[mid] <= target:
                lo = mid
            else:
                hi = mid
        span = cdf[hi] - cdf[lo]
        frac = 0.0 if span <= 0.0 else (target - cdf[lo]) / span
        return grid[lo] + frac * (grid[hi] - grid[lo])

    tail = 0.5 * (1.0 - level)
    top = max(dens)
    return _GridSummary(
        mean,
        math.sqrt(max(var, 0.0)),
        quantile(0.5),
        grid[dens.index(top)],
        quantile(tail),
        quantile(1.0 - tail),
        tuple(dens),
        (dens[-1] if upper_edge_only else max(dens[0], dens[-1])) / top,
    )


# ------------------------------------------------- structural line (EIV)


@dataclass(frozen=True)
class StructuralLineFit:
    """Maximum-likelihood structural errors-in-variables line.

    The true reference values ``xi_i`` are independent ``N(mu, s)``; the
    observed reference ``x_i = xi_i + d_i`` and the indication
    ``z_i = a xi_i + b + e_i`` have independent normal errors with variances
    ``vx`` and ``vz``.

    Args:
        model: ``"known-ratio"`` (``vz / vx`` known, the scale estimated) or
            ``"known-variances"``.
        slope: ML slope ``a``.
        intercept: ML intercept ``b``.
        mean_true: ML mean ``mu`` of the true reference values.
        variance_true: ML variance ``s`` of the true reference values.
        variance_x_error: ML variance ``vx`` of the reference error (the
            stated value for ``"known-variances"``).
        variance_z_error: ML variance ``vz`` of the indication error.
        reliability: ``s / (s + vx)``, the attenuation factor of the OLS
            slope of ``z`` on ``x`` (``E[OLS slope] = a * reliability``).
        log_likelihood: Maximised bivariate normal log likelihood.
        functional_slope: The Deming slope for the same ratio; it equals
            ``slope`` exactly.
        functional_variance_x_error: For ``"known-ratio"`` the maximum-likelihood
            reference error variance of the functional model, which is exactly
            half of ``variance_x_error``; ``None`` for known variances.
        ols_slope: OLS slope of ``z`` on ``x``, shown for comparison.
        n: Number of points.

    References:
        [EQ-MEAS-CAL-024], [REF-FULLER-1987], [REF-CARROLL-ET-AL-2006].

    """

    model: str
    slope: float
    intercept: float
    mean_true: float
    variance_true: float
    variance_x_error: float
    variance_z_error: float
    reliability: float
    log_likelihood: float
    functional_slope: float
    functional_variance_x_error: float | None
    ols_slope: float
    n: int


@_equation("EQ-MEAS-CAL-024")
def _normal_pair_log_likelihood(
    n: int,
    sxx: float,
    szz: float,
    sxz: float,
    a: float,
    s: float,
    vx: float,
    vz: float,
) -> float:
    """Return the bivariate normal log likelihood at the sample means.

    Args:
        n: Number of points.
        sxx: Centred sum of squares of ``x``.
        szz: Centred sum of squares of ``z``.
        sxz: Centred cross-product.
        a: Slope.
        s: Variance of the true reference values.
        vx: Variance of the reference error.
        vz: Variance of the indication error.

    Returns:
        ``-n ln(2 pi) - (n / 2) (ln det Sigma + tr(Sigma^-1 T))`` with
        ``Sigma = [[s + vx, a s], [a s, a^2 s + vz]]`` and ``T = S / n``.

    References:
        [EQ-MEAS-CAL-024].

    """
    s11, s12, s22 = s + vx, a * s, a * a * s + vz
    det = s11 * s22 - s12 * s12
    trace = (s22 * sxx - 2.0 * s12 * sxz + s11 * szz) / (n * det)
    return -n * math.log(2.0 * math.pi) - 0.5 * n * (math.log(det) + trace)


@_equation("EQ-MEAS-CAL-002")
@_equation("EQ-MEAS-CAL-024")
@_source("REF-CARROLL-ET-AL-2006", where=None, relation="background")
@_source("REF-FULLER-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.structural_line_fit",
    operation="measurement.calibration.errors_in_variables_line",
)
def structural_line_fit(
    x: Sequence[float],
    z: Sequence[float],
    *,
    variance_ratio: float | None = None,
    u_x: float | None = None,
    u_z: float | None = None,
) -> StructuralLineFit:
    """Fit the structural errors-in-variables line by maximum likelihood.

    Give either ``variance_ratio = vz / vx`` (the scale of the errors is then
    estimated) or both ``u_x`` and ``u_z`` (the error variances are known).
    The observed pairs are bivariate normal with the sample means as ML means
    and covariance ``D + s v v'``, ``v = (1, a)``, ``D = diag(vx, vz)``
    [EQ-MEAS-CAL-024].

    * Known ratio: the five moment equations are solved exactly. The slope is
      the Deming slope, ``vx = (Sxx - Sxz / a) / n``, ``s = Sxz / (n a)``,
      ``vz = ratio * vx``.
    * Known variances: for fixed ``a`` the profile in ``s`` is closed, and
      the slope maximises ``v'D^-1 T D^-1 v / v'D^-1 v``, the largest
      eigenvalue ``r`` of ``D^(-1/2) T D^(-1/2)``; then
      ``s = (r - 1) / (1 / vx + a^2 / vz)``. The slope again equals the
      Deming slope for ``ratio = vz / vx``; the stated variances additionally
      fix the scale.

    Standard errors are given by
    :func:`~uncertis.measurement.calibration.calibration_structural.structural_standard_errors`.

    Args:
        x: Observed reference values.
        z: Indications.
        variance_ratio: ``vz / vx``, finite and positive (use
            :func:`~uncertis.measurement.calibration.calibration.ols_line` for exact
            references).
        u_x: Known standard uncertainty of the reference values, positive.
        u_z: Known standard uncertainty of the indications, positive.

    Returns:
        The fit, with the functional Deming slope for comparison.

    Raises:
        ValueError: If the data are invalid, the options are not exactly one
            of the two forms, the cross-product is zero, or (known variances)
            the stated errors account for all the observed spread so that the
            variance of the true values would not be positive.

    References:
        [EQ-MEAS-CAL-024], [EQ-MEAS-CAL-002], [REF-FULLER-1987],
        [REF-CARROLL-ET-AL-2006].

    """
    xs, zs = _line_data(x, z)
    n = len(xs)
    mx, mz, sxx, szz, sxz = _centred_sums(xs, zs)
    ols = sxz / sxx
    if variance_ratio is not None and (u_x is not None or u_z is not None):
        raise ValueError("give either variance_ratio or u_x and u_z, not both")
    if variance_ratio is None and (u_x is None or u_z is None):
        raise ValueError("give variance_ratio, or both u_x and u_z")
    if sxz == 0.0:
        raise ValueError("zero cross-product: the slope is not identified")
    if variance_ratio is not None:
        lam = require_finite_real(variance_ratio, name="variance_ratio")
        if lam <= 0.0:
            raise ValueError("variance_ratio must be positive and finite")
        a = deming_slope(sxx, szz, sxz, lam)
        r_x = max(sxx - sxz / a, 0.0)
        vx = r_x / n
        vz = lam * vx
        s = sxz / (n * a)
        if not vx > 0.0:
            raise ValueError(
                "the data lie exactly on a line: the error variance is zero"
            )
        model, functional_vx = "known-ratio", 0.5 * vx
        functional_slope = a
    else:
        assert u_x is not None and u_z is not None
        ux = require_finite_real(u_x, name="u_x")
        uz = require_finite_real(u_z, name="u_z")
        if ux <= 0.0 or uz <= 0.0:
            raise ValueError("u_x and u_z must be positive")
        vx, vz = ux * ux, uz * uz
        p = sxx / (n * vx)
        q = szz / (n * vz)
        c = sxz / (n * ux * uz)
        r = 0.5 * (p + q) + math.sqrt(0.25 * (p - q) ** 2 + c * c)
        if not r > 1.0:
            raise ValueError(
                "the stated error variances account for all the observed spread: "
                "the variance of the true reference values would not be positive"
            )
        a = uz * (r - p) / (ux * c)
        s = (r - 1.0) / (1.0 / vx + a * a / vz)
        model, functional_vx = "known-variances", None
        functional_slope = deming_slope(sxx, szz, sxz, vz / vx)
    b = mz - a * mx
    loglik = _normal_pair_log_likelihood(n, sxx, szz, sxz, a, s, vx, vz)
    return StructuralLineFit(
        model,
        a,
        b,
        mx,
        s,
        vx,
        vz,
        s / (s + vx),
        loglik,
        functional_slope,
        functional_vx,
        ols,
        n,
    )


# ------------------------------------- classical and inverse estimators


@dataclass(frozen=True)
class InverseEstimatorComparison:
    """The classical and the inverse estimate of an unknown reference value.

    Args:
        x_classical: ``mean_x + (z0 - mean_z) / a`` with ``a`` the OLS slope
            of ``z`` on ``x`` (the default estimator).
        x_inverse: ``c + d z0`` from the OLS regression of ``x`` on ``z`` (a
            labelled alternative).
        shrinkage: ``r^2 = Sxz^2 / (Sxx Szz)``, so that
            ``x_inverse - mean_x = r^2 (x_classical - mean_x)`` exactly.
        slope_classical: OLS slope ``a`` of ``z`` on ``x``.
        intercept_classical: OLS intercept ``b`` of ``z`` on ``x``.
        slope_inverse: OLS slope ``d`` of ``x`` on ``z``.
        intercept_inverse: OLS intercept ``c`` of ``x`` on ``z``.
        residual_sd_inverse: ``sqrt(RSS_x / (n - 2))`` of the regression of
            ``x`` on ``z``.
        mean_x: Mean of the calibration references.
        mean_z: Mean of the calibration indications.
        inverse_label: Statement of the standing of the inverse estimator.

    References:
        [EQ-MEAS-CAL-025], [REF-OSBORNE-1991].

    """

    x_classical: float
    x_inverse: float
    shrinkage: float
    slope_classical: float
    intercept_classical: float
    slope_inverse: float
    intercept_inverse: float
    residual_sd_inverse: float
    mean_x: float
    mean_z: float
    inverse_label: str


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-CAL-025")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_scientific_method(
    "uncertis.compare_inverse_estimators",
    operation="measurement.calibration.inverse_prediction",
)
def compare_inverse_estimators(
    x: Sequence[float], z: Sequence[float], z_new: float
) -> InverseEstimatorComparison:
    """Return the classical and the inverse estimate of ``x0`` for ``z_new``.

    The classical estimator inverts the physical-direction fit
    ``z = a x + b`` [EQ-MEAS-CAL-004]; the inverse estimator regresses ``x``
    on ``z`` and evaluates at ``z_new``. Their difference from ``mean_x`` is
    in the exact ratio ``r^2`` [EQ-MEAS-CAL-025]. The classical estimator is
    the default of the library; the inverse estimator is offered only as a
    labelled alternative. No uncertainty is attached to either one here:
    use :func:`~uncertis.measurement.calibration.calibration.inverse_prediction` or
    :func:`~uncertis.measurement.calibration.calibration_nonlinear.calibration_inverse_interval`
    for the classical one.

    Args:
        x: Calibration reference values (exact, at least three, not all equal).
        z: Calibration indications (not all equal).
        z_new: The new indication (the mean of the readings).

    Returns:
        The comparison.

    Raises:
        ValueError: If the data are invalid, the indications are all equal,
            or the slope of ``z`` on ``x`` is zero.

    References:
        [EQ-MEAS-CAL-025], [EQ-MEAS-CAL-004], [REF-OSBORNE-1991].

    """
    xs, zs = _line_data(x, z)
    z0 = require_finite_real(z_new, name="z_new")
    n = len(xs)
    mx, mz, sxx, szz, sxz = _centred_sums(xs, zs)
    if szz == 0.0:
        raise ValueError("the calibration indications are all equal")
    if sxz == 0.0:
        raise ValueError("the slope of z on x is zero: the line cannot be inverted")
    a = sxz / sxx
    b = mz - a * mx
    d = sxz / szz
    c = mx - d * mz
    rss_x = math.fsum((p - c - d * q) ** 2 for p, q in zip(xs, zs, strict=True))
    return InverseEstimatorComparison(
        mx + (z0 - mz) / a,
        c + d * z0,
        sxz * sxz / (sxx * szz),
        a,
        b,
        d,
        c,
        math.sqrt(rss_x / (n - 2)),
        mx,
        mz,
        "alternative (Krutchkoff-type): shrinks the classical estimate towards "
        "the mean reference value; biased away from the centre of the range",
    )


@dataclass(frozen=True)
class EstimatorErrorRow:
    """Simulated error of both estimators at one true reference value.

    Args:
        x0: True reference value.
        bias_classical: Mean of ``x_classical - x0``.
        bias_inverse: Mean of ``x_inverse - x0``.
        mse_classical: Mean squared error of the classical estimate.
        mse_inverse: Mean squared error of the inverse estimate.
        mcse_mse_classical: Monte Carlo standard error of ``mse_classical``.
        mcse_mse_inverse: Monte Carlo standard error of ``mse_inverse``.

    References:
        [EQ-MEAS-CAL-025].

    """

    x0: float
    bias_classical: float
    bias_inverse: float
    mse_classical: float
    mse_inverse: float
    mcse_mse_classical: float
    mcse_mse_inverse: float


@dataclass(frozen=True)
class EstimatorErrorStudy:
    """Seeded comparison of the classical and the inverse estimator.

    Args:
        rows: One row per true reference value.
        replications: Number of simulated calibrations per row.
        seed: Seed of the root stream that was used.

    References:
        [EQ-MEAS-CAL-025].

    """

    rows: tuple[EstimatorErrorRow, ...]
    replications: int
    seed: int


@_equation("EQ-MEAS-CAL-025")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_scientific_method(
    "uncertis.estimator_error_study",
    operation="measurement.calibration.estimator_error_comparison",
)
def estimator_error_study(
    x_design: Sequence[float],
    slope: float,
    intercept: float,
    sigma: float,
    x0_values: Sequence[float],
    *,
    replications: int = 2000,
    new_replicates: int = 1,
    seed: int | RandomStream | None = None,
) -> EstimatorErrorStudy:
    """Simulate the bias and mean squared error of both estimators.

    Each replication draws a calibration data set
    ``z_i = a x_i + b + sigma e_i`` at the design levels and, for every true
    ``x0``, a new indication ``a x0 + b + sigma e / sqrt(m)``; both estimators
    are applied to the same data (paired comparison). The squared errors are
    heavy-tailed for the classical estimator when ``a / se(a)`` is small, so
    the Monte Carlo standard error of each mean squared error is reported
    [EQ-MEAS-CAL-025].

    Args:
        x_design: Calibration reference levels (exact, at least three).
        slope: True slope, non-zero.
        intercept: True intercept.
        sigma: True standard deviation of one indication, positive.
        x0_values: True reference values at which to evaluate the estimators.
        replications: Number of simulated calibrations (at least 10).
        new_replicates: Number ``m`` of readings averaged in the new indication.
        seed: Seed or stream; ``None`` draws OS entropy (not reproducible).

    Returns:
        The study with the seed that was used.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-025], [REF-OSBORNE-1991].

    """
    xs = _reals(x_design, "x_design")
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    sd = require_finite_real(sigma, name="sigma")
    if len(xs) < 3 or max(xs) == min(xs):
        raise ValueError("the design needs at least three levels, not all equal")
    if a == 0.0 or sd <= 0.0:
        raise ValueError("slope must be non-zero and sigma positive")
    x0s = _reals(x0_values, "x0_values")
    if not x0s:
        raise ValueError("x0_values must not be empty")
    reps = _count(replications, "replications", 10)
    m = _count(new_replicates, "new_replicates", 1)
    stream = resolve_stream(seed)
    rng = stream.child("estimator-error-study").generator()
    errors: list[list[tuple[float, float]]] = [[] for _ in x0s]
    for _ in range(reps):
        zs = [a * v + b + sd * rng.gauss(0.0, 1.0) for v in xs]
        for k, x0 in enumerate(x0s):
            z0 = a * x0 + b + sd / math.sqrt(m) * rng.gauss(0.0, 1.0)
            cmp = compare_inverse_estimators(xs, zs, z0)
            errors[k].append((cmp.x_classical - x0, cmp.x_inverse - x0))
    rows = []
    for x0, pairs in zip(x0s, errors, strict=True):
        ec = [p[0] for p in pairs]
        ei = [p[1] for p in pairs]
        sq_c = [v * v for v in ec]
        sq_i = [v * v for v in ei]
        rows.append(
            EstimatorErrorRow(
                x0,
                math.fsum(ec) / reps,
                math.fsum(ei) / reps,
                math.fsum(sq_c) / reps,
                math.fsum(sq_i) / reps,
                _mcse(sq_c),
                _mcse(sq_i),
            )
        )
    return EstimatorErrorStudy(tuple(rows), reps, stream.seed)


@_equation("EQ-MEAS-CAL-025")
def _mcse(values: Sequence[float]) -> float:
    """Return the Monte Carlo standard error of a sample mean.

    Args:
        values: Independent replication values (at least two).

    Returns:
        ``sqrt(var / n)`` with the unbiased sample variance.

    References:
        [EQ-MEAS-CAL-025]. No other equation is evaluated.

    """
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(var / n)


# --------------------------------------------- Bayesian inverse prediction


@dataclass(frozen=True)
class InversePrior:
    """A declared proper prior for the unknown reference value ``x0``.

    Build it with :meth:`uniform` or :meth:`normal`.

    Args:
        kind: ``"uniform"`` or ``"normal"``.
        first: Lower limit (uniform) or mean (normal).
        second: Upper limit (uniform) or standard deviation (normal).

    References:
        [EQ-MEAS-CAL-026], [REF-HOADLEY-1970].

    """

    kind: str
    first: float
    second: float

    @_equation("EQ-MEAS-CAL-026")
    def __post_init__(self) -> None:
        """Validate the prior.

        Raises:
            ValueError: If the kind is unknown or the parameters are invalid.

        References:
            [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(self.first, name="prior parameter")
        hi = require_finite_real(self.second, name="prior parameter")
        if self.kind == "uniform":
            if not lo < hi:
                raise ValueError("a uniform prior needs lower < upper")
        elif self.kind == "normal":
            if not hi > 0.0:
                raise ValueError("a normal prior needs a positive standard deviation")
        else:
            raise ValueError("prior kind must be 'uniform' or 'normal'")

    @classmethod
    @_equation("EQ-MEAS-CAL-026")
    def uniform(cls, lower: float, upper: float) -> InversePrior:
        """Return the uniform prior on ``[lower, upper]``.

        Args:
            lower: Lower limit.
            upper: Upper limit, larger than ``lower``.

        Returns:
            The prior.

        References:
            [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

        """
        return cls("uniform", lower, upper)

    @classmethod
    @_equation("EQ-MEAS-CAL-026")
    def normal(cls, mean: float, sd: float) -> InversePrior:
        """Return the normal prior ``N(mean, sd^2)``.

        Args:
            mean: Prior mean.
            sd: Positive prior standard deviation.

        Returns:
            The prior.

        References:
            [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

        """
        return cls("normal", mean, sd)

    @_equation("EQ-MEAS-CAL-026")
    def describe(self) -> str:
        """Return the prior as text, to be stored with the result.

        Returns:
            For example ``"uniform on [0, 10]"``.

        References:
            [EQ-MEAS-CAL-026]. No mathematical equation is evaluated.

        """
        if self.kind == "uniform":
            return f"uniform on [{self.first:g}, {self.second:g}]"
        return f"normal, mean {self.first:g}, sd {self.second:g}"


@dataclass(frozen=True)
class BayesianInversePrediction:
    """Posterior of an unknown reference value from a new indication.

    Args:
        mean: Posterior mean of ``x0``.
        sd: Posterior standard deviation.
        median: Posterior median.
        mode: Grid point of the highest density.
        lower: Lower limit of the equal-tailed credible interval.
        upper: Upper limit of the equal-tailed credible interval.
        level: Credible level.
        prior: Text description of the declared prior on ``x0``.
        x_classical: The classical estimate, for comparison.
        grid: Grid of ``x0`` values.
        density: Normalised posterior density at the grid points.
        edge_density_ratio: Larger end-point density over the maximum; a
            value that is not small means the grid cuts the posterior (a
            truncation by a uniform prior is declared, any other is not).
        dof: Calibration degrees of freedom ``n - 2``.

    References:
        [EQ-MEAS-CAL-026], [REF-HOADLEY-1970].

    """

    mean: float
    sd: float
    median: float
    mode: float
    lower: float
    upper: float
    level: float
    prior: str
    x_classical: float
    grid: tuple[float, ...]
    density: tuple[float, ...]
    edge_density_ratio: float
    dof: int


@_equation("EQ-MEAS-CAL-026")
@_source("REF-HOADLEY-1970", where=None, relation="background")
@_scientific_method(
    "uncertis.bayesian_inverse_prediction",
    operation="measurement.calibration.inverse_prediction_posterior",
)
def bayesian_inverse_prediction(
    x: Sequence[float],
    z: Sequence[float],
    z_new: float,
    prior: InversePrior,
    *,
    new_replicates: int = 1,
    level: float = 0.95,
    grid_size: int = 4001,
    grid_range: tuple[float, float] | None = None,
) -> BayesianInversePrediction:
    """Return the posterior of ``x0`` for a straight-line calibration.

    Model: ``z_i ~ N(a x_i + b, s^2)`` for the calibration data and the mean
    of ``m`` new readings ``z0 ~ N(a x0 + b, s^2 / m)``, with a flat prior on
    ``(a, b)``, ``p(s) ~ 1 / s`` and the declared proper prior on ``x0``.
    Integrating ``(a, b, s)`` out gives, up to a constant,
    ``p(x0 | data) ~ prior(x0) Sxx_w^(-1/2) R^(-(n - 1) / 2)`` with the
    weighted centred sums of the ``n`` calibration points and one point of
    weight ``m`` at ``(x0, z0)``, and ``R = Szz_w - Sxz_w^2 / Sxx_w``
    [EQ-MEAS-CAL-026]. The density is evaluated on a grid and integrated by the
    trapezoid rule. With an improper (flat, unbounded) prior on ``x0`` the
    posterior is not normalisable (its tail decays like ``1 / x0``), which is
    why a proper prior must be declared [REF-HOADLEY-1970].

    Args:
        x: Calibration reference values (exact, at least three, distinct).
        z: Calibration indications.
        z_new: The new indication (the mean of ``new_replicates`` readings).
        prior: The declared prior on ``x0`` (:class:`InversePrior`).
        new_replicates: Number ``m`` of readings averaged in ``z_new``.
        level: Credible level of the equal-tailed interval.
        grid_size: Number of grid points (at least 101).
        grid_range: ``(low, high)`` of the grid for a normal prior (default
            the prior mean plus or minus eight standard deviations); not
            allowed for a uniform prior, whose grid is its support.

    Returns:
        The posterior summary with the grid and the normalised density.

    Raises:
        ValueError: If an input is invalid, ``grid_range`` is given with a
            uniform prior, or the data and the new indication lie exactly on
            a line.

    References:
        [EQ-MEAS-CAL-026], [REF-HOADLEY-1970].

    """
    xs, zs = _line_data(x, z)
    z0 = require_finite_real(z_new, name="z_new")
    m = _count(new_replicates, "new_replicates", 1)
    lv = _level(level)
    npts = _count(grid_size, "grid_size", 101)
    if not isinstance(prior, InversePrior):
        raise TypeError("prior must be an InversePrior")
    if prior.kind == "uniform":
        if grid_range is not None:
            raise ValueError("grid_range is not allowed with a uniform prior")
        lo, hi = prior.first, prior.second
    elif grid_range is None:
        lo, hi = prior.first - 8.0 * prior.second, prior.first + 8.0 * prior.second
    else:
        lo = require_finite_real(grid_range[0], name="grid_range")
        hi = require_finite_real(grid_range[1], name="grid_range")
        if not lo < hi:
            raise ValueError("grid_range needs low < high")
    n = len(xs)
    mx, mz, sxx, szz, sxz = _centred_sums(xs, zs)
    pull = n * m / (n + m)
    step = (hi - lo) / (npts - 1)
    grid = tuple(lo + i * step for i in range(npts))
    logd = []
    for g in grid:
        dx, dz = g - mx, z0 - mz
        sxx_w = sxx + pull * dx * dx
        sxz_w = sxz + pull * dx * dz
        szz_w = szz + pull * dz * dz
        resid = szz_w - sxz_w * sxz_w / sxx_w
        if not resid > 1e-14 * szz_w:
            raise ValueError(
                "the calibration data and the new indication lie on a line: "
                "the residual scale is zero"
            )
        lp = (
            0.0
            if prior.kind == "uniform"
            else -0.5 * ((g - prior.first) / prior.second) ** 2
        )
        logd.append(lp - 0.5 * math.log(sxx_w) - 0.5 * (n - 1) * math.log(resid))
    summary = _grid_summary(grid, logd, lv)
    a = sxz / sxx if sxx > 0.0 else 0.0
    x_classical = mx + (z0 - mz) / a if a != 0.0 else math.nan
    return BayesianInversePrediction(
        summary.mean,
        summary.sd,
        summary.median,
        summary.mode,
        summary.lower,
        summary.upper,
        lv,
        prior.describe(),
        x_classical,
        grid,
        summary.density,
        summary.edge_ratio,
        n - 2,
    )


# ------------------------------------------------------ dark uncertainty


@_equation("EQ-MEAS-CAL-027")
def _weighted_line(
    xs: Sequence[float], zs: Sequence[float], weights: Sequence[float]
) -> tuple[float, float, float, float, float, float]:
    """Fit a weighted line and return its pieces.

    Args:
        xs: Reference values.
        zs: Indications.
        weights: Positive weights.

    Returns:
        ``(slope, intercept, weighted RSS, sum of weights, weighted Sxx,
        weighted mean of x)``.

    References:
        [EQ-MEAS-CAL-027].

    """
    sw = math.fsum(weights)
    xb = math.fsum(w * v for w, v in zip(weights, xs, strict=True)) / sw
    zb = math.fsum(w * v for w, v in zip(weights, zs, strict=True)) / sw
    sxx = math.fsum(w * (v - xb) ** 2 for w, v in zip(weights, xs, strict=True))
    sxz = math.fsum(
        w * (p - xb) * (q - zb) for w, p, q in zip(weights, xs, zs, strict=True)
    )
    a = sxz / sxx
    b = zb - a * xb
    rss = math.fsum(
        w * (q - a * p - b) ** 2 for w, p, q in zip(weights, xs, zs, strict=True)
    )
    return a, b, rss, sw, sxx, xb


@_equation("EQ-MEAS-CAL-027")
def _dark_criterion(
    xs: Sequence[float],
    zs: Sequence[float],
    us: Sequence[float],
    tau2: float,
    restricted: bool,
) -> float:
    """Return the profile log likelihood of the dark variance.

    Args:
        xs: Reference values.
        zs: Indications.
        us: Stated standard uncertainties of the indications.
        tau2: Dark variance, non-negative.
        restricted: ``True`` for the restricted (REML) criterion.

    Returns:
        ``-(k / 2) ln(2 pi) - (1/2) sum ln(u_i^2 + tau2) - S / 2``, minus
        ``(1/2) ln det(X' W X)`` when restricted, with ``k = n`` (ML) or
        ``n - 2`` (REML) and ``S`` the weighted residual sum of squares of
        the weighted line.

    References:
        [EQ-MEAS-CAL-027].

    """
    var = [u * u + tau2 for u in us]
    _a, _b, rss, sw, sxx, _xb = _weighted_line(xs, zs, [1.0 / v for v in var])
    n = len(xs)
    value = -0.5 * math.fsum(math.log(v) for v in var) - 0.5 * rss
    if restricted:
        return (
            value - 0.5 * math.log(sw * sxx) - 0.5 * (n - 2) * math.log(2.0 * math.pi)
        )
    return value - 0.5 * n * math.log(2.0 * math.pi)


@_equation("EQ-MEAS-CAL-027")
def _dark_gradient(
    xs: Sequence[float],
    zs: Sequence[float],
    us: Sequence[float],
    tau2: float,
    restricted: bool,
) -> float:
    """Return the derivative of the profile criterion with respect to ``tau2``.

    Args:
        xs: Reference values.
        zs: Indications.
        us: Stated standard uncertainties.
        tau2: Dark variance.
        restricted: Whether the restricted criterion is used.

    Returns:
        ``(1/2) (sum w^2 r^2 - sum w)``, plus ``(1/2) sum w^2 h_i`` when
        restricted, with ``h_i = 1 / sum(w) + (x_i - xbar_w)^2 / Sxx_w``.

    References:
        [EQ-MEAS-CAL-027].

    """
    w = [1.0 / (u * u + tau2) for u in us]
    a, b, _rss, sw, sxx, xb = _weighted_line(xs, zs, w)
    total = math.fsum(
        wi * wi * (q - a * p - b) ** 2 - wi for wi, p, q in zip(w, xs, zs, strict=True)
    )
    if restricted:
        total += math.fsum(
            wi * wi * (1.0 / sw + (p - xb) ** 2 / sxx)
            for wi, p in zip(w, xs, strict=True)
        )
    return 0.5 * total


@dataclass(frozen=True)
class DarkUncertaintyFit:
    """A straight-line calibration with a dark (between-standard) variance.

    The indications follow ``z_i ~ N(a x_i + b, u_i^2 + tau^2)`` with the
    stated standard uncertainties ``u_i`` and one extra variance ``tau^2``;
    a shared offset of all standards is absorbed by the intercept and is not
    dark uncertainty.

    Args:
        method: ``"ml"`` or ``"reml"``.
        slope: Slope fitted with the dark variance included.
        intercept: Intercept fitted with the dark variance included.
        tau: Estimated dark standard deviation (zero on the boundary).
        covariance: Covariance of ``(slope, intercept)`` with the dark term.
        slope_stated: Slope of the fit that uses the stated uncertainties only.
        intercept_stated: Intercept of that fit.
        covariance_stated: Covariance of ``(slope, intercept)`` from the
            stated uncertainties only (the baseline, reported separately).
        chi_square_stated: Weighted residual sum of squares of the baseline.
        dof: ``n - 2``.
        log_likelihood: Criterion at the estimate.
        log_likelihood_stated: Criterion at ``tau = 0``.
        lr_statistic: ``2 (log_likelihood - log_likelihood_stated)``; ``tau = 0``
            is on the boundary of the parameter space, so its reference
            distribution is not the ordinary chi-square and none is given.
        at_boundary: Whether the estimate is zero.
        n: Number of points.

    References:
        [EQ-MEAS-CAL-027], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022],
        [REF-THOMPSON-ELLISON-2011].

    """

    method: str
    slope: float
    intercept: float
    tau: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    slope_stated: float
    intercept_stated: float
    covariance_stated: tuple[tuple[float, float], tuple[float, float]]
    chi_square_stated: float
    dof: int
    log_likelihood: float
    log_likelihood_stated: float
    lr_statistic: float
    at_boundary: bool
    n: int

    @property
    @_equation("EQ-MEAS-CAL-027")
    def u_slope(self) -> float:
        """Return the standard uncertainty of the slope with the dark term.

        References:
            [EQ-MEAS-CAL-027]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance[0][0])

    @property
    @_equation("EQ-MEAS-CAL-027")
    def u_slope_stated(self) -> float:
        """Return the standard uncertainty of the slope from stated values only.

        References:
            [EQ-MEAS-CAL-027]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance_stated[0][0])


@_equation("EQ-MEAS-CAL-027")
def _line_covariance(
    weights: Sequence[float], xs: Sequence[float], zs: Sequence[float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``(X' W X)^-1`` for ``(slope, intercept)``.

    Args:
        weights: Positive weights (inverse variances).
        xs: Reference values.
        zs: Indications (unused except for the common weighted-line routine).

    Returns:
        The 2 by 2 covariance under known variances.

    References:
        [EQ-MEAS-CAL-027].

    """
    _a, _b, _rss, sw, sxx, xb = _weighted_line(xs, zs, weights)
    return (
        (1.0 / sxx, -xb / sxx),
        (-xb / sxx, 1.0 / sw + xb * xb / sxx),
    )


@_equation("EQ-MEAS-CAL-027")
def _uncertainties(u: Sequence[float] | float, n: int) -> tuple[float, ...]:
    """Expand and validate stated standard uncertainties.

    Args:
        u: A positive scalar or one positive value per point.
        n: Number of points.

    Returns:
        The standard uncertainties as a tuple.

    Raises:
        ValueError: If a value is not positive and finite or the length is wrong.

    References:
        [EQ-MEAS-CAL-027]. No mathematical equation is evaluated.

    """
    if isinstance(u, int | float):
        us = (require_finite_real(u, name="u"),) * n
    else:
        us = _reals(u, "u")
    if len(us) != n:
        raise ValueError("u must be a scalar or have one value per point")
    if any(v <= 0.0 for v in us):
        raise ValueError("stated standard uncertainties must be positive")
    return us


@_equation("EQ-MEAS-CAL-027")
@_source("REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022", where=None, relation="background")
@_source("REF-THOMPSON-ELLISON-2011", where=None, relation="background")
@_scientific_method(
    "uncertis.dark_uncertainty_fit",
    operation="measurement.calibration.dark_uncertainty_estimate",
)
def dark_uncertainty_fit(
    x: Sequence[float],
    z: Sequence[float],
    u: Sequence[float] | float,
    *,
    method: str = "ml",
) -> DarkUncertaintyFit:
    """Fit a line with an extra between-standard variance, jointly.

    The profile criterion in ``tau^2`` (the line is the weighted line for the
    weights ``1 / (u_i^2 + tau^2)``) is maximised over ``tau^2 >= 0`` by a
    geometric scan, a bisection on its derivative inside the best cell and a
    comparison with the boundary ``tau = 0`` [EQ-MEAS-CAL-027]. With equal
    stated uncertainties ``u`` the ML estimate is
    ``tau^2 = RSS / n - u^2`` and the REML estimate
    ``tau^2 = RSS / (n - 2) - u^2`` (zero when negative). The result keeps the
    stated-only fit and covariance beside the dark-uncertainty ones, and does
    not inflate anything when the data agree with the stated values.

    Args:
        x: Reference values (exact, at least three, not all equal).
        z: Indications.
        u: Stated standard uncertainty of an indication (positive scalar or
            one value per point).
        method: ``"ml"`` or ``"reml"``.

    Returns:
        The fit.

    Raises:
        ValueError: If an input is invalid, the method is unknown, or the
            criterion keeps increasing to the end of the search range.

    References:
        [EQ-MEAS-CAL-027], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022],
        [REF-THOMPSON-ELLISON-2011].

    """
    xs, zs = _line_data(x, z)
    n = len(xs)
    us = _uncertainties(u, n)
    if method not in ("ml", "reml"):
        raise ValueError("method must be 'ml' or 'reml'")
    restricted = method == "reml"
    w0 = [1.0 / (v * v) for v in us]
    a0, b0, rss0, _sw, _sxx, _xb = _weighted_line(xs, zs, w0)
    spread = math.fsum((q - a0 * p - b0) ** 2 for p, q in zip(xs, zs, strict=True)) / n
    scale = max(spread, math.fsum(v * v for v in us) / n)
    grid = [0.0] + [scale * 10.0 ** (-10.0 + 14.0 * i / 140.0) for i in range(141)]
    crit = [_dark_criterion(xs, zs, us, t, restricted) for t in grid]
    best = max(range(len(grid)), key=lambda i: crit[i])
    if best == len(grid) - 1:
        raise ValueError("the criterion does not have a maximum in the search range")
    tau2 = grid[best]
    lo, hi = grid[max(best - 1, 0)], grid[best + 1]
    g_lo = _dark_gradient(xs, zs, us, lo, restricted)
    g_hi = _dark_gradient(xs, zs, us, hi, restricted)
    if g_lo > 0.0 > g_hi:
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if _dark_gradient(xs, zs, us, mid, restricted) > 0.0:
                lo = mid
            else:
                hi = mid
        cand = 0.5 * (lo + hi)
        if _dark_criterion(xs, zs, us, cand, restricted) >= crit[best]:
            tau2 = cand
    w = [1.0 / (v * v + tau2) for v in us]
    a, b, _rss, _sw2, _sxx2, _xb2 = _weighted_line(xs, zs, w)
    ll = _dark_criterion(xs, zs, us, tau2, restricted)
    ll0 = crit[0]
    return DarkUncertaintyFit(
        method,
        a,
        b,
        math.sqrt(tau2),
        _line_covariance(w, xs, zs),
        a0,
        b0,
        _line_covariance(w0, xs, zs),
        rss0,
        n - 2,
        ll,
        ll0,
        2.0 * (ll - ll0),
        tau2 == 0.0,
        n,
    )


@dataclass(frozen=True)
class DarkUncertaintyPosterior:
    """Posterior of the dark standard deviation on a grid.

    Args:
        tau_max: Declared upper bound of the uniform prior on ``tau``.
        mean: Posterior mean of ``tau``.
        sd: Posterior standard deviation.
        median: Posterior median.
        mode: Grid point of the highest density.
        lower: Lower limit of the equal-tailed credible interval.
        upper: Upper limit of the equal-tailed credible interval.
        level: Credible level.
        grid: Grid of ``tau`` values.
        density: Normalised density.
        edge_density_ratio: Density at the upper bound over the maximum; a
            value that is not small means the declared bound shapes the result.

    References:
        [EQ-MEAS-CAL-028], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022].

    """

    tau_max: float
    mean: float
    sd: float
    median: float
    mode: float
    lower: float
    upper: float
    level: float
    grid: tuple[float, ...]
    density: tuple[float, ...]
    edge_density_ratio: float


@_equation("EQ-MEAS-CAL-028")
@_source("REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.dark_uncertainty_posterior",
    operation="measurement.calibration.posterior_summary",
)
def dark_uncertainty_posterior(
    x: Sequence[float],
    z: Sequence[float],
    u: Sequence[float] | float,
    tau_max: float,
    *,
    level: float = 0.95,
    grid_size: int = 2001,
) -> DarkUncertaintyPosterior:
    """Return the posterior of ``tau`` for a uniform prior on ``[0, tau_max]``.

    With a flat prior on ``(slope, intercept)`` the marginal likelihood of
    ``tau`` is the exponential of the restricted criterion of
    :func:`dark_uncertainty_fit`, so the posterior is
    ``p(tau | data) ~ exp(l_R(tau^2))`` on ``[0, tau_max]`` [EQ-MEAS-CAL-028].
    The bound is a declared part of the model; it is not chosen by the data.

    Args:
        x: Reference values.
        z: Indications.
        u: Stated standard uncertainties (positive scalar or one per point).
        tau_max: Positive upper bound of the prior on ``tau``.
        level: Credible level of the equal-tailed interval.
        grid_size: Number of grid points (at least 101).

    Returns:
        The posterior summary.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-028], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022].

    """
    xs, zs = _line_data(x, z)
    us = _uncertainties(u, len(xs))
    top = require_finite_real(tau_max, name="tau_max")
    if top <= 0.0:
        raise ValueError("tau_max must be positive")
    lv = _level(level)
    npts = _count(grid_size, "grid_size", 101)
    grid = tuple(top * i / (npts - 1) for i in range(npts))
    logd = [_dark_criterion(xs, zs, us, t * t, True) for t in grid]
    s = _grid_summary(grid, logd, lv, upper_edge_only=True)
    return DarkUncertaintyPosterior(
        top,
        s.mean,
        s.sd,
        s.median,
        s.mode,
        s.lower,
        s.upper,
        lv,
        grid,
        s.density,
        s.edge_ratio,
    )


@_equation("EQ-MEAS-CAL-028")
@_source("REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.dark_uncertainty_prior_sensitivity",
    operation="measurement.calibration.dark_uncertainty_posterior",
)
def dark_uncertainty_prior_sensitivity(
    x: Sequence[float],
    z: Sequence[float],
    u: Sequence[float] | float,
    tau_max_values: Sequence[float],
    *,
    level: float = 0.95,
    grid_size: int = 2001,
) -> tuple[DarkUncertaintyPosterior, ...]:
    """Return the posterior of ``tau`` for several declared prior bounds.

    A prior-sensitivity study of the roadmap: the posterior summaries for
    each bound, so that the dependence on the declared prior is visible
    [EQ-MEAS-CAL-028].

    Args:
        x: Reference values.
        z: Indications.
        u: Stated standard uncertainties.
        tau_max_values: At least two positive bounds.
        level: Credible level.
        grid_size: Grid points per posterior.

    Returns:
        One posterior per bound, in the given order.

    Raises:
        ValueError: If fewer than two bounds are given or one is invalid.

    References:
        [EQ-MEAS-CAL-028], [REF-POSSOLO-KOEPKE-NEWTON-WINCHESTER-2022].

    """
    bounds = _reals(tau_max_values, "tau_max_values")
    if len(bounds) < 2:
        raise ValueError("a sensitivity study needs at least two bounds")
    return tuple(
        dark_uncertainty_posterior(x, z, u, t, level=level, grid_size=grid_size)
        for t in bounds
    )


# --------------------------------------------------------- coverage study


@dataclass(frozen=True)
class CalibrationCoverageStudy:
    """Simulated coverage of the inverse-prediction interval.

    Args:
        replications: Number of independent simulated calibrations.
        covered: Number whose interval contains the true reference value.
        coverage: ``covered / replications``.
        mcse: Binomial Monte Carlo standard error of ``coverage``,
            ``sqrt(p (1 - p) / R)`` at the observed ``p``.
        nominal: Level (single use) or ``P`` (multiple use) that the interval
            is meant to reach.
        z_score: ``(coverage - nominal) / sqrt(nominal (1 - nominal) / R)``.
        unbounded_fraction: Share of intervals that are not bounded (a
            superset is used for the membership test; nothing is truncated).
        mean_length: Mean length of the bounded intervals, ``None`` if none.
        procedure: The interval construction.
        guarantee: The statement the coverage is compared with.
        seed: Seed of the root stream that was used.

    References:
        [EQ-MEAS-CAL-029], [EQ-MEAS-CAL-017].

    """

    replications: int
    covered: int
    coverage: float
    mcse: float
    nominal: float
    z_score: float
    unbounded_fraction: float
    mean_length: float | None
    procedure: str
    guarantee: str
    seed: int


@_equation("EQ-MEAS-CAL-017")
@_equation("EQ-MEAS-CAL-029")
@_scientific_method(
    "uncertis.calibration_coverage_study",
    operation="measurement.calibration.coverage_study",
)
def calibration_coverage_study(
    x_design: Sequence[float],
    slope: float,
    intercept: float,
    sigma: float,
    x0: float,
    *,
    replications: int = 2000,
    level: float = 0.95,
    new_replicates: int = 1,
    multiple_use: tuple[float, float] | None = None,
    seed: int | RandomStream | None = None,
) -> CalibrationCoverageStudy:
    """Simulate the coverage of the inverse-prediction interval of a line.

    The true parameters are declared. Each replication draws a calibration
    data set ``z_i = a x_i + b + sigma e_i`` at the design levels and the mean
    of ``m`` new readings at the true ``x0``, builds the interval of
    :func:`~uncertis.measurement.calibration.calibration_nonlinear.calibration_inverse_interval`
    (single use, or multiple use with ``(P, alpha)``) and records whether
    ``x0`` belongs to it, using the exact set (rays and the whole line
    included) and never a truncated one [EQ-MEAS-CAL-029]. For the
    single-use interval the confidence is exact, so the observed coverage
    differs from ``level`` only by the binomial Monte Carlo error. For the
    multiple-use interval the per-interval coverage is not the guaranteed
    quantity (a proportion ``P`` of an unlimited number of intervals with
    confidence ``1 - alpha``); the study reports it against ``P`` as a check
    of conservatism.

    Args:
        x_design: Calibration reference levels (exact, at least three).
        slope: True slope, non-zero.
        intercept: True intercept.
        sigma: True standard deviation of one indication, positive.
        x0: True reference value of the new indication.
        replications: Number of simulated calibrations (at least 10).
        level: Confidence of the single-use interval.
        new_replicates: Number ``m`` of readings averaged in the new indication.
        multiple_use: ``None`` or ``(P, alpha)``.
        seed: Seed or stream; ``None`` draws OS entropy (not reproducible).

    Returns:
        The study with its Monte Carlo standard error.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-029], [EQ-MEAS-CAL-017].

    """
    xs = _reals(x_design, "x_design")
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    sd = require_finite_real(sigma, name="sigma")
    true_x = require_finite_real(x0, name="x0")
    if len(xs) < 3 or max(xs) == min(xs):
        raise ValueError("the design needs at least three levels, not all equal")
    if a == 0.0 or sd <= 0.0:
        raise ValueError("slope must be non-zero and sigma positive")
    reps = _count(replications, "replications", 10)
    m = _count(new_replicates, "new_replicates", 1)
    lv = _level(level)
    stream = resolve_stream(seed)
    rng = stream.child("calibration-coverage").generator()
    n = len(xs)
    xbar = math.fsum(xs) / n
    sxx = math.fsum((v - xbar) ** 2 for v in xs)
    covered = 0
    unbounded = 0
    lengths: list[float] = []
    procedure = ""
    guarantee = ""
    nominal = lv
    for _ in range(reps):
        zs = [a * v + b + sd * rng.gauss(0.0, 1.0) for v in xs]
        z0 = a * true_x + b + sd / math.sqrt(m) * rng.gauss(0.0, 1.0)
        ci = calibration_inverse_interval(
            xs, zs, z0, level=lv, multiple_use=multiple_use, new_replicates=m
        )
        procedure, guarantee = ci.procedure, ci.guarantee
        if multiple_use is None:
            assert ci.fieller is not None
            inside = ci.fieller.contains(true_x - xbar)
        else:
            nominal = multiple_use[0]
            assert ci.half_width_factors is not None
            fit = ols_line(xs, zs)
            s_hat = math.sqrt(fit.objective / fit.dof)
            h = 1.0 / n + (true_x - xbar) ** 2 / sxx
            c_band, c_sigma = ci.half_width_factors
            inside = abs(z0 - (fit.slope * true_x + fit.intercept)) <= s_hat * (
                c_band * math.sqrt(h) + c_sigma
            )
        covered += int(inside)
        if ci.bounded:
            lengths.append(ci.upper - ci.lower)
        else:
            unbounded += 1
    p_hat = covered / reps
    return CalibrationCoverageStudy(
        reps,
        covered,
        p_hat,
        math.sqrt(p_hat * (1.0 - p_hat) / reps),
        nominal,
        (p_hat - nominal) / math.sqrt(nominal * (1.0 - nominal) / reps),
        unbounded / reps,
        math.fsum(lengths) / len(lengths) if lengths else None,
        procedure,
        guarantee,
        stream.seed,
    )
