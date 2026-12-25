"""Standard errors of the structural line and a Bayesian errors-in-variables line.

Two extensions of
:func:`uncertis.measurement.calibration.calibration_bayes.structural_line_fit` (the
structural errors-in-variables straight line ``z = a xi + b`` with normal true reference
values ``xi``):

- :func:`structural_standard_errors` gives the asymptotic covariance of the
  maximum-likelihood estimates by the delta method on the moment equations
  [EQ-MEAS-CAL-030]; :func:`structural_bootstrap` resamples the pairs and
  refits [EQ-MEAS-CAL-031]; :func:`structural_se_study` compares the Wald
  intervals of both with the nominal level on seeded simulations
  [EQ-MEAS-CAL-031].
- :func:`bayesian_eiv_line` is a Gibbs sampler for the straight line with
  latent reference values and known error variances. Every full conditional is
  a conjugate normal or inverse-gamma law [EQ-MEAS-CAL-032];
  :func:`eiv_full_conditional` returns its parameters and
  :func:`eiv_log_joint` the unnormalised log density they come from.
  :func:`bayesian_eiv_coverage_study` simulates the coverage of the credible
  interval of the slope with its Monte Carlo standard error
  [EQ-MEAS-CAL-033].

All formulas are derived here; the roadmap names the extensions without giving
them.

The module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-030], [EQ-MEAS-CAL-031], [EQ-MEAS-CAL-032],
    [EQ-MEAS-CAL-033], [EQ-MEAS-CAL-024], [REF-FULLER-1987],
    [REF-CARROLL-ET-AL-2006], [REF-EFRON-TIBSHIRANI-1993],
    [REF-GELMAN-ETAL-2013].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import open_level as _level
from uncertis.measurement.calibration.calibration import deming_slope, ols_line
from uncertis.measurement.calibration.calibration_bayes import (
    StructuralLineFit,
    _count,
    _line_data,
    _reals,
    _uncertainties,
    structural_line_fit,
)

PARAMETER_NAMES = (
    "slope",
    "intercept",
    "mean_true",
    "variance_true",
    "variance_x_error",
    "variance_z_error",
)

# ------------------------------------------------------------- helpers


@_equation("EQ-MEAS-CAL-031")
def _quantile(sorted_values: Sequence[float], p: float) -> float:
    """Return a linearly interpolated sample quantile.

    Args:
        sorted_values: Non-empty values in increasing order.
        p: Probability in ``[0, 1]``.

    Returns:
        The value at position ``p (m - 1)`` with linear interpolation.

    References:
        [EQ-MEAS-CAL-031]. The order statistics of the sample are
        interpolated; no other equation is evaluated.

    """
    m = len(sorted_values)
    pos = p * (m - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, m - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


@_equation("EQ-MEAS-CAL-031")
def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the unbiased standard deviation.

    Args:
        values: At least two values.

    Returns:
        ``(mean, sd)``.

    References:
        [EQ-MEAS-CAL-031]. No other equation is evaluated.

    """
    m = len(values)
    mean = math.fsum(values) / m
    var = math.fsum((v - mean) ** 2 for v in values) / (m - 1)
    return mean, math.sqrt(var)


# ------------------------------------------- delta-method standard errors


@_equation("EQ-MEAS-CAL-024")
@_equation("EQ-MEAS-CAL-030")
def _structural_map(
    moments: Sequence[float],
    lam: float | None,
    vx_known: float | None,
    vz_known: float | None,
) -> tuple[float, ...]:
    """Map the sample moments to the maximum-likelihood parameters.

    Args:
        moments: ``(mean_x, mean_z, Txx, Tzz, Txz)`` with the centred second
            moments divided by ``n``.
        lam: Variance ratio ``vz / vx`` (known-ratio model) or ``None``.
        vx_known: Known variance of the reference error or ``None``.
        vz_known: Known variance of the indication error or ``None``.

    Returns:
        ``(a, b, mu, s, vx, vz)``.

    Raises:
        ValueError: If the moments give a boundary solution.

    References:
        [EQ-MEAS-CAL-024], [EQ-MEAS-CAL-030].

    """
    mx, mz, txx, tzz, txz = moments
    if lam is not None:
        a = deming_slope(txx, tzz, txz, lam)
        vx = txx - txz / a
        if not vx > 0.0:
            raise ValueError("the data lie exactly on a line")
        s = txz / a
        vz = lam * vx
    else:
        assert vx_known is not None and vz_known is not None
        vx, vz = vx_known, vz_known
        p, q = txx / vx, tzz / vz
        c = txz / math.sqrt(vx * vz)
        r = 0.5 * (p + q) + math.sqrt(0.25 * (p - q) ** 2 + c * c)
        if not r > 1.0:
            raise ValueError("the stated variances explain all the spread")
        a = math.sqrt(vz / vx) * (r - p) / c
        s = (r - 1.0) / (1.0 / vx + a * a / vz)
    return a, mz - a * mx, mx, s, vx, vz


@_equation("EQ-MEAS-CAL-030")
def _moment_covariance(
    n: int, s11: float, s12: float, s22: float
) -> tuple[tuple[float, ...], ...]:
    """Return the asymptotic covariance of the sample moments.

    Args:
        n: Number of pairs.
        s11: Variance of ``x``.
        s12: Covariance of ``x`` and ``z``.
        s22: Variance of ``z``.

    Returns:
        The ``5 x 5`` covariance of ``(mean_x, mean_z, Txx, Tzz, Txz)`` for
        bivariate normal pairs: the means are independent of the second
        moments, ``Var(Txx) = 2 s11^2 / n``, ``Cov(Txx, Tzz) = 2 s12^2 / n``,
        ``Cov(Txx, Txz) = 2 s11 s12 / n``, ``Var(Txz) = (s11 s22 + s12^2) / n``.

    References:
        [EQ-MEAS-CAL-030].

    """
    k = 1.0 / n
    rows = (
        (s11, s12, 0.0, 0.0, 0.0),
        (s12, s22, 0.0, 0.0, 0.0),
        (0.0, 0.0, 2.0 * s11 * s11, 2.0 * s12 * s12, 2.0 * s11 * s12),
        (0.0, 0.0, 2.0 * s12 * s12, 2.0 * s22 * s22, 2.0 * s22 * s12),
        (0.0, 0.0, 2.0 * s11 * s12, 2.0 * s22 * s12, s11 * s22 + s12 * s12),
    )
    return tuple(tuple(k * v for v in row) for row in rows)


@dataclass(frozen=True)
class StructuralStandardErrors:
    """Delta-method covariance of the structural maximum-likelihood estimates.

    Args:
        fit: The fit the covariance belongs to.
        names: Parameter names, in the order of ``estimates``:
            ``slope``, ``intercept``, ``mean_true``, ``variance_true``,
            ``variance_x_error``, ``variance_z_error``.
        estimates: The maximum-likelihood values.
        covariance: ``6 x 6`` asymptotic covariance. Rows of parameters that
            are stated (the error variances of the known-variance model) are
            zero, and the variance of the indication error is the ratio times
            that of the reference error in the known-ratio model.
        std_errors: Square roots of the diagonal.
        n: Number of pairs.

    References:
        [EQ-MEAS-CAL-030], [REF-FULLER-1987].

    """

    fit: StructuralLineFit
    names: tuple[str, ...]
    estimates: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    std_errors: tuple[float, ...]
    n: int

    @_equation("EQ-MEAS-CAL-030")
    def std_error(self, name: str) -> float:
        """Return the standard error of one parameter.

        Args:
            name: One of :attr:`names`.

        Returns:
            Its asymptotic standard error.

        Raises:
            ValueError: If the name is unknown.

        References:
            [EQ-MEAS-CAL-030]. No other equation is evaluated.

        """
        if name not in self.names:
            raise ValueError(f"unknown parameter {name!r}")
        return self.std_errors[self.names.index(name)]

    @_equation("EQ-MEAS-CAL-030")
    def wald_interval(self, name: str, level: float = 0.95) -> tuple[float, float]:
        """Return the Wald interval ``estimate +- z_{(1+level)/2} se``.

        Args:
            name: One of :attr:`names`.
            level: Confidence level in ``(0, 1)``.

        Returns:
            ``(lower, upper)``.

        Raises:
            ValueError: If the name or the level is invalid.

        References:
            [EQ-MEAS-CAL-030].

        """
        lv = _level(level)
        if name not in self.names:
            raise ValueError(f"unknown parameter {name!r}")
        i = self.names.index(name)
        half = NormalDist().inv_cdf(0.5 + 0.5 * lv) * self.std_errors[i]
        return self.estimates[i] - half, self.estimates[i] + half


@_equation("EQ-MEAS-CAL-024")
@_equation("EQ-MEAS-CAL-030")
@_source("REF-FULLER-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.structural_standard_errors",
    operation="measurement.calibration.structural_line_uncertainty",
)
def structural_standard_errors(
    x: Sequence[float],
    z: Sequence[float],
    *,
    variance_ratio: float | None = None,
    u_x: float | None = None,
    u_z: float | None = None,
) -> StructuralStandardErrors:
    """Return the delta-method covariance of the structural ML estimates.

    The maximum-likelihood parameters are smooth functions of the five sample
    moments ``(mean_x, mean_z, Txx, Tzz, Txz)`` (the closed forms of
    [EQ-MEAS-CAL-024]). The moments are asymptotically normal with the
    covariance of :func:`_moment_covariance` evaluated at the fitted bivariate
    normal law, so ``Cov(theta) = J C J'`` with ``J`` the Jacobian of the map
    (central differences, relative step ``1e-6``) [EQ-MEAS-CAL-030]. ``J`` is
    taken at the moments that the fitted law implies; for the known-ratio model
    they equal the sample moments (five equations, five parameters) and the
    result is the inverse Fisher information. For known variances the five
    moments carry four parameters, and at the implied moments the delta method
    again gives the inverse expected information, because the
    maximum-likelihood estimate is efficient; at the sample moments it would
    differ by terms of order ``n^(-1/2)``.

    Args:
        x: Observed reference values.
        z: Indications.
        variance_ratio: ``vz / vx`` (known-ratio model).
        u_x: Known standard uncertainty of the reference values.
        u_z: Known standard uncertainty of the indications.

    Returns:
        The estimates, the covariance and the standard errors.

    Raises:
        ValueError: If the data or the options are invalid or the estimate is
            a boundary solution (as for
            :func:`~uncertis.measurement.calibration.calibration_bayes.structural_line_fit`).

    References:
        [EQ-MEAS-CAL-030], [EQ-MEAS-CAL-024], [REF-FULLER-1987].

    """
    xs, zs = _line_data(x, z)
    fit = structural_line_fit(xs, zs, variance_ratio=variance_ratio, u_x=u_x, u_z=u_z)
    n = len(xs)
    mx, mz = math.fsum(xs) / n, math.fsum(zs) / n
    txx = math.fsum((v - mx) ** 2 for v in xs) / n
    tzz = math.fsum((v - mz) ** 2 for v in zs) / n
    txz = math.fsum((p - mx) * (q - mz) for p, q in zip(xs, zs, strict=True)) / n
    moments = (mx, mz, txx, tzz, txz)
    lam = fit.variance_z_error / fit.variance_x_error
    if variance_ratio is not None:
        mode: tuple[float | None, float | None, float | None] = (lam, None, None)
    else:
        mode = (None, fit.variance_x_error, fit.variance_z_error)
    theta = _structural_map(moments, *mode)
    a_hat, s_hat = fit.slope, fit.variance_true
    # Jacobian at the moments the fitted law implies; they equal the sample
    # moments for a known ratio (five equations, five parameters).
    moments = (
        mx,
        mz,
        s_hat + fit.variance_x_error,
        a_hat * a_hat * s_hat + fit.variance_z_error,
        a_hat * s_hat,
    )
    scale = math.sqrt(txx * tzz)
    steps = (
        1e-6 * (abs(mx) + math.sqrt(txx) + math.sqrt(tzz)),
        1e-6 * (abs(mz) + math.sqrt(txx) + math.sqrt(tzz)),
        1e-6 * max(abs(txx), 1e-3 * scale),
        1e-6 * max(abs(tzz), 1e-3 * scale),
        1e-6 * max(abs(txz), 1e-3 * scale),
    )
    columns: list[tuple[float, ...]] = []
    for k, h in enumerate(steps):
        up, dn = list(moments), list(moments)
        up[k] += h
        dn[k] -= h
        f_up = _structural_map(up, *mode)
        f_dn = _structural_map(dn, *mode)
        columns.append(
            tuple((p - q) / (2.0 * h) for p, q in zip(f_up, f_dn, strict=True))
        )
    s11 = fit.variance_true + fit.variance_x_error
    s12 = fit.slope * fit.variance_true
    s22 = fit.slope**2 * fit.variance_true + fit.variance_z_error
    cmat = _moment_covariance(n, s11, s12, s22)
    m = len(theta)
    # J has rows = parameters, columns = moments; columns[k][i] = dtheta_i/dm_k.
    jc = [
        [math.fsum(columns[k][i] * cmat[k][j] for k in range(5)) for j in range(5)]
        for i in range(m)
    ]
    cov = tuple(
        tuple(math.fsum(jc[i][j] * columns[j][i2] for j in range(5)) for i2 in range(m))
        for i in range(m)
    )
    ses = tuple(math.sqrt(max(cov[i][i], 0.0)) for i in range(m))
    return StructuralStandardErrors(fit, PARAMETER_NAMES, theta, cov, ses, n)


# ------------------------------------------------------------- bootstrap


@dataclass(frozen=True)
class StructuralBootstrap:
    """Pairs bootstrap of the structural maximum-likelihood estimates.

    Args:
        names: Parameter names (see :class:`StructuralStandardErrors`).
        estimates: Estimates on the original data.
        std_errors: Standard deviations of the bootstrap draws.
        bias: Mean of the bootstrap draws minus the estimate.
        draws: One tuple of the six parameters per successful resample.
        replications: Number of resamples attempted.
        failed: Number of resamples whose fit was a boundary solution or
            otherwise refused; they are excluded and counted.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-031], [REF-EFRON-TIBSHIRANI-1993].

    """

    names: tuple[str, ...]
    estimates: tuple[float, ...]
    std_errors: tuple[float, ...]
    bias: tuple[float, ...]
    draws: tuple[tuple[float, ...], ...]
    replications: int
    failed: int
    seed: int

    @_equation("EQ-MEAS-CAL-031")
    @_source("REF-EFRON-TIBSHIRANI-1993", where=None, relation="background")
    def percentile_interval(
        self, name: str, level: float = 0.95
    ) -> tuple[float, float]:
        """Return the percentile interval of one parameter.

        Args:
            name: One of :attr:`names`.
            level: Confidence level in ``(0, 1)``.

        Returns:
            The ``(1 - level) / 2`` and ``(1 + level) / 2`` sample quantiles of
            the bootstrap draws (linear interpolation).

        Raises:
            ValueError: If the name or the level is invalid.

        References:
            [EQ-MEAS-CAL-031], [REF-EFRON-TIBSHIRANI-1993].

        """
        lv = _level(level)
        if name not in self.names:
            raise ValueError(f"unknown parameter {name!r}")
        i = self.names.index(name)
        col = sorted(d[i] for d in self.draws)
        return _quantile(col, 0.5 - 0.5 * lv), _quantile(col, 0.5 + 0.5 * lv)

    @_equation("EQ-MEAS-CAL-031")
    def wald_interval(self, name: str, level: float = 0.95) -> tuple[float, float]:
        """Return the normal interval with the bootstrap standard error.

        Args:
            name: One of :attr:`names`.
            level: Confidence level in ``(0, 1)``.

        Returns:
            ``estimate +- z_{(1+level)/2} se_boot``.

        Raises:
            ValueError: If the name or the level is invalid.

        References:
            [EQ-MEAS-CAL-031].

        """
        lv = _level(level)
        if name not in self.names:
            raise ValueError(f"unknown parameter {name!r}")
        i = self.names.index(name)
        half = NormalDist().inv_cdf(0.5 + 0.5 * lv) * self.std_errors[i]
        return self.estimates[i] - half, self.estimates[i] + half


@_equation("EQ-MEAS-CAL-024")
@_equation("EQ-MEAS-CAL-031")
def _fit_parameters(
    xs: Sequence[float],
    zs: Sequence[float],
    variance_ratio: float | None,
    u_x: float | None,
    u_z: float | None,
) -> tuple[float, ...]:
    """Fit the structural line and return the six parameters.

    Args:
        xs: Reference values.
        zs: Indications.
        variance_ratio: Known ratio or ``None``.
        u_x: Known reference uncertainty or ``None``.
        u_z: Known indication uncertainty or ``None``.

    Returns:
        ``(a, b, mu, s, vx, vz)``.

    References:
        [EQ-MEAS-CAL-024], [EQ-MEAS-CAL-031].

    """
    f = structural_line_fit(xs, zs, variance_ratio=variance_ratio, u_x=u_x, u_z=u_z)
    return (
        f.slope,
        f.intercept,
        f.mean_true,
        f.variance_true,
        f.variance_x_error,
        f.variance_z_error,
    )


@_equation("EQ-MEAS-CAL-031")
@_source("REF-EFRON-TIBSHIRANI-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.structural_bootstrap", operation="stats.inference.pairs_bootstrap"
)
def structural_bootstrap(
    x: Sequence[float],
    z: Sequence[float],
    *,
    variance_ratio: float | None = None,
    u_x: float | None = None,
    u_z: float | None = None,
    replications: int = 999,
    seed: int | RandomStream | None = None,
) -> StructuralBootstrap:
    """Bootstrap the structural estimates by resampling the pairs.

    Each replication draws ``n`` pairs ``(x_i, z_i)`` with replacement and
    refits with the same stated ratio or variances [EQ-MEAS-CAL-031]. A
    resample that cannot be fitted (all references equal, a zero
    cross-product, or stated variances that explain all of the spread) is
    counted in ``failed`` and left out; no value is substituted.

    Args:
        x: Observed reference values.
        z: Indications.
        variance_ratio: ``vz / vx`` (known-ratio model).
        u_x: Known standard uncertainty of the reference values.
        u_z: Known standard uncertainty of the indications.
        replications: Number of resamples (at least 20).
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The bootstrap summary.

    Raises:
        ValueError: If the data or options are invalid, or fewer than two
            resamples could be fitted.

    References:
        [EQ-MEAS-CAL-031], [REF-EFRON-TIBSHIRANI-1993].

    """
    xs, zs = _line_data(x, z)
    base = _fit_parameters(xs, zs, variance_ratio, u_x, u_z)
    reps = _count(replications, "replications", 20)
    stream = resolve_stream(seed)
    rng = stream.child("structural-bootstrap").generator()
    n = len(xs)
    draws: list[tuple[float, ...]] = []
    failed = 0
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        try:
            draws.append(
                _fit_parameters(
                    [xs[i] for i in idx], [zs[i] for i in idx], variance_ratio, u_x, u_z
                )
            )
        except ValueError:
            failed += 1
    if len(draws) < 2:
        raise ValueError("fewer than two bootstrap resamples could be fitted")
    ses, bias = [], []
    for i in range(len(base)):
        col = [d[i] for d in draws]
        mean, sd = _mean_sd(col)
        ses.append(sd)
        bias.append(mean - base[i])
    return StructuralBootstrap(
        PARAMETER_NAMES,
        base,
        tuple(ses),
        tuple(bias),
        tuple(draws),
        reps,
        failed,
        stream.seed,
    )


# ------------------------------------------------- comparison on simulations


@dataclass(frozen=True)
class IntervalMethodRow:
    """Coverage of one interval method for the slope.

    Args:
        method: ``"delta-wald"``, ``"bootstrap-wald"`` or
            ``"bootstrap-percentile"``.
        replications: Number of simulated data sets that were used.
        covered: Number whose interval contains the true slope.
        coverage: ``covered / replications``.
        mcse: ``sqrt(p (1 - p) / replications)`` at the observed ``p``.
        z_score: ``(coverage - nominal) / sqrt(nominal (1 - nominal) / R)``.
        mean_se: Mean standard error (``None`` for the percentile interval).
        se_ratio: ``mean_se`` over the standard deviation of the slope
            estimates of the same replications (``None`` for the percentile
            interval).
        mean_length: Mean interval length.

    References:
        [EQ-MEAS-CAL-031].

    """

    method: str
    replications: int
    covered: int
    coverage: float
    mcse: float
    z_score: float
    mean_se: float | None
    se_ratio: float | None
    mean_length: float


@dataclass(frozen=True)
class StructuralSeStudy:
    """Seeded simulation comparing delta-method and bootstrap intervals.

    Args:
        n: Points per simulated data set.
        nominal: Confidence level of every interval.
        rows: One row per method.
        empirical_sd: Standard deviation of the slope estimates over all
            fitted replications (the quantity the standard errors estimate).
        failed_fits: Simulated data sets that could not be fitted (boundary
            solutions); they are counted and excluded from every row.
        replications: Number of simulated data sets.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-031].

    """

    n: int
    nominal: float
    rows: tuple[IntervalMethodRow, ...]
    empirical_sd: float
    failed_fits: int
    replications: int
    seed: int


@_equation("EQ-MEAS-CAL-031")
def _binomial_row(
    method: str,
    nominal: float,
    covered: int,
    reps: int,
    ses: Sequence[float],
    lengths: Sequence[float],
    sd_of_estimates: float,
) -> IntervalMethodRow:
    """Build one coverage row.

    Args:
        method: Method name.
        nominal: Nominal level.
        covered: Number of covering intervals.
        reps: Number of replications used.
        ses: Standard errors of the replications (may be empty).
        lengths: Interval lengths.
        sd_of_estimates: Standard deviation of the slope estimates.

    Returns:
        The row.

    References:
        [EQ-MEAS-CAL-031].

    """
    p = covered / reps
    mean_se = math.fsum(ses) / len(ses) if ses else None
    return IntervalMethodRow(
        method,
        reps,
        covered,
        p,
        math.sqrt(p * (1.0 - p) / reps),
        (p - nominal) / math.sqrt(nominal * (1.0 - nominal) / reps),
        mean_se,
        None if mean_se is None else mean_se / sd_of_estimates,
        math.fsum(lengths) / len(lengths),
    )


@_equation("EQ-MEAS-CAL-030")
@_equation("EQ-MEAS-CAL-031")
@_scientific_method(
    "uncertis.structural_se_study",
    operation="measurement.calibration.structural_se_coverage_study",
)
def structural_se_study(
    n: int,
    *,
    slope: float,
    intercept: float,
    mean_true: float,
    variance_true: float,
    u_x: float,
    u_z: float,
    known: Literal["variances", "ratio"] = "variances",
    replications: int = 1000,
    bootstrap_replications: int = 0,
    bootstrap_studies: int = 0,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> StructuralSeStudy:
    """Compare the delta-method and bootstrap intervals of the slope.

    Each replication draws ``xi_i ~ N(mean_true, variance_true)``,
    ``x_i = xi_i + u_x e_i`` and ``z_i = slope xi_i + intercept + u_z e'_i``,
    fits the structural line (with the known variances ``u_x^2, u_z^2``, or
    with the known ratio ``(u_z / u_x)^2``), and records whether the Wald
    interval of [EQ-MEAS-CAL-030] contains the true slope. For the first
    ``bootstrap_studies`` replications the pairs bootstrap of
    [EQ-MEAS-CAL-031] with ``bootstrap_replications`` resamples gives a normal
    and a percentile interval too. Data sets whose fit is a boundary solution
    are counted and excluded. The binomial Monte Carlo standard error of every
    coverage is returned, so a result is read against that error, not against
    the nominal level alone.

    Args:
        n: Points per data set (at least 5).
        slope: True slope, non-zero.
        intercept: True intercept.
        mean_true: Mean of the true reference values.
        variance_true: Variance of the true reference values, positive.
        u_x: Standard uncertainty of the reference values, positive.
        u_z: Standard uncertainty of the indications, positive.
        known: ``"variances"`` or ``"ratio"``.
        replications: Number of simulated data sets (at least 20).
        bootstrap_replications: Resamples per bootstrap (0 or at least 20).
        bootstrap_studies: Number of data sets that also get a bootstrap
            (at most ``replications``; 0 skips the bootstrap).
        level: Confidence level.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The study with one row per method.

    Raises:
        ValueError: If an input is invalid or too few fits succeed.

    References:
        [EQ-MEAS-CAL-030], [EQ-MEAS-CAL-031].

    """
    pts = _count(n, "n", 5)
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    mu = require_finite_real(mean_true, name="mean_true")
    s = require_finite_real(variance_true, name="variance_true")
    ux = require_finite_real(u_x, name="u_x")
    uz = require_finite_real(u_z, name="u_z")
    if a == 0.0 or s <= 0.0 or ux <= 0.0 or uz <= 0.0:
        raise ValueError("slope must be non-zero; variance_true, u_x, u_z positive")
    if known not in ("variances", "ratio"):
        raise ValueError("known must be 'variances' or 'ratio'")
    reps = _count(replications, "replications", 20)
    boot_b = _count(bootstrap_replications, "bootstrap_replications", 0)
    boot_r = _count(bootstrap_studies, "bootstrap_studies", 0)
    if boot_r > reps or (boot_r > 0 and boot_b < 20) or (boot_r == 0 and boot_b > 0):
        raise ValueError(
            "bootstrap_studies must not exceed replications and needs "
            "bootstrap_replications of at least 20 (both zero skips the bootstrap)"
        )
    lv = _level(level)
    zq = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    stream = resolve_stream(seed)
    rng = stream.child("structural-se-study").generator()
    opts: dict[str, float] = (
        {"u_x": ux, "u_z": uz}
        if known == "variances"
        else {"variance_ratio": (uz / ux) ** 2}
    )
    sd_true = math.sqrt(s)
    estimates: list[float] = []
    d_cov = 0
    d_se: list[float] = []
    d_len: list[float] = []
    b_est: list[float] = []
    bw_cov = bp_cov = 0
    bw_se: list[float] = []
    bw_len: list[float] = []
    bp_len: list[float] = []
    failed = 0
    for rep in range(reps):
        xi = [rng.gauss(mu, sd_true) for _ in range(pts)]
        xs = [v + ux * rng.gauss(0.0, 1.0) for v in xi]
        zs = [a * v + b + uz * rng.gauss(0.0, 1.0) for v in xi]
        try:
            res = structural_standard_errors(xs, zs, **opts)
        except ValueError:
            failed += 1
            continue
        est, se = res.estimates[0], res.std_errors[0]
        estimates.append(est)
        lo, hi = est - zq * se, est + zq * se
        d_cov += int(lo <= a <= hi)
        d_se.append(se)
        d_len.append(hi - lo)
        if rep < boot_r:
            boot = structural_bootstrap(
                xs, zs, replications=boot_b, seed=stream.child("boot", rep), **opts
            )
            b_est.append(est)
            blo, bhi = boot.wald_interval("slope", lv)
            bw_cov += int(blo <= a <= bhi)
            bw_se.append(boot.std_errors[0])
            bw_len.append(bhi - blo)
            plo, phi = boot.percentile_interval("slope", lv)
            bp_cov += int(plo <= a <= phi)
            bp_len.append(phi - plo)
    if len(estimates) < 10:
        raise ValueError("fewer than ten data sets could be fitted")
    _, sd_est = _mean_sd(estimates)
    rows = [_binomial_row("delta-wald", lv, d_cov, len(estimates), d_se, d_len, sd_est)]
    if b_est:
        m_b = len(b_est)
        same = sum(
            1 for e, se in zip(b_est, d_se[:m_b], strict=True) if abs(e - a) <= zq * se
        )
        rows.append(
            _binomial_row(
                "delta-wald (bootstrap sets)",
                lv,
                same,
                m_b,
                d_se[:m_b],
                d_len[:m_b],
                sd_est,
            )
        )
        rows.append(
            _binomial_row("bootstrap-wald", lv, bw_cov, m_b, bw_se, bw_len, sd_est)
        )
        rows.append(
            _binomial_row("bootstrap-percentile", lv, bp_cov, m_b, [], bp_len, sd_est)
        )
    return StructuralSeStudy(pts, lv, tuple(rows), sd_est, failed, reps, stream.seed)


# ------------------------------------------------------- Bayesian EIV line


@dataclass(frozen=True)
class EivPrior:
    """Declared proper prior of the Bayesian errors-in-variables line.

    The slope and the intercept are independent normals, the mean of the true
    reference values is normal and their variance is inverse-gamma, so every
    full conditional of the sampler is conjugate [EQ-MEAS-CAL-032].

    Args:
        slope_sd: Standard deviation of the slope prior (positive).
        intercept_sd: Standard deviation of the intercept prior (positive).
        mean_true_mean: Mean of the prior of ``mu``.
        mean_true_sd: Standard deviation of the prior of ``mu`` (positive).
        variance_shape: Shape ``alpha`` of the inverse-gamma prior of ``s``.
        variance_scale: Scale ``beta`` of that prior (``p(s) ~ s^(-alpha - 1)
            exp(-beta / s)``).
        slope_mean: Mean of the slope prior.
        intercept_mean: Mean of the intercept prior.

    Raises:
        ValueError: If a scale or shape is not positive and finite.

    References:
        [EQ-MEAS-CAL-032].

    """

    slope_sd: float
    intercept_sd: float
    mean_true_mean: float
    mean_true_sd: float
    variance_shape: float
    variance_scale: float
    slope_mean: float = 0.0
    intercept_mean: float = 0.0

    @_equation("EQ-MEAS-CAL-032")
    def __post_init__(self) -> None:
        """Validate the prior parameters.

        Raises:
            ValueError: If a parameter is not finite or a scale is not positive.

        References:
            [EQ-MEAS-CAL-032]. No mathematical equation is evaluated.

        """
        for name in (
            "slope_sd",
            "intercept_sd",
            "mean_true_sd",
            "variance_shape",
            "variance_scale",
        ):
            v = require_finite_real(getattr(self, name), name=name)
            if v <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("mean_true_mean", "slope_mean", "intercept_mean"):
            require_finite_real(getattr(self, name), name=name)

    @_equation("EQ-MEAS-CAL-032")
    def describe(self) -> str:
        """Return the prior as text for reports.

        Returns:
            One sentence naming every parameter.

        References:
            [EQ-MEAS-CAL-032]. No mathematical equation is evaluated.

        """
        return (
            f"slope ~ N({self.slope_mean:g}, {self.slope_sd:g}^2), "
            f"intercept ~ N({self.intercept_mean:g}, {self.intercept_sd:g}^2), "
            f"mu ~ N({self.mean_true_mean:g}, {self.mean_true_sd:g}^2), "
            f"s ~ InvGamma({self.variance_shape:g}, {self.variance_scale:g})"
        )


@dataclass(frozen=True)
class EivState:
    """One point of the parameter space of the Bayesian EIV model.

    Args:
        xi: Latent reference values.
        slope: Slope ``a``.
        intercept: Intercept ``b``.
        mean_true: Mean ``mu`` of the latent values.
        variance_true: Variance ``s`` of the latent values.

    References:
        [EQ-MEAS-CAL-032].

    """

    xi: tuple[float, ...]
    slope: float
    intercept: float
    mean_true: float
    variance_true: float


@_equation("EQ-MEAS-CAL-032")
def _eiv_data(
    x: Sequence[float],
    z: Sequence[float],
    u_x: Sequence[float] | float,
    u_z: Sequence[float] | float,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
]:
    """Validate the data and the stated uncertainties.

    Args:
        x: Observed reference values.
        z: Indications.
        u_x: Standard uncertainty of the references (scalar or per point).
        u_z: Standard uncertainty of the indications (scalar or per point).

    Returns:
        ``(xs, zs, ux, uz)`` as tuples.

    References:
        [EQ-MEAS-CAL-032]. No mathematical equation is evaluated.

    """
    xs, zs = _line_data(x, z)
    return xs, zs, _uncertainties(u_x, len(xs)), _uncertainties(u_z, len(xs))


@_equation("EQ-MEAS-CAL-032")
def eiv_log_joint(
    x: Sequence[float],
    z: Sequence[float],
    u_x: Sequence[float] | float,
    u_z: Sequence[float] | float,
    state: EivState,
    prior: EivPrior,
) -> float:
    """Return the unnormalised log joint density of data and parameters.

    ``sum [ -(x_i - xi_i)^2 / (2 ux_i^2) - (z_i - a xi_i - b)^2 / (2 uz_i^2)
    - (xi_i - mu)^2 / (2 s) ] - (n / 2) ln s`` plus the log priors
    [EQ-MEAS-CAL-032]. Constants that do not depend on the parameters are
    dropped; the function is the single source of every full conditional.

    Args:
        x: Observed reference values.
        z: Indications.
        u_x: Standard uncertainty of the references (scalar or per point).
        u_z: Standard uncertainty of the indications (scalar or per point).
        state: Latent values and parameters.
        prior: The declared prior.

    Returns:
        The log density up to an additive constant.

    Raises:
        ValueError: If an input is invalid, the latent vector has the wrong
            length or ``variance_true`` is not positive.

    References:
        [EQ-MEAS-CAL-032].

    """
    xs, zs, ux, uz = _eiv_data(x, z, u_x, u_z)
    n = len(xs)
    if len(state.xi) != n:
        raise ValueError("state.xi must have one value per point")
    if not state.variance_true > 0.0:
        raise ValueError("variance_true must be positive")
    a, b, mu, s = state.slope, state.intercept, state.mean_true, state.variance_true
    total = 0.0
    for xi, xo, zo, sx, sz in zip(state.xi, xs, zs, ux, uz, strict=True):
        total -= 0.5 * ((xo - xi) / sx) ** 2
        total -= 0.5 * ((zo - a * xi - b) / sz) ** 2
        total -= 0.5 * (xi - mu) ** 2 / s
    total -= 0.5 * n * math.log(s)
    total -= 0.5 * ((a - prior.slope_mean) / prior.slope_sd) ** 2
    total -= 0.5 * ((b - prior.intercept_mean) / prior.intercept_sd) ** 2
    total -= 0.5 * ((mu - prior.mean_true_mean) / prior.mean_true_sd) ** 2
    total -= (prior.variance_shape + 1.0) * math.log(s)
    total -= prior.variance_scale / s
    return total


@dataclass(frozen=True)
class ConditionalLaw:
    """Parameters of one full conditional law.

    Args:
        family: ``"normal"`` (one coordinate), ``"bivariate-normal"`` (slope
            and intercept together) or ``"inverse-gamma"``.
        mean: Mean vector (empty for the inverse-gamma law).
        covariance: Covariance matrix as nested tuples (empty for the
            inverse-gamma law).
        shape: Shape of the inverse-gamma law, else ``None``.
        scale: Scale of the inverse-gamma law, else ``None``.

    References:
        [EQ-MEAS-CAL-032].

    """

    family: str
    mean: tuple[float, ...] = ()
    covariance: tuple[tuple[float, ...], ...] = ()
    shape: float | None = None
    scale: float | None = None


@_equation("EQ-MEAS-CAL-032")
def _xi_moments(
    xo: float,
    zo: float,
    sx: float,
    sz: float,
    a: float,
    b: float,
    mu: float,
    s: float,
) -> tuple[float, float]:
    """Return the mean and variance of one latent value's full conditional.

    Args:
        xo: Observed reference value.
        zo: Indication.
        sx: Standard uncertainty of the reference value.
        sz: Standard uncertainty of the indication.
        a: Slope.
        b: Intercept.
        mu: Mean of the latent values.
        s: Variance of the latent values.

    Returns:
        ``(mean, variance)`` with precision ``1 / sx^2 + a^2 / sz^2 + 1 / s``.

    References:
        [EQ-MEAS-CAL-032].

    """
    prec = 1.0 / sx**2 + a * a / sz**2 + 1.0 / s
    mean = (xo / sx**2 + a * (zo - b) / sz**2 + mu / s) / prec
    return mean, 1.0 / prec


@_equation("EQ-MEAS-CAL-032")
@_scientific_method(
    "uncertis.eiv_full_conditional", operation="stats.bayes.gibbs_full_conditional"
)
def eiv_full_conditional(
    x: Sequence[float],
    z: Sequence[float],
    u_x: Sequence[float] | float,
    u_z: Sequence[float] | float,
    state: EivState,
    prior: EivPrior,
    target: str,
) -> ConditionalLaw:
    """Return the full conditional law of one block of the sampler.

    With ``P_i = 1 / ux_i^2 + a^2 / uz_i^2 + 1 / s`` the latent value
    ``xi_i`` is normal with mean ``(x_i / ux_i^2 + a (z_i - b) / uz_i^2 + mu / s)
    / P_i`` and variance ``1 / P_i``. The pair ``(a, b)`` is bivariate normal
    with precision ``diag(1 / sa^2, 1 / sb^2) + sum w_i [[xi_i^2, xi_i],
    [xi_i, 1]]`` (``w_i = 1 / uz_i^2``) and mean precision-inverse times
    ``(a0 / sa^2 + sum w_i xi_i z_i, b0 / sb^2 + sum w_i z_i)``. The mean
    ``mu`` is normal with precision ``n / s + 1 / v0``. The variance ``s`` is
    inverse-gamma with shape ``alpha + n / 2`` and scale
    ``beta + sum (xi_i - mu)^2 / 2`` [EQ-MEAS-CAL-032].

    Args:
        x: Observed reference values.
        z: Indications.
        u_x: Standard uncertainty of the references (scalar or per point).
        u_z: Standard uncertainty of the indications (scalar or per point).
        state: The values of every other block.
        prior: The declared prior.
        target: ``"xi:<i>"`` (zero-based index), ``"line"`` (slope and
            intercept), ``"mean_true"`` or ``"variance_true"``.

    Returns:
        The conditional law given the other blocks of ``state``.

    Raises:
        ValueError: If an input is invalid or the target is unknown.

    References:
        [EQ-MEAS-CAL-032].

    """
    xs, zs, ux, uz = _eiv_data(x, z, u_x, u_z)
    if len(state.xi) != len(xs):
        raise ValueError("state.xi must have one value per point")
    if not state.variance_true > 0.0:
        raise ValueError("variance_true must be positive")
    return _conditional_law(xs, zs, ux, uz, state, prior, target)


@_equation("EQ-MEAS-CAL-032")
def _conditional_law(
    xs: Sequence[float],
    zs: Sequence[float],
    ux: Sequence[float],
    uz: Sequence[float],
    state: EivState,
    prior: EivPrior,
    target: str,
) -> ConditionalLaw:
    """Return a full conditional law for validated inputs.

    Args:
        xs: Observed references.
        zs: Indications.
        ux: Standard uncertainties of the references.
        uz: Standard uncertainties of the indications.
        state: The values of every other block.
        prior: The declared prior.
        target: See :func:`eiv_full_conditional`.

    Returns:
        The conditional law.

    Raises:
        ValueError: If the target is unknown or a latent index is out of range.

    References:
        [EQ-MEAS-CAL-032].

    """
    n = len(xs)
    a, b, mu, s = state.slope, state.intercept, state.mean_true, state.variance_true
    if target.startswith("xi:"):
        i = int(target[3:])
        if not 0 <= i < n:
            raise ValueError("latent index out of range")
        mean, var = _xi_moments(xs[i], zs[i], ux[i], uz[i], a, b, mu, s)
        return ConditionalLaw("normal", (mean,), ((var,),))
    if target == "line":
        w = [1.0 / v**2 for v in uz]
        l11 = 1.0 / prior.slope_sd**2 + math.fsum(
            wi * xi * xi for wi, xi in zip(w, state.xi, strict=True)
        )
        l12 = math.fsum(wi * xi for wi, xi in zip(w, state.xi, strict=True))
        l22 = 1.0 / prior.intercept_sd**2 + math.fsum(w)
        r1 = prior.slope_mean / prior.slope_sd**2 + math.fsum(
            wi * xi * zo for wi, xi, zo in zip(w, state.xi, zs, strict=True)
        )
        r2 = prior.intercept_mean / prior.intercept_sd**2 + math.fsum(
            wi * zo for wi, zo in zip(w, zs, strict=True)
        )
        det = l11 * l22 - l12 * l12
        c11, c12, c22 = l22 / det, -l12 / det, l11 / det
        mean_pair = (c11 * r1 + c12 * r2, c12 * r1 + c22 * r2)
        return ConditionalLaw("bivariate-normal", mean_pair, ((c11, c12), (c12, c22)))
    if target == "mean_true":
        prec = n / s + 1.0 / prior.mean_true_sd**2
        mean = (
            math.fsum(state.xi) / s + prior.mean_true_mean / prior.mean_true_sd**2
        ) / prec
        return ConditionalLaw("normal", (mean,), ((1.0 / prec,),))
    if target == "variance_true":
        rate = prior.variance_scale + 0.5 * math.fsum((v - mu) ** 2 for v in state.xi)
        return ConditionalLaw(
            "inverse-gamma", shape=prior.variance_shape + 0.5 * n, scale=rate
        )
    raise ValueError(f"unknown target {target!r}")


@_equation("EQ-MEAS-CAL-033")
@_scientific_method(
    "uncertis.calibration_structural.effective_sample_size",
    operation="stats.inference.mcmc_effective_sample_size",
)
def effective_sample_size(chain: Sequence[float]) -> float:
    """Return the effective sample size of a chain.

    Autocorrelations ``rho_k`` are summed in adjacent pairs while the pair sum
    stays positive (the initial positive sequence of Geyer), and
    ``ESS = N / (1 + 2 sum_k rho_k)`` [EQ-MEAS-CAL-033].

    Args:
        chain: At least four draws of one scalar.

    Returns:
        The effective sample size, between 1 and ``N`` (``N`` for a constant
        chain is not meaningful and ``1`` is returned).

    Raises:
        ValueError: If fewer than four draws are given.

    References:
        [EQ-MEAS-CAL-033].

    """
    values = _reals(chain, "chain")
    m = len(values)
    if m < 4:
        raise ValueError("at least four draws are needed")
    mean = math.fsum(values) / m
    dev = [v - mean for v in values]
    c0 = math.fsum(d * d for d in dev) / m
    if c0 == 0.0:
        return 1.0
    max_lag = min(m - 2, 1000)
    tau = 1.0
    lag = 1
    while lag + 1 <= max_lag:
        r1 = math.fsum(dev[i] * dev[i + lag] for i in range(m - lag)) / (m * c0)
        r2 = math.fsum(dev[i] * dev[i + lag + 1] for i in range(m - lag - 1)) / (m * c0)
        if r1 + r2 <= 0.0:
            break
        tau += 2.0 * (r1 + r2)
        lag += 2
    return max(1.0, min(float(m), m / tau))


@dataclass(frozen=True)
class PosteriorSummary:
    """Summary of the draws of one scalar.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation.
        median: Posterior median.
        lower: Lower limit of the equal-tailed credible interval.
        upper: Upper limit.
        level: Credible level.
        ess: Effective sample size of the chain.
        mcse: Monte Carlo standard error of the mean, ``sd / sqrt(ess)``.

    References:
        [EQ-MEAS-CAL-033].

    """

    mean: float
    sd: float
    median: float
    lower: float
    upper: float
    level: float
    ess: float
    mcse: float


@dataclass(frozen=True)
class BayesianEivPosterior:
    """Draws of the Bayesian errors-in-variables line.

    Args:
        slope: Retained draws of the slope.
        intercept: Retained draws of the intercept.
        mean_true: Retained draws of the mean of the latent values.
        variance_true: Retained draws of their variance.
        xi_mean: Posterior mean of every latent reference value.
        level: Default credible level.
        iterations: Sweeps after the burn-in (before thinning).
        burn_in: Discarded sweeps.
        thin: Thinning interval.
        prior: The declared prior.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-032], [EQ-MEAS-CAL-033].

    """

    slope: tuple[float, ...]
    intercept: tuple[float, ...]
    mean_true: tuple[float, ...]
    variance_true: tuple[float, ...]
    xi_mean: tuple[float, ...]
    level: float
    iterations: int
    burn_in: int
    thin: int
    prior: EivPrior
    seed: int

    @_equation("EQ-MEAS-CAL-033")
    def summary(
        self, name: str = "slope", level: float | None = None
    ) -> PosteriorSummary:
        """Summarise the draws of one parameter.

        Args:
            name: ``"slope"``, ``"intercept"``, ``"mean_true"`` or
                ``"variance_true"``.
            level: Credible level; defaults to :attr:`level`.

        Returns:
            Mean, standard deviation, median, equal-tailed interval (linear
            interpolation of order statistics), effective sample size and the
            Monte Carlo standard error of the mean.

        Raises:
            ValueError: If the name or level is invalid.

        References:
            [EQ-MEAS-CAL-033].

        """
        if name not in ("slope", "intercept", "mean_true", "variance_true"):
            raise ValueError(f"unknown parameter {name!r}")
        lv = self.level if level is None else _level(level)
        draws: tuple[float, ...] = getattr(self, name)
        mean, sd = _mean_sd(draws)
        ordered = sorted(draws)
        ess = effective_sample_size(draws)
        return PosteriorSummary(
            mean,
            sd,
            _quantile(ordered, 0.5),
            _quantile(ordered, 0.5 - 0.5 * lv),
            _quantile(ordered, 0.5 + 0.5 * lv),
            lv,
            ess,
            sd / math.sqrt(ess),
        )


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-CAL-032")
def _initial_state(
    xs: Sequence[float], zs: Sequence[float], prior: EivPrior
) -> EivState:
    """Return the starting point of the sampler.

    Args:
        xs: Observed references.
        zs: Indications.
        prior: The declared prior.

    Returns:
        ``xi = x``, the least-squares line, the mean of ``x`` and its sample
        variance (the prior scale if that is zero).

    References:
        [EQ-MEAS-CAL-032]. No mathematical equation is evaluated beyond the
        ordinary least-squares line of [EQ-MEAS-CAL-004].

    """
    line = ols_line(xs, zs)
    n = len(xs)
    mean = math.fsum(xs) / n
    var = math.fsum((v - mean) ** 2 for v in xs) / (n - 1)
    return EivState(
        tuple(xs),
        line.slope,
        line.intercept,
        mean,
        var if var > 0.0 else prior.variance_scale,
    )


@_equation("EQ-MEAS-CAL-032")
def _sample_conditional(law: ConditionalLaw, rng: random.Random) -> tuple[float, ...]:
    """Draw from a conditional law.

    Args:
        law: A conditional law.
        rng: A :class:`random.Random` generator.

    Returns:
        One draw (a single value, or the pair of the bivariate law).

    References:
        [EQ-MEAS-CAL-032]. Draws use the Cholesky factor of the ``2 x 2``
        covariance and the Gamma variate for the inverse-gamma law.

    """
    if law.family == "normal":
        return (rng.gauss(law.mean[0], math.sqrt(law.covariance[0][0])),)
    if law.family == "bivariate-normal":
        c11, c12, c22 = law.covariance[0][0], law.covariance[0][1], law.covariance[1][1]
        l11 = math.sqrt(c11)
        l21 = c12 / l11
        l22 = math.sqrt(max(c22 - l21 * l21, 0.0))
        e1, e2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        return law.mean[0] + l11 * e1, law.mean[1] + l21 * e1 + l22 * e2
    assert law.shape is not None and law.scale is not None
    return (law.scale / rng.gammavariate(law.shape, 1.0),)


@_equation("EQ-MEAS-CAL-032")
@_equation("EQ-MEAS-CAL-033")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.1",
    review="locator_checked",
    relation="background",
    note=(
        "The Gaussian regression and Gibbs sampling discussions do not specify the "
        "implemented structural errors-in-variables full conditionals. Locator read "
        "in the archived open-access copy (sites.stat.columbia.edu)."
    ),
)
@_scientific_method(
    "uncertis.bayesian_eiv_line",
    operation="stats.inference.errors_in_variables_posterior",
)
def bayesian_eiv_line(
    x: Sequence[float],
    z: Sequence[float],
    u_x: Sequence[float] | float,
    u_z: Sequence[float] | float,
    prior: EivPrior,
    *,
    iterations: int = 4000,
    burn_in: int = 1000,
    thin: int = 1,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> BayesianEivPosterior:
    """Sample the posterior of a straight line with latent reference values.

    The model is ``x_i = xi_i + ux_i e_i``, ``z_i = a xi_i + b + uz_i e'_i``
    with known standard uncertainties, latent ``xi_i ~ N(mu, s)`` and the
    declared :class:`EivPrior`. A Gibbs sweep draws, in turn, every latent
    value, the pair ``(a, b)``, ``mu`` and ``s`` from their conjugate full
    conditionals ([EQ-MEAS-CAL-032], see :func:`eiv_full_conditional`). The
    chain starts at ``xi = x`` and the ordinary least-squares line. The
    function reports what it sampled: no convergence is claimed beyond the
    effective sample size that :meth:`BayesianEivPosterior.summary` returns.

    Args:
        x: Observed reference values (at least three, not all equal).
        z: Indications.
        u_x: Standard uncertainty of the references (scalar or per point).
        u_z: Standard uncertainty of the indications (scalar or per point).
        prior: The declared prior.
        iterations: Sweeps kept after the burn-in (at least 10).
        burn_in: Discarded sweeps (non-negative).
        thin: Keep every ``thin``-th sweep (at least 1).
        level: Default credible level.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The retained draws and the posterior means of the latent values.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-032], [EQ-MEAS-CAL-033], [REF-GELMAN-ETAL-2013, Section 11.1].

    """
    xs, zs, ux, uz = _eiv_data(x, z, u_x, u_z)
    n = len(xs)
    sweeps = _count(iterations, "iterations", 10)
    burn = _count(burn_in, "burn_in", 0)
    step = _count(thin, "thin", 1)
    lv = _level(level)
    stream = resolve_stream(seed)
    rng = stream.child("bayesian-eiv").generator()
    state = _initial_state(xs, zs, prior)
    a_d: list[float] = []
    b_d: list[float] = []
    m_d: list[float] = []
    s_d: list[float] = []
    xi_sum = [0.0] * n
    kept = 0
    for sweep in range(burn + sweeps):
        a, b, mu, s = state.slope, state.intercept, state.mean_true, state.variance_true
        xi = []
        for i in range(n):
            mean, var = _xi_moments(xs[i], zs[i], ux[i], uz[i], a, b, mu, s)
            xi.append(rng.gauss(mean, math.sqrt(var)))
        state = EivState(tuple(xi), a, b, mu, s)
        a, b = _sample_conditional(
            _conditional_law(xs, zs, ux, uz, state, prior, "line"), rng
        )
        state = EivState(state.xi, a, b, mu, s)
        (mu,) = _sample_conditional(
            _conditional_law(xs, zs, ux, uz, state, prior, "mean_true"), rng
        )
        state = EivState(state.xi, a, b, mu, s)
        (s,) = _sample_conditional(
            _conditional_law(xs, zs, ux, uz, state, prior, "variance_true"), rng
        )
        state = EivState(state.xi, a, b, mu, s)
        if sweep >= burn and (sweep - burn) % step == 0:
            a_d.append(a)
            b_d.append(b)
            m_d.append(mu)
            s_d.append(s)
            for i in range(n):
                xi_sum[i] += state.xi[i]
            kept += 1
    return BayesianEivPosterior(
        tuple(a_d),
        tuple(b_d),
        tuple(m_d),
        tuple(s_d),
        tuple(v / kept for v in xi_sum),
        lv,
        sweeps,
        burn,
        step,
        prior,
        stream.seed,
    )


# ----------------------------------------------------------- coverage study


@dataclass(frozen=True)
class EivCoverageStudy:
    """Simulated coverage of the credible interval of the slope.

    Args:
        replications: Number of simulated data sets.
        covered: Number whose credible interval contains the true slope.
        coverage: ``covered / replications``.
        mcse: Binomial standard error ``sqrt(p (1 - p) / R)`` at the observed
            share.
        nominal: Credible level.
        z_score: ``(coverage - nominal) / sqrt(nominal (1 - nominal) / R)``.
        mean_length: Mean length of the credible interval.
        mean_ess: Mean effective sample size of the slope chains.
        prior: The prior used in every replication.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-033].

    """

    replications: int
    covered: int
    coverage: float
    mcse: float
    nominal: float
    z_score: float
    mean_length: float
    mean_ess: float
    prior: EivPrior
    seed: int


@_equation("EQ-MEAS-CAL-032")
@_equation("EQ-MEAS-CAL-033")
@_scientific_method(
    "uncertis.bayesian_eiv_coverage_study",
    operation="stats.bayes.credible_interval_coverage",
)
def bayesian_eiv_coverage_study(
    n: int,
    *,
    slope: float,
    intercept: float,
    mean_true: float,
    variance_true: float,
    u_x: float,
    u_z: float,
    prior: EivPrior,
    replications: int = 200,
    iterations: int = 800,
    burn_in: int = 200,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> EivCoverageStudy:
    """Simulate the frequentist coverage of the slope's credible interval.

    The true parameters are declared. Each replication draws
    ``xi_i ~ N(mean_true, variance_true)``, ``x_i = xi_i + u_x e_i`` and
    ``z_i = slope xi_i + intercept + u_z e'_i``, runs
    :func:`bayesian_eiv_line` with the declared prior and records whether the
    equal-tailed credible interval contains the true slope [EQ-MEAS-CAL-033].
    A credible interval is not a confidence interval: with a proper prior its
    coverage at a fixed truth is not guaranteed to equal the level, so the
    result is reported with its binomial Monte Carlo standard error and the
    prior, and is read against both.

    Args:
        n: Points per data set (at least 5).
        slope: True slope, non-zero.
        intercept: True intercept.
        mean_true: Mean of the true reference values.
        variance_true: Variance of the true reference values, positive.
        u_x: Standard uncertainty of the references, positive.
        u_z: Standard uncertainty of the indications, positive.
        prior: The declared prior.
        replications: Number of simulated data sets (at least 20).
        iterations: Sweeps kept per data set (at least 10).
        burn_in: Discarded sweeps per data set.
        level: Credible level.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The study with the binomial Monte Carlo standard error.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-033], [EQ-MEAS-CAL-032].

    """
    pts = _count(n, "n", 5)
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    mu = require_finite_real(mean_true, name="mean_true")
    s = require_finite_real(variance_true, name="variance_true")
    ux = require_finite_real(u_x, name="u_x")
    uz = require_finite_real(u_z, name="u_z")
    if a == 0.0 or s <= 0.0 or ux <= 0.0 or uz <= 0.0:
        raise ValueError("slope must be non-zero; variance_true, u_x, u_z positive")
    reps = _count(replications, "replications", 20)
    lv = _level(level)
    stream = resolve_stream(seed)
    rng = stream.child("eiv-coverage-data").generator()
    sd_true = math.sqrt(s)
    covered = 0
    lengths: list[float] = []
    ess: list[float] = []
    for rep in range(reps):
        xi = [rng.gauss(mu, sd_true) for _ in range(pts)]
        xs = [v + ux * rng.gauss(0.0, 1.0) for v in xi]
        zs = [a * v + b + uz * rng.gauss(0.0, 1.0) for v in xi]
        post = bayesian_eiv_line(
            xs,
            zs,
            ux,
            uz,
            prior,
            iterations=iterations,
            burn_in=burn_in,
            level=lv,
            seed=stream.child("eiv-coverage-chain", rep),
        )
        summ = post.summary("slope")
        covered += int(summ.lower <= a <= summ.upper)
        lengths.append(summ.upper - summ.lower)
        ess.append(summ.ess)
    p_hat = covered / reps
    return EivCoverageStudy(
        reps,
        covered,
        p_hat,
        math.sqrt(p_hat * (1.0 - p_hat) / reps),
        lv,
        (p_hat - lv) / math.sqrt(lv * (1.0 - lv) / reps),
        math.fsum(lengths) / reps,
        math.fsum(ess) / reps,
        prior,
        stream.seed,
    )


__all__ = [
    "BayesianEivPosterior",
    "ConditionalLaw",
    "EivCoverageStudy",
    "EivPrior",
    "EivState",
    "IntervalMethodRow",
    "PosteriorSummary",
    "StructuralBootstrap",
    "StructuralSeStudy",
    "StructuralStandardErrors",
    "bayesian_eiv_coverage_study",
    "bayesian_eiv_line",
    "effective_sample_size",
    "eiv_full_conditional",
    "eiv_log_joint",
    "structural_bootstrap",
    "structural_se_study",
    "structural_standard_errors",
]
