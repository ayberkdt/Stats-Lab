"""An EWMA limit for readings standardized by an estimated AR(1) baseline.

A Phase II EWMA chart ``y_t = lambda z_t + (1 - lambda) y_{t-1}`` (``y_0 = 0``) of
readings standardized with a mean, a marginal variance and an AR(1) coefficient from a
Phase I record of ``m`` readings, ``z_t = (x_t - mu_hat) / sqrt(v_hat)``, signals when
``|y_t|`` reaches a limit ``h``. This module is the EWMA counterpart of
:mod:`uncertis.measurement.quality_control.monitor_baseline_ar1` (the CUSUM with an
estimated AR(1) baseline) and reuses its fit, its simulator and its tabulation helpers;
the chart itself is
:class:`uncertis.measurement.quality_control.monitors.EwmaMonitor`.

Derived here (each is checked in
``tests/test_measurement_monitor_ewma_baseline_ar1.py`` by an independent route):

* The variance of the EWMA statistic of a stationary unit-variance AR(1)
  process, in closed form: with ``a = 1 - lambda``,
  ``Var(y_t) = lambda^2 sum_{i,j<t} a^(i+j) phi^|i-j|``, which satisfies the
  recursion ``c_t = lambda + a phi c_{t-1}``,
  ``V_t = lambda^2 + 2 lambda a phi c_{t-1} + a^2 V_{t-1}`` (``c_t`` is
  ``Cov(y_t, z_t)``), and tends to
  ``lambda / (2 - lambda) * (1 + a phi) / (1 - a phi)`` ([EQ-MEAS-QC-090]).
  At ``phi = 0`` it is the ``lambda / (2 - lambda)`` of
  :class:`uncertis.measurement.quality_control.monitors.EwmaMonitor`.
* The path of the statistic up to the first signal does not depend on the
  limit, so the chart with limit ``h`` has signalled within a horizon ``T``
  exactly when the peak ``max_{t <= T} |y_t|`` reaches ``h``. For known
  parameters the limit with false-alarm probability ``alpha`` is the
  ``1 - alpha`` quantile of the peak of a standardized AR(1) path, found by
  simulation with a fixed seed, and the probability and the run length are
  simulated with their Monte Carlo standard errors ([EQ-MEAS-QC-091]).
* With estimated parameters the false-alarm probability averaged over Phase I
  records is larger than ``alpha`` for a short record, because the estimated
  mean and scale are wrong and the estimated ``phi`` moves the limit.
  :func:`ewma_bootstrap_limit_multiplier` uses the rule
  ``h = lambda_m H(phi_hat)`` with ``H`` the tabulated known-parameter limit
  and ``lambda_m`` a parametric-bootstrap multiplier of the whole procedure
  (simulate a Phase I record from the fit, re-estimate, run Phase II readings
  of the fitted model standardized with the re-estimate, take the
  ``1 - alpha`` quantile of ``peak / H(phi_star)``). This is the route of the
  CUSUM module, chosen because the limit has to depend on the estimate and a
  direct calibration would need the unknown true coefficient; by location and
  scale invariance the multiplier depends on the data only through ``m`` and
  ``phi_hat`` ([EQ-MEAS-QC-092]).
* :func:`ewma_direct_limit` is the direct calibration at a given true
  coefficient: the ``1 - alpha`` quantile of the peak over simulated worlds
  that draw a Phase I record of ``m`` readings, estimate and standardize a
  fresh Phase II path with the estimates. It is a constant limit that holds
  the averaged false-alarm probability at ``alpha`` for that coefficient and
  needs the coefficient, so it serves as a benchmark: it tends to the
  known-parameter limit as ``m`` grows ([EQ-MEAS-QC-093]).

Not claimed: the multiplier is meant to hold the false-alarm probability averaged over
Phase I records of the fitted model at ``alpha``, but no order of convergence in ``m``
is derived or tested. Measured with a well-resolved curve (ADR-0310 and
[EQ-MEAS-QC-092]) it leaves a remainder above ``alpha`` that is about 0.009 at
``m = 100`` and larger at shorter records; it is not a guarantee for one record, and it
carries Monte Carlo noise from the bootstrap and from the table of known limits that the
binomial standard error of :class:`EstimatedEwmaStudy` does not include. The limits are
simulated, not exact; the discretization of the exact run length under AR(1) readings is
:func:`uncertis.measurement.quality_control.monitor_delay_ar1.ewma_arl_ar1`, used here
only as an independent check of the simulated run lengths.

Related modules. :mod:`uncertis.measurement.quality_control.monitor_steady_ar1`
(``ewma_estimated_phi_study``, ``ewma_limit_correction``) designs the EWMA width with an
estimated coefficient alone: mean and scale are taken as known, the estimate follows the
normal law of the lag-one sample autocorrelation with a bias supplied by the caller, the
criterion is the mean run length (or the mean false-alarm rate ``E[1 / ARL]``) and the
correction is an additive constant to the width, which can be negative. This module
estimates mean, variance and coefficient jointly by the exact maximum likelihood, its
criterion is the probability of a signal within a horizon averaged over Phase I records,
and the correction is a multiplier of the known-parameter limit (a bootstrap quantile of
a ratio, above one in every case run here). The signs of the two corrections can
therefore differ, because the criterion, the estimator, the parameters estimated and the
form of the correction all differ; the two were not compared numerically here.
:mod:`uncertis.measurement.quality_control.monitor_ewma_baseline` treats an estimated
mean and scale with independent readings.

Experimental (unreleased; ADR-0310).

References:
    [REF-ROBERTS-1959], [REF-PAGE-1954]. Equations [EQ-MEAS-QC-090],
    [EQ-MEAS-QC-091], [EQ-MEAS-QC-092], [EQ-MEAS-QC-093].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _check_count
from uncertis.core._checks import finite_real
from uncertis.core._checks import positive_real as _check_positive
from uncertis.core.random_streams import derive_seed
from uncertis.measurement.quality_control.monitor_baseline_ar1 import (
    Ar1Fit,
    _check_alpha,
    _check_grid,
    _check_phi,
    _check_series,
    _fit_core,
    _log_interp,
    _quantile_limit,
    _simulate,
    fit_ar1,
)
from uncertis.measurement.quality_control.monitors import EwmaMonitor

__all__ = [
    "EstimatedEwmaChart",
    "EstimatedEwmaStudy",
    "EwmaLimitCurve",
    "EwmaRunLengthStudy",
    "estimated_ewma_chart",
    "estimated_ewma_false_alarm_study",
    "ewma_ar1_variance",
    "ewma_bootstrap_limit_multiplier",
    "ewma_direct_limit",
    "ewma_false_alarm_probability",
    "ewma_limit_curve",
    "ewma_peak",
    "ewma_run_length_study",
    "known_ewma_limit_table",
    "known_parameter_ewma_limit",
]

_DEFAULT_GRID = (-0.6, -0.4, -0.2, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)


@_equation("EQ-MEAS-QC-090")
def _check_smoothing(smoothing: float) -> float:
    """Validate the EWMA weight.

    Args:
        smoothing: ``lambda``.

    Returns:
        The weight as a float.

    Raises:
        ValueError: If it is not in ``(0, 1]``.

    References:
        [EQ-MEAS-QC-090]. No mathematical equation is evaluated.

    """
    lam = require_finite_real(smoothing, name="smoothing")
    if not 0.0 < lam <= 1.0:
        raise ValueError("need 0 < smoothing <= 1")
    return lam


@_equation("EQ-MEAS-QC-090")
@_scientific_method(
    "uncertis.ewma_ar1_variance",
    operation="measurement.quality_control.ewma_statistic_variance",
)
def ewma_ar1_variance(smoothing: float, phi: float, t: int | None = None) -> float:
    """Variance of the EWMA statistic of a unit-variance stationary AR(1) process.

    The statistic starts at ``y_0 = 0`` and ``z_1, z_2, ...`` is a stationary
    Gaussian AR(1) sequence with unit variance and correlations ``phi^k``.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        phi: Coefficient in ``(-1, 1)``.
        t: Number of readings processed, at least one; ``None`` returns the
            limit for large ``t``.

    Returns:
        ``Var(y_t)`` by the recursion ``c_s = lambda + a phi c_{s-1}``,
        ``V_s = lambda^2 + 2 lambda a phi c_{s-1} + a^2 V_{s-1}`` with
        ``a = 1 - lambda``, or ``lambda / (2 - lambda) * (1 + a phi) /
        (1 - a phi)`` for ``t = None``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-090].

    """
    lam = _check_smoothing(smoothing)
    p = _check_phi(phi)
    a = 1.0 - lam
    if t is None:
        return lam / (2.0 - lam) * (1.0 + a * p) / (1.0 - a * p)
    steps = _check_count(t, "t", 1)
    cov = 0.0
    var = 0.0
    for _ in range(steps):
        var = lam * lam + 2.0 * lam * a * p * cov + a * a * var
        cov = lam + a * p * cov
    return var


@_equation("EQ-MEAS-QC-091")
@_scientific_method(
    "uncertis.ewma_peak", operation="measurement.quality_control.path_peak_statistic"
)
def ewma_peak(z: Sequence[float], smoothing: float) -> float:
    """Largest ``|y_t|`` reached by the EWMA statistic over a path.

    The statistic ``y_t = lambda z_t + (1 - lambda) y_{t-1}`` (``y_0 = 0``)
    does not depend on the limit up to the first signal, so a chart with limit
    ``h`` has signalled within the path exactly when the peak is at least
    ``h`` (the monitor signals when ``|y_t| >= h``).

    Args:
        z: Standardized readings.
        smoothing: ``lambda`` in ``(0, 1]``.

    Returns:
        ``max_t |y_t|``, zero for an empty path.

    Raises:
        ValueError: If ``smoothing`` is out of range or a reading is not
            finite (as
            :class:`uncertis.measurement.quality_control.monitors.EwmaMonitor` refuses
            it).

    References:
        [EQ-MEAS-QC-091].

    """
    lam = _check_smoothing(smoothing)
    values = [require_finite_real(v, name="z") for v in z]
    return _peak(values, lam)


@_equation("EQ-MEAS-QC-091")
def _peak(z: Sequence[float], lam: float) -> float:
    """Return the EWMA peak without validation.

    Args:
        z: Standardized readings.
        lam: Weight.

    Returns:
        The largest ``|y_t|``.

    References:
        [EQ-MEAS-QC-091].

    """
    keep = 1.0 - lam
    y = 0.0
    peak = 0.0
    for v in z:
        y = lam * v + keep * y
        if abs(y) > peak:
            peak = abs(y)
    return peak


@_equation("EQ-MEAS-QC-091")
@_scientific_method(
    "uncertis.known_parameter_ewma_limit",
    operation="measurement.quality_control.false_alarm_limit",
)
def known_parameter_ewma_limit(
    phi: float,
    smoothing: float,
    horizon: int,
    alpha: float,
    *,
    n_paths: int = 4000,
    seed: int = 0,
) -> float:
    """Limit with false-alarm probability ``alpha`` for known parameters.

    The limit is the ``1 - alpha`` quantile of the EWMA peak over ``horizon``
    standardized stationary AR(1) readings, by simulation with a fixed seed.

    Args:
        phi: Coefficient in ``(-1, 1)``.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length ``T``, at least one.
        alpha: Target probability of a signal within the horizon.
        n_paths: Simulated paths, at least ten.
        seed: Non-negative seed.

    Returns:
        The limit ``h`` on ``|y_t|``, in units of the marginal standard
        deviation.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-091].

    """
    p = _check_phi(phi)
    lam = _check_smoothing(smoothing)
    t = _check_count(horizon, "horizon", 1)
    a = _check_alpha(alpha)
    paths = _check_count(n_paths, "n_paths", 10)
    rng = random.Random(derive_seed(seed, "ewma-known-limit"))
    peaks = [_peak(_simulate(t, 0.0, 1.0, p, rng), lam) for _ in range(paths)]
    return _quantile_limit(peaks, a)


@_equation("EQ-MEAS-QC-091")
@_scientific_method(
    "uncertis.known_ewma_limit_table",
    operation="measurement.quality_control.limit_table",
)
def known_ewma_limit_table(
    phis: Sequence[float],
    smoothing: float,
    horizon: int,
    alpha: float,
    *,
    n_paths: int = 2000,
    seed: int = 0,
) -> tuple[float, ...]:
    """Tabulate :func:`known_parameter_ewma_limit` on a grid of coefficients.

    Args:
        phis: Increasing grid of coefficients in ``(-1, 1)``.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length.
        alpha: Target false-alarm probability.
        n_paths: Simulated paths per grid point.
        seed: Non-negative seed; grid point ``i`` has its own stream.

    Returns:
        The known-parameter limits, one per grid point.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-091].

    """
    grid = _check_grid(phis)
    return tuple(
        known_parameter_ewma_limit(
            p,
            smoothing,
            horizon,
            alpha,
            n_paths=n_paths,
            seed=derive_seed(seed, "ewma-known-table", i),
        )
        for i, p in enumerate(grid)
    )


@_equation("EQ-MEAS-QC-091")
@_scientific_method(
    "uncertis.ewma_false_alarm_probability",
    operation="measurement.quality_control.false_alarm_probability",
)
def ewma_false_alarm_probability(
    phi: float,
    smoothing: float,
    limit: float,
    horizon: int,
    *,
    n_paths: int = 4000,
    seed: int = 0,
) -> tuple[float, float]:
    """Simulate the probability of a signal within the horizon, parameters known.

    Args:
        phi: Coefficient in ``(-1, 1)``.
        smoothing: ``lambda`` in ``(0, 1]``.
        limit: Limit ``h > 0`` on ``|y_t|``.
        horizon: Phase II length, at least one.
        n_paths: Simulated paths, at least ten.
        seed: Non-negative seed.

    Returns:
        The fraction of paths whose peak reaches ``limit`` and its binomial
        standard error ``sqrt(p (1 - p) / n_paths)``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-091].

    """
    p = _check_phi(phi)
    lam = _check_smoothing(smoothing)
    h = _check_positive(limit, "limit")
    t = _check_count(horizon, "horizon", 1)
    paths = _check_count(n_paths, "n_paths", 10)
    rng = random.Random(derive_seed(seed, "ewma-known-probability"))
    hits = sum(_peak(_simulate(t, 0.0, 1.0, p, rng), lam) >= h for _ in range(paths))
    rate = hits / paths
    return rate, math.sqrt(rate * (1.0 - rate) / paths)


@dataclass(frozen=True)
class EwmaRunLengthStudy:
    """Seeded in-control run lengths of the EWMA under known AR(1) readings.

    Attributes:
        mean: Mean run length, censored runs counted as ``max_length``.
        standard_error: Sample standard deviation over ``sqrt(n_paths)``.
        n_censored: Runs that had not signalled at ``max_length``.
        n_paths: Number of runs.

    References:
        [EQ-MEAS-QC-091]. No mathematical equation is evaluated.

    """

    mean: float
    standard_error: float
    n_censored: int
    n_paths: int


@_equation("EQ-MEAS-QC-091")
@_scientific_method(
    "uncertis.ewma_run_length_study",
    operation="measurement.quality_control.ewma_run_length_simulation",
)
def ewma_run_length_study(
    phi: float,
    smoothing: float,
    limit: float,
    *,
    n_paths: int = 2000,
    max_length: int = 5000,
    seed: int = 0,
) -> EwmaRunLengthStudy:
    """Simulate the in-control run length of the EWMA, parameters known.

    Args:
        phi: Coefficient in ``(-1, 1)``.
        smoothing: ``lambda`` in ``(0, 1]``.
        limit: Limit ``h > 0`` on ``|y_t|``.
        n_paths: Number of runs, at least ten.
        max_length: Censoring length of a run.
        seed: Non-negative seed.

    Returns:
        The study.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-091].

    """
    p = _check_phi(phi)
    lam = _check_smoothing(smoothing)
    h = _check_positive(limit, "limit")
    paths = _check_count(n_paths, "n_paths", 10)
    cap = _check_count(max_length, "max_length", 1)
    rng = random.Random(derive_seed(seed, "ewma-run-length"))
    keep = 1.0 - lam
    innovation = math.sqrt(1.0 - p * p)
    lengths: list[int] = []
    censored = 0
    for _ in range(paths):
        z = rng.gauss(0.0, 1.0)
        y = lam * z
        length = cap
        if abs(y) >= h:
            length = 1
        else:
            for step in range(2, cap + 1):
                z = p * z + innovation * rng.gauss(0.0, 1.0)
                y = lam * z + keep * y
                if abs(y) >= h:
                    length = step
                    break
            else:
                censored += 1
        lengths.append(length)
    mean = math.fsum(lengths) / paths
    var = math.fsum((v - mean) ** 2 for v in lengths) / (paths - 1)
    return EwmaRunLengthStudy(mean, math.sqrt(var / paths), censored, paths)


@_equation("EQ-MEAS-QC-092")
@_scientific_method(
    "uncertis.ewma_bootstrap_limit_multiplier",
    operation="measurement.quality_control.ewma_limit_for_estimated_baseline",
)
def ewma_bootstrap_limit_multiplier(
    phi: float,
    n: int,
    smoothing: float,
    horizon: int,
    alpha: float,
    phis: Sequence[float],
    known_limits: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """Parametric-bootstrap multiplier of the known-parameter EWMA limit.

    The rule is ``h = lambda_m H(phi_hat)`` with ``H`` the tabulated
    known-parameter limit. Each bootstrap world simulates a Phase I record of
    ``n`` readings of the standardized AR(1) model with coefficient ``phi``
    (the fitted value), re-estimates mean, variance and coefficient, simulates
    ``horizon`` Phase II readings of the same model standardized with the
    re-estimate, and records ``peak / H(phi_star)``. The multiplier is the
    ``1 - alpha`` quantile of the ratios. Mean and variance of the fit do not
    matter, by location and scale invariance.

    Args:
        phi: Fitted coefficient in ``(-1, 1)``.
        n: Phase I record length, at least ten.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length, at least one.
        alpha: Target false-alarm probability within the horizon.
        phis: Increasing grid of the known-limit table.
        known_limits: Positive known-parameter limits on the grid; a
            coefficient outside the grid uses the nearest grid value.
        n_boot: Bootstrap worlds, at least ten.
        seed: Non-negative seed.

    Returns:
        The multiplier. Worlds whose re-estimate has no interior maximum are
        replaced by a fresh world.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-092].

    """
    p = _check_phi(phi)
    count = _check_count(n, "n", 10)
    lam = _check_smoothing(smoothing)
    t = _check_count(horizon, "horizon", 1)
    a = _check_alpha(alpha)
    boots = _check_count(n_boot, "n_boot", 10)
    grid = _check_grid(phis)
    table = [_check_positive(v, "known_limits") for v in known_limits]
    if len(table) != len(grid):
        raise ValueError("known_limits must match phis")
    rng = random.Random(derive_seed(seed, "ewma-bootstrap-multiplier"))
    ratios: list[float] = []
    while len(ratios) < boots:
        phase_one = _simulate(count, 0.0, 1.0, p, rng)
        core = _fit_core(phase_one)
        if core is None:
            continue
        mu, v, phi_star = core
        scale = math.sqrt(v)
        phase_two = _simulate(t, 0.0, 1.0, p, rng)
        peak = _peak([(w - mu) / scale for w in phase_two], lam)
        ratios.append(peak / _log_interp(grid, table, phi_star))
    return _quantile_limit(ratios, a)


@_equation("EQ-MEAS-QC-093")
@_scientific_method(
    "uncertis.ewma_direct_limit",
    operation="measurement.quality_control.ewma_limit_for_estimated_baseline",
)
def ewma_direct_limit(
    phi: float,
    n: int,
    smoothing: float,
    horizon: int,
    alpha: float,
    *,
    n_worlds: int = 3000,
    seed: int = 0,
) -> float:
    """Constant limit that holds the averaged false-alarm probability at alpha.

    Each world draws a Phase I record of ``n`` readings from the AR(1) model
    with the given true coefficient, estimates its mean, variance and
    coefficient, standardizes an independent Phase II path of ``horizon``
    readings with them and records the EWMA peak. The limit is the
    ``1 - alpha`` quantile of the peaks, so the probability of a signal
    averaged over Phase I records is ``alpha`` up to the Monte Carlo error.
    It needs the true coefficient and does not use the estimate in the limit;
    it is the benchmark of the bootstrap rule.

    Args:
        phi: True coefficient in ``(-1, 1)``.
        n: Phase I record length, at least ten.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length, at least one.
        alpha: Target false-alarm probability within the horizon.
        n_worlds: Simulated worlds, at least ten.
        seed: Non-negative seed.

    Returns:
        The limit ``h`` on ``|y_t|``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-093].

    """
    p = _check_phi(phi)
    count = _check_count(n, "n", 10)
    lam = _check_smoothing(smoothing)
    t = _check_count(horizon, "horizon", 1)
    a = _check_alpha(alpha)
    worlds = _check_count(n_worlds, "n_worlds", 10)
    rng = random.Random(derive_seed(seed, "ewma-direct-limit"))
    peaks: list[float] = []
    while len(peaks) < worlds:
        phase_one = _simulate(count, 0.0, 1.0, p, rng)
        phase_two = _simulate(t, 0.0, 1.0, p, rng)
        core = _fit_core(phase_one)
        if core is None:
            continue
        mu, v, _ = core
        scale = math.sqrt(v)
        peaks.append(_peak([(w - mu) / scale for w in phase_two], lam))
    return _quantile_limit(peaks, a)


@_equation("EQ-MEAS-QC-092")
def _interpolate_multiplier(
    grid: Sequence[float], values: Sequence[float], phi: float
) -> float:
    """Interpolate the multiplier linearly in ``phi``.

    Args:
        grid: Increasing grid.
        values: Multipliers at the grid points.
        phi: Evaluation point; outside the grid the nearest value is used.

    Returns:
        The interpolated multiplier.

    References:
        [EQ-MEAS-QC-092]. No mathematical equation is evaluated.

    """
    if phi <= grid[0]:
        return values[0]
    if phi >= grid[-1]:
        return values[-1]
    hi = next(i for i, g in enumerate(grid) if g >= phi)
    w = (phi - grid[hi - 1]) / (grid[hi] - grid[hi - 1])
    return (1.0 - w) * values[hi - 1] + w * values[hi]


@dataclass(frozen=True)
class EwmaLimitCurve:
    """Plug-in limits and bootstrap multipliers on a grid of fitted ``phi``.

    Attributes:
        phis: Increasing grid of coefficients.
        known: Known-parameter limit ``H`` at each grid point (the plug-in
            limit that treats the estimate as the truth).
        multiplier: Bootstrap multiplier at each grid point.
        n: Phase I record length.
        smoothing: ``lambda``.
        horizon: Phase II length.
        alpha: Target false-alarm probability.
        n_boot: Bootstrap worlds per grid point.

    References:
        [EQ-MEAS-QC-092].

    """

    phis: tuple[float, ...]
    known: tuple[float, ...]
    multiplier: tuple[float, ...]
    n: int
    smoothing: float
    horizon: int
    alpha: float
    n_boot: int

    @_equation("EQ-MEAS-QC-092")
    def limits(self, phi_hat: float) -> tuple[float, float]:
        """Return the plug-in and the corrected limit at an estimate.

        Args:
            phi_hat: Estimated coefficient; values outside the grid use the
                nearest grid point.

        Returns:
            ``(H, lambda_m * H)`` with ``H`` interpolated linearly in its
            logarithm and ``lambda_m`` linearly in ``phi``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-QC-092]. No mathematical equation is evaluated.

        """
        finite_real(phi_hat, "phi_hat")
        plug = _log_interp(self.phis, self.known, phi_hat)
        lam_m = _interpolate_multiplier(self.phis, self.multiplier, phi_hat)
        return plug, lam_m * plug


@_equation("EQ-MEAS-QC-092")
@_scientific_method(
    "uncertis.ewma_limit_curve", operation="measurement.quality_control.limit_table"
)
def ewma_limit_curve(
    n: int,
    smoothing: float,
    horizon: int,
    alpha: float,
    phis: Sequence[float],
    *,
    n_boot: int = 1000,
    known_paths: int = 2000,
    seed: int = 0,
) -> EwmaLimitCurve:
    """Tabulate the plug-in limits and bootstrap multipliers on a grid.

    Args:
        n: Phase I record length, at least ten.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length.
        alpha: Target false-alarm probability within the horizon.
        phis: Increasing grid of coefficients in ``(-1, 1)``, at least two.
        n_boot: Bootstrap worlds per grid point.
        known_paths: Simulated paths per grid point of the known table.
        seed: Non-negative seed.

    Returns:
        The tabulated limits.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-092].

    """
    grid = _check_grid(phis)
    known = known_ewma_limit_table(
        grid,
        smoothing,
        horizon,
        alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "ewma-curve-known"),
    )
    mult = tuple(
        ewma_bootstrap_limit_multiplier(
            p,
            n,
            smoothing,
            horizon,
            alpha,
            grid,
            known,
            n_boot=n_boot,
            seed=derive_seed(seed, "ewma-curve-boot", i),
        )
        for i, p in enumerate(grid)
    )
    return EwmaLimitCurve(
        phis=grid,
        known=known,
        multiplier=mult,
        n=n,
        smoothing=float(smoothing),
        horizon=horizon,
        alpha=float(alpha),
        n_boot=n_boot,
    )


@dataclass(frozen=True)
class EstimatedEwmaChart:
    """A Phase II EWMA designed from a Phase I record.

    Attributes:
        fit: The joint estimate of the baseline.
        smoothing: ``lambda``.
        horizon: Phase II length the false-alarm probability refers to.
        alpha: Target false-alarm probability within the horizon.
        plug_in_limit: Limit on ``|y_t|`` that treats the estimate as the
            truth.
        corrected_limit: ``multiplier * plug_in_limit``.
        multiplier: Bootstrap multiplier of the plug-in limit.

    References:
        [EQ-MEAS-QC-092].

    """

    fit: Ar1Fit
    smoothing: float
    horizon: int
    alpha: float
    plug_in_limit: float
    corrected_limit: float
    multiplier: float

    @_equation("EQ-MEAS-QC-011")
    def monitor(self, *, corrected: bool = True) -> EwmaMonitor:
        """Return a fresh monitor standardized with the fitted baseline.

        Args:
            corrected: Use the corrected limit, else the plug-in limit.

        Returns:
            A :class:`uncertis.measurement.quality_control.monitors.EwmaMonitor` whose
            width is the limit divided by ``sqrt(lambda / (2 - lambda))``.

        References:
            [EQ-MEAS-QC-011].

        """
        limit = self.corrected_limit if corrected else self.plug_in_limit
        lam = self.smoothing
        return EwmaMonitor(
            lam,
            limit / math.sqrt(lam / (2.0 - lam)),
            target=self.fit.mean,
            scale=math.sqrt(self.fit.variance),
        )

    @_equation("EQ-MEAS-QC-090")
    def ar1_width(self, *, corrected: bool = True) -> float:
        """Return the limit in asymptotic standard deviations under AR(1).

        Args:
            corrected: Use the corrected limit, else the plug-in limit.

        Returns:
            The limit divided by the square root of the asymptotic variance of
            the statistic at the fitted coefficient. This unit differs from the
            ``width`` that ``EwmaMonitor``, ``ewma_arl`` and ``ewma_arl_ar1``
            take, which counts the independent-reading asymptotic deviation
            ``sqrt(lambda / (2 - lambda))``.

        References:
            [EQ-MEAS-QC-090].

        """
        limit = self.corrected_limit if corrected else self.plug_in_limit
        return limit / math.sqrt(ewma_ar1_variance(self.smoothing, self.fit.phi))


@_equation("EQ-MEAS-QC-074")
@_equation("EQ-MEAS-QC-092")
@_scientific_method(
    "uncertis.estimated_ewma_chart",
    operation="measurement.quality_control.baseline_limit_design",
)
def estimated_ewma_chart(
    baseline: Sequence[float],
    smoothing: float,
    horizon: int,
    alpha: float,
    *,
    n_boot: int = 1500,
    known_paths: int = 2000,
    seed: int = 0,
    phis: Sequence[float] = _DEFAULT_GRID,
) -> EstimatedEwmaChart:
    """Fit a Phase I baseline and design the Phase II EWMA limit from it.

    Args:
        baseline: The Phase I readings, at least ten.
        smoothing: ``lambda`` in ``(0, 1]``.
        horizon: Phase II length the false-alarm probability refers to.
        alpha: Target false-alarm probability within the horizon.
        n_boot: Bootstrap worlds.
        known_paths: Simulated paths per grid point of the known table.
        seed: Non-negative seed.
        phis: Grid of the known-limit table.

    Returns:
        The fit, both limits and the multiplier.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-074], [EQ-MEAS-QC-092].

    """
    xs = _check_series(baseline, 10)
    lam = _check_smoothing(smoothing)
    fit = fit_ar1(xs)
    grid = _check_grid(phis)
    known = known_ewma_limit_table(
        grid,
        lam,
        horizon,
        alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "ewma-chart-known"),
    )
    mult = ewma_bootstrap_limit_multiplier(
        fit.phi,
        fit.n,
        lam,
        horizon,
        alpha,
        grid,
        known,
        n_boot=n_boot,
        seed=derive_seed(seed, "ewma-chart-boot"),
    )
    plug = _log_interp(grid, known, fit.phi)
    return EstimatedEwmaChart(
        fit=fit,
        smoothing=lam,
        horizon=horizon,
        alpha=float(alpha),
        plug_in_limit=plug,
        corrected_limit=mult * plug,
        multiplier=mult,
    )


@dataclass(frozen=True)
class EstimatedEwmaStudy:
    """Unconditional false-alarm rates of the known, plug-in and corrected limits.

    Attributes:
        known_rate: Rate of the chart with the true mean, variance and ``phi``.
        plug_in_rate: Rate when the estimates are used as if true.
        corrected_rate: Rate with the bootstrap-corrected limit.
        known_limit: The known-parameter limit.
        mean_plug_in_limit: Mean plug-in limit over the records.
        mean_corrected_limit: Mean corrected limit over the records.
        mean_phi_hat: Mean estimated coefficient.
        replications: Number of Phase I and Phase II pairs.
        mc_se: Binomial standard error of each rate, ``sqrt(r (1 - r) / R)``
            for the known, plug-in and corrected rates in that order.

    References:
        [EQ-MEAS-QC-092].

    """

    known_rate: float
    plug_in_rate: float
    corrected_rate: float
    known_limit: float
    mean_plug_in_limit: float
    mean_corrected_limit: float
    mean_phi_hat: float
    replications: int
    mc_se: tuple[float, float, float]


@_equation("EQ-MEAS-QC-092")
@_scientific_method(
    "uncertis.estimated_ewma_false_alarm_study",
    operation="measurement.quality_control.ewma_false_alarm_rate",
)
def estimated_ewma_false_alarm_study(
    true_mean: float,
    true_variance: float,
    true_phi: float,
    curve: EwmaLimitCurve,
    replications: int,
    *,
    seed: int = 0,
    known_paths: int = 4000,
) -> EstimatedEwmaStudy:
    """Seeded unconditional false-alarm rates of the three limits.

    Each replication draws a Phase I record of ``curve.n`` readings from the
    true process, fits it, and runs the Phase II chart on a fresh in-control
    record of ``curve.horizon`` readings, standardized with the fit, with the
    plug-in and the corrected limit of the curve; the known-parameter chart
    is run on the same Phase II record. The rates are the fractions of
    replications whose chart signalled.

    Args:
        true_mean: True mean.
        true_variance: True marginal variance.
        true_phi: True coefficient.
        curve: The tabulated limits.
        replications: Number of replications, at least ten.
        seed: Non-negative seed.
        known_paths: Paths for the known-parameter limit.

    Returns:
        The study.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-092].

    """
    mu = require_finite_real(true_mean, name="true_mean")
    var = _check_positive(true_variance, "true_variance")
    p = _check_phi(true_phi)
    reps = _check_count(replications, "replications", 10)
    sd = math.sqrt(var)
    lam = curve.smoothing
    known = known_parameter_ewma_limit(
        p,
        lam,
        curve.horizon,
        curve.alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "ewma-study-known"),
    )
    rng = random.Random(derive_seed(seed, "ewma-study"))
    hits = [0, 0, 0]
    sum_plug = sum_corr = sum_phi = 0.0
    done = 0
    while done < reps:
        phase_one = _simulate(curve.n, mu, sd, p, rng)
        phase_two = _simulate(curve.horizon, mu, sd, p, rng)
        core = _fit_core(phase_one)
        if core is None:
            continue
        m_hat, v_hat, phi_hat = core
        done += 1
        plug, corr = curve.limits(phi_hat)
        peak = _peak([(w - m_hat) / math.sqrt(v_hat) for w in phase_two], lam)
        true_peak = _peak([(w - mu) / sd for w in phase_two], lam)
        hits[0] += true_peak >= known
        hits[1] += peak >= plug
        hits[2] += peak >= corr
        sum_plug += plug
        sum_corr += corr
        sum_phi += phi_hat
    rates = [h / reps for h in hits]
    return EstimatedEwmaStudy(
        known_rate=rates[0],
        plug_in_rate=rates[1],
        corrected_rate=rates[2],
        known_limit=known,
        mean_plug_in_limit=sum_plug / reps,
        mean_corrected_limit=sum_corr / reps,
        mean_phi_hat=sum_phi / reps,
        replications=reps,
        mc_se=(
            math.sqrt(rates[0] * (1 - rates[0]) / reps),
            math.sqrt(rates[1] * (1 - rates[1]) / reps),
            math.sqrt(rates[2] * (1 - rates[2]) / reps),
        ),
    )
