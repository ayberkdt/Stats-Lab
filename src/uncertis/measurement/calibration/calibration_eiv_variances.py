"""Unknown error variances and uncertain or shared references of a calibration.

Two extensions of :mod:`uncertis.measurement.calibration.calibration_structural` and
:mod:`uncertis.measurement.calibration.dark_uncertainty_tests`, both derived here.

**Unknown error variances with replicate readings**
(:func:`bayesian_eiv_line_replicates`). The Gibbs sampler of
:func:`uncertis.measurement.bayesian_eiv_line` takes the standard
uncertainties of the reference values and of the indications as known. Here
the variances ``vx`` and ``vz`` of the single readings are unknown with
inverse-gamma priors and every point carries several readings of
the reference and of the indication, which identify them: the within-point sums
of squares are the sufficient statistics of ``vx`` and ``vz``
[EQ-MEAS-CAL-050]. Each new full conditional is an inverse-gamma law; the
latent value and the line keep the conjugate forms of
[EQ-MEAS-CAL-032] with the point means and the precisions ``m_i / vx`` and
``k_i / vz``. With a prior concentrated at a value the sampler is the
known-variance sampler of the point means [EQ-MEAS-CAL-051];
:func:`eiv_replicate_coverage_study` simulates the coverage of the credible
intervals of the slope and of both variances.

**Uncertain reference values** (:func:`uncertain_reference_line`). A line
``z = a + b X`` whose reference values are known only as ``x_i`` with standard
uncertainty ``r_i`` has the variance ``uz_i^2 + b^2 r_i^2`` in the direction
of the indication: the reference uncertainty is multiplied by the squared
slope, so the variance depends on the parameter that is estimated
[EQ-MEAS-CAL-052]. A single reference value shared by all standards or all
laboratories adds a rank-one term ``b^2 s^2 1 1'`` (the matrix of ones) to the
covariance; because a constant added to every indication is absorbed by the
intercept, the term leaves the restricted estimate of the slope unchanged
and adds ``b^2 s^2`` to the variance of the intercept
[EQ-MEAS-CAL-053]. The same algebra for the consensus of laboratories is
:func:`consensus_with_shared_reference` (the consensus value and the
between-laboratory variance are unchanged and ``s^2`` is added to the variance
of the consensus value). At zero reference uncertainty every result is the
existing one: the weighted line and
:func:`uncertis.measurement.consensus_with_reference_uncertainty`
[EQ-MEAS-CAL-054]. :func:`uncertain_reference_study` and
:func:`shared_reference_study` report bias and coverage on seeded
simulations with their Monte Carlo standard errors.

The module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-050], [EQ-MEAS-CAL-051], [EQ-MEAS-CAL-052],
    [EQ-MEAS-CAL-053], [EQ-MEAS-CAL-054], [EQ-MEAS-CAL-032],
    [EQ-MEAS-CAL-041], [REF-GELMAN-ETAL-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import open_level as _level
from uncertis.measurement.calibration.calibration import ols_line
from uncertis.measurement.calibration.calibration_bayes import (
    _count,
    _line_covariance,
    _line_data,
    _uncertainties,
    _weighted_line,
)
from uncertis.measurement.calibration.calibration_structural import (
    ConditionalLaw,
    EivPrior,
    PosteriorSummary,
    _mean_sd,
    _quantile,
    _sample_conditional,
    effective_sample_size,
)
from uncertis.measurement.calibration.dark_uncertainty_tests import (
    consensus_with_reference_uncertainty,
    effective_uncertainties,
)
from uncertis.measurement.quality_control.interlaboratory import ConsensusFit

__all__ = [
    "BayesianEivReplicatePosterior",
    "EivReplicateCoverageStudy",
    "EivReplicateState",
    "EivVariancePrior",
    "SharedReferenceConsensus",
    "SharedReferenceStudy",
    "UncertainReferenceFit",
    "UncertainReferenceStudy",
    "bayesian_eiv_line_replicates",
    "consensus_with_shared_reference",
    "eiv_replicate_coverage_study",
    "eiv_replicate_full_conditional",
    "eiv_replicate_log_joint",
    "shared_reference_study",
    "uncertain_reference_line",
    "uncertain_reference_log_likelihood",
    "uncertain_reference_study",
]

# ----------------------------------------------- unknown variances, replicates


@dataclass(frozen=True)
class EivVariancePrior:
    """Declared proper prior of the sampler with unknown error variances.

    The prior of the line, of the mean and of the variance of the latent
    values is the :class:`~uncertis.measurement.EivPrior`; the variances of a
    single reading of the reference and of the indication get independent
    inverse-gamma laws ``p(v) ~ v^(-alpha - 1) exp(-beta / v)``
    [EQ-MEAS-CAL-050]. A law concentrated at ``v0`` is ``alpha`` large with
    ``beta = (alpha - 1) v0`` (mean ``v0``, relative standard deviation
    ``1 / sqrt(alpha - 2)``).

    Args:
        line: Prior of the slope, intercept, mean and variance of the latent
            values.
        x_shape: Shape of the inverse-gamma prior of the reference variance.
        x_scale: Scale of that prior.
        z_shape: Shape of the inverse-gamma prior of the indication variance.
        z_scale: Scale of that prior.

    Raises:
        ValueError: If a shape or scale is not positive and finite.

    References:
        [EQ-MEAS-CAL-050].

    """

    line: EivPrior
    x_shape: float
    x_scale: float
    z_shape: float
    z_scale: float

    @_equation("EQ-MEAS-CAL-050")
    def __post_init__(self) -> None:
        """Validate the variance prior parameters.

        Raises:
            ValueError: If a parameter is not finite or not positive.

        References:
            [EQ-MEAS-CAL-050]. No mathematical equation is evaluated.

        """
        for name in ("x_shape", "x_scale", "z_shape", "z_scale"):
            v = require_finite_real(getattr(self, name), name=name)
            if v <= 0.0:
                raise ValueError(f"{name} must be positive")

    @_equation("EQ-MEAS-CAL-050")
    def describe(self) -> str:
        """Return the prior as text for reports.

        Returns:
            One sentence naming every parameter.

        References:
            [EQ-MEAS-CAL-050]. No mathematical equation is evaluated.

        """
        return (
            f"{self.line.describe()}, vx ~ InvGamma({self.x_shape:g}, "
            f"{self.x_scale:g}), vz ~ InvGamma({self.z_shape:g}, {self.z_scale:g})"
        )


@dataclass(frozen=True)
class EivReplicateState:
    """One point of the parameter space with unknown error variances.

    Args:
        xi: Latent reference values.
        slope: Slope ``a``.
        intercept: Intercept ``b``.
        mean_true: Mean ``mu`` of the latent values.
        variance_true: Variance ``s`` of the latent values.
        variance_x: Variance of a single reference reading.
        variance_z: Variance of a single indication reading.

    References:
        [EQ-MEAS-CAL-050].

    """

    xi: tuple[float, ...]
    slope: float
    intercept: float
    mean_true: float
    variance_true: float
    variance_x: float
    variance_z: float


@dataclass(frozen=True)
class _Suff:
    """Per-point sufficient statistics of the replicate readings.

    Args:
        m: Number of reference readings of each point.
        xbar: Mean of the reference readings of each point.
        ssx: Within-point sum of squares of the reference readings.
        k: Number of indication readings of each point.
        zbar: Mean of the indication readings of each point.
        ssz: Within-point sum of squares of the indication readings.

    References:
        [EQ-MEAS-CAL-050].

    """

    m: tuple[int, ...]
    xbar: tuple[float, ...]
    ssx: tuple[float, ...]
    k: tuple[int, ...]
    zbar: tuple[float, ...]
    ssz: tuple[float, ...]


@_equation("EQ-MEAS-CAL-050")
def _group(
    values: Sequence[Sequence[float]], name: str
) -> tuple[tuple[tuple[float, ...], ...], tuple[int, ...], tuple[float, ...]]:
    """Validate the readings of one quantity and reduce them.

    Args:
        values: One sequence of readings per point.
        name: Name used in error messages.

    Returns:
        ``(readings, counts, within sums of squares)``.

    Raises:
        ValueError: If a point has no reading or a reading is not finite.

    References:
        [EQ-MEAS-CAL-050]. The within-point sum of squares is
        ``sum_j (v_ij - mean_i)^2``.

    """
    groups = []
    for i, row in enumerate(values):
        r = tuple(require_finite_real(v, name=name) for v in row)
        if not r:
            raise ValueError(f"point {i} has no {name} reading")
        groups.append(r)
    counts = tuple(len(r) for r in groups)
    sums = tuple(math.fsum((v - math.fsum(r) / len(r)) ** 2 for v in r) for r in groups)
    return tuple(groups), counts, sums


@_equation("EQ-MEAS-CAL-050")
def _prepare(
    x_readings: Sequence[Sequence[float]], z_readings: Sequence[Sequence[float]]
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], _Suff]:
    """Validate the replicate readings and compute their statistics.

    Args:
        x_readings: Readings of the reference value, one sequence per point.
        z_readings: Readings of the indication, one sequence per point.

    Returns:
        ``(x readings, z readings, sufficient statistics)``.

    Raises:
        ValueError: If fewer than three points are given, the numbers of
            points differ, or the replicates do not identify a variance (no
            point with two readings of the reference or of the indication).

    References:
        [EQ-MEAS-CAL-050]. No mathematical equation is evaluated beyond the
        means and sums of squares.

    """
    xr, m, ssx = _group(x_readings, "x")
    zr, k, ssz = _group(z_readings, "z")
    if len(xr) != len(zr) or len(xr) < 3:
        raise ValueError("at least three points with matching x and z readings")
    if sum(m) - len(m) < 1 or sum(k) - len(k) < 1:
        raise ValueError(
            "the replicates do not identify the variances: at least one point "
            "needs two readings of the reference and of the indication"
        )
    xbar = tuple(math.fsum(r) / len(r) for r in xr)
    zbar = tuple(math.fsum(r) / len(r) for r in zr)
    if max(xbar) == min(xbar):
        raise ValueError("the reference readings must not all be equal")
    return xr, zr, _Suff(m, xbar, ssx, k, zbar, ssz)


@_equation("EQ-MEAS-CAL-050")
@_scientific_method(
    "uncertis.eiv_replicate_log_joint",
    operation="measurement.calibration.eiv_replicate_log_posterior",
)
def eiv_replicate_log_joint(
    x_readings: Sequence[Sequence[float]],
    z_readings: Sequence[Sequence[float]],
    state: EivReplicateState,
    prior: EivVariancePrior,
) -> float:
    """Return the unnormalised log joint density with unknown variances.

    ``sum_ij [-(x_ij - xi_i)^2 / (2 vx)] - (N_x / 2) ln vx + sum_ij
    [-(z_ij - a xi_i - b)^2 / (2 vz)] - (N_z / 2) ln vz - sum_i (xi_i - mu)^2 /
    (2 s) - (n / 2) ln s`` plus the log priors, including ``-(alpha + 1) ln v
    - beta / v`` for each error variance [EQ-MEAS-CAL-050]. It sums the raw
    readings, independently of the sufficient statistics of the conditionals.

    Args:
        x_readings: Readings of the reference value, one sequence per point.
        z_readings: Readings of the indication, one sequence per point.
        state: Latent values and parameters.
        prior: The declared prior.

    Returns:
        The log density up to an additive constant.

    Raises:
        ValueError: If an input is invalid or a variance is not positive.

    References:
        [EQ-MEAS-CAL-050].

    """
    xr, zr, _suff = _prepare(x_readings, z_readings)
    n = len(xr)
    if len(state.xi) != n:
        raise ValueError("state.xi must have one value per point")
    for name in ("variance_true", "variance_x", "variance_z"):
        if not getattr(state, name) > 0.0:
            raise ValueError(f"{name} must be positive")
    a, b, mu = state.slope, state.intercept, state.mean_true
    s, vx, vz = state.variance_true, state.variance_x, state.variance_z
    total = 0.0
    n_x = n_z = 0
    for xi, xs, zs in zip(state.xi, xr, zr, strict=True):
        total -= 0.5 * math.fsum((v - xi) ** 2 for v in xs) / vx
        total -= 0.5 * math.fsum((v - a * xi - b) ** 2 for v in zs) / vz
        total -= 0.5 * (xi - mu) ** 2 / s
        n_x += len(xs)
        n_z += len(zs)
    total -= 0.5 * n_x * math.log(vx) + 0.5 * n_z * math.log(vz)
    total -= 0.5 * n * math.log(s)
    line = prior.line
    total -= 0.5 * ((a - line.slope_mean) / line.slope_sd) ** 2
    total -= 0.5 * ((b - line.intercept_mean) / line.intercept_sd) ** 2
    total -= 0.5 * ((mu - line.mean_true_mean) / line.mean_true_sd) ** 2
    total -= (line.variance_shape + 1.0) * math.log(s) + line.variance_scale / s
    total -= (prior.x_shape + 1.0) * math.log(vx) + prior.x_scale / vx
    total -= (prior.z_shape + 1.0) * math.log(vz) + prior.z_scale / vz
    return total


@_equation("EQ-MEAS-CAL-050")
def _xi_replicate_moments(
    suff: _Suff, i: int, state: EivReplicateState
) -> tuple[float, float]:
    """Return the mean and variance of one latent value's full conditional.

    Args:
        suff: Sufficient statistics of the readings.
        i: Zero-based index of the point.
        state: The values of every other block.

    Returns:
        ``(mean, variance)`` with precision ``m_i / vx + a^2 k_i / vz +
        1 / s``.

    References:
        [EQ-MEAS-CAL-050].

    """
    a, b = state.slope, state.intercept
    prec = (
        suff.m[i] / state.variance_x
        + a * a * suff.k[i] / state.variance_z
        + 1.0 / state.variance_true
    )
    mean = (
        suff.m[i] * suff.xbar[i] / state.variance_x
        + a * suff.k[i] * (suff.zbar[i] - b) / state.variance_z
        + state.mean_true / state.variance_true
    ) / prec
    return mean, 1.0 / prec


@_equation("EQ-MEAS-CAL-050")
def _replicate_law(
    suff: _Suff, state: EivReplicateState, prior: EivVariancePrior, target: str
) -> ConditionalLaw:
    """Return a full conditional law for validated inputs.

    Args:
        suff: Sufficient statistics of the readings.
        state: The values of every other block.
        prior: The declared prior.
        target: See :func:`eiv_replicate_full_conditional`.

    Returns:
        The conditional law.

    Raises:
        ValueError: If the target is unknown or a latent index is out of range.

    References:
        [EQ-MEAS-CAL-050].

    """
    n = len(suff.m)
    line = prior.line
    s, mu = state.variance_true, state.mean_true
    if target.startswith("xi:"):
        i = int(target[3:])
        if not 0 <= i < n:
            raise ValueError("latent index out of range")
        mean, var = _xi_replicate_moments(suff, i, state)
        return ConditionalLaw("normal", (mean,), ((var,),))
    if target == "line":
        w = [k / state.variance_z for k in suff.k]
        l11 = 1.0 / line.slope_sd**2 + math.fsum(
            wi * xi * xi for wi, xi in zip(w, state.xi, strict=True)
        )
        l12 = math.fsum(wi * xi for wi, xi in zip(w, state.xi, strict=True))
        l22 = 1.0 / line.intercept_sd**2 + math.fsum(w)
        r1 = line.slope_mean / line.slope_sd**2 + math.fsum(
            wi * xi * zb for wi, xi, zb in zip(w, state.xi, suff.zbar, strict=True)
        )
        r2 = line.intercept_mean / line.intercept_sd**2 + math.fsum(
            wi * zb for wi, zb in zip(w, suff.zbar, strict=True)
        )
        det = l11 * l22 - l12 * l12
        c11, c12, c22 = l22 / det, -l12 / det, l11 / det
        mean_pair = (c11 * r1 + c12 * r2, c12 * r1 + c22 * r2)
        return ConditionalLaw("bivariate-normal", mean_pair, ((c11, c12), (c12, c22)))
    if target == "mean_true":
        prec = n / s + 1.0 / line.mean_true_sd**2
        mean = (
            math.fsum(state.xi) / s + line.mean_true_mean / line.mean_true_sd**2
        ) / prec
        return ConditionalLaw("normal", (mean,), ((1.0 / prec,),))
    if target == "variance_true":
        rate = line.variance_scale + 0.5 * math.fsum((v - mu) ** 2 for v in state.xi)
        return ConditionalLaw(
            "inverse-gamma", shape=line.variance_shape + 0.5 * n, scale=rate
        )
    if target == "variance_x":
        ss = math.fsum(suff.ssx) + math.fsum(
            m * (xb - xi) ** 2
            for m, xb, xi in zip(suff.m, suff.xbar, state.xi, strict=True)
        )
        return ConditionalLaw(
            "inverse-gamma",
            shape=prior.x_shape + 0.5 * sum(suff.m),
            scale=prior.x_scale + 0.5 * ss,
        )
    if target == "variance_z":
        a, b = state.slope, state.intercept
        ss = math.fsum(suff.ssz) + math.fsum(
            k * (zb - a * xi - b) ** 2
            for k, zb, xi in zip(suff.k, suff.zbar, state.xi, strict=True)
        )
        return ConditionalLaw(
            "inverse-gamma",
            shape=prior.z_shape + 0.5 * sum(suff.k),
            scale=prior.z_scale + 0.5 * ss,
        )
    raise ValueError(f"unknown target {target!r}")


@_equation("EQ-MEAS-CAL-032")
@_equation("EQ-MEAS-CAL-050")
@_scientific_method(
    "uncertis.eiv_replicate_full_conditional",
    operation="measurement.calibration.eiv_replicate_conditional_law",
)
def eiv_replicate_full_conditional(
    x_readings: Sequence[Sequence[float]],
    z_readings: Sequence[Sequence[float]],
    state: EivReplicateState,
    prior: EivVariancePrior,
    target: str,
) -> ConditionalLaw:
    """Return the full conditional law of one block of the sampler.

    With ``m_i`` readings of the reference (mean ``xbar_i``) and ``k_i``
    readings of the indication (mean ``zbar_i``) at point ``i``, the latent
    value ``xi_i`` is normal with precision ``P_i = m_i / vx + a^2 k_i / vz +
    1 / s`` and mean ``(m_i xbar_i / vx + a k_i (zbar_i - b) / vz + mu / s) /
    P_i``; the pair ``(a, b)`` is bivariate normal with the weights ``w_i =
    k_i / vz`` of the point means; ``mu`` and ``s`` are as in
    [EQ-MEAS-CAL-032]. The new blocks are inverse-gamma: ``vx`` with shape
    ``alpha_x + N_x / 2`` and scale ``beta_x + sum_ij (x_ij - xi_i)^2 / 2``,
    ``vz`` with shape ``alpha_z + N_z / 2`` and scale ``beta_z + sum_ij
    (z_ij - a xi_i - b)^2 / 2`` [EQ-MEAS-CAL-050].

    Args:
        x_readings: Readings of the reference value, one sequence per point.
        z_readings: Readings of the indication, one sequence per point.
        state: The values of every other block.
        prior: The declared prior.
        target: ``"xi:<i>"`` (zero-based index), ``"line"``, ``"mean_true"``,
            ``"variance_true"``, ``"variance_x"`` or ``"variance_z"``.

    Returns:
        The conditional law given the other blocks of ``state``.

    Raises:
        ValueError: If an input is invalid or the target is unknown.

    References:
        [EQ-MEAS-CAL-050].

    """
    _xr, _zr, suff = _prepare(x_readings, z_readings)
    if len(state.xi) != len(suff.m):
        raise ValueError("state.xi must have one value per point")
    for name in ("variance_true", "variance_x", "variance_z"):
        if not getattr(state, name) > 0.0:
            raise ValueError(f"{name} must be positive")
    return _replicate_law(suff, state, prior, target)


@_equation("EQ-MEAS-CAL-051")
def _summarise(draws: Sequence[float], level: float) -> PosteriorSummary:
    """Summarise the draws of one scalar.

    Args:
        draws: Retained draws.
        level: Credible level.

    Returns:
        Mean, standard deviation, median, equal-tailed interval, effective
        sample size and the Monte Carlo standard error of the mean.

    References:
        [EQ-MEAS-CAL-051].

    """
    mean, sd = _mean_sd(draws)
    ordered = sorted(draws)
    ess = effective_sample_size(draws)
    return PosteriorSummary(
        mean,
        sd,
        _quantile(ordered, 0.5),
        _quantile(ordered, 0.5 - 0.5 * level),
        _quantile(ordered, 0.5 + 0.5 * level),
        level,
        ess,
        sd / math.sqrt(ess),
    )


@dataclass(frozen=True)
class BayesianEivReplicatePosterior:
    """Draws of the Bayesian line with unknown error variances.

    Args:
        slope: Retained draws of the slope.
        intercept: Retained draws of the intercept.
        mean_true: Retained draws of the mean of the latent values.
        variance_true: Retained draws of their variance.
        variance_x: Retained draws of the variance of a reference reading.
        variance_z: Retained draws of the variance of an indication reading.
        xi_mean: Posterior mean of every latent reference value.
        level: Default credible level.
        iterations: Sweeps after the burn-in (before thinning).
        burn_in: Discarded sweeps.
        thin: Thinning interval.
        prior: The declared prior.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-050], [EQ-MEAS-CAL-051].

    """

    slope: tuple[float, ...]
    intercept: tuple[float, ...]
    mean_true: tuple[float, ...]
    variance_true: tuple[float, ...]
    variance_x: tuple[float, ...]
    variance_z: tuple[float, ...]
    xi_mean: tuple[float, ...]
    level: float
    iterations: int
    burn_in: int
    thin: int
    prior: EivVariancePrior
    seed: int

    @_equation("EQ-MEAS-CAL-051")
    def summary(
        self, name: str = "slope", level: float | None = None
    ) -> PosteriorSummary:
        """Summarise the draws of one parameter.

        Args:
            name: ``"slope"``, ``"intercept"``, ``"mean_true"``,
                ``"variance_true"``, ``"variance_x"`` or ``"variance_z"``.
            level: Credible level; defaults to :attr:`level`.

        Returns:
            Mean, standard deviation, median, equal-tailed interval,
            effective sample size and Monte Carlo standard error of the mean.

        Raises:
            ValueError: If the name or level is invalid.

        References:
            [EQ-MEAS-CAL-051].

        """
        if name not in (
            "slope",
            "intercept",
            "mean_true",
            "variance_true",
            "variance_x",
            "variance_z",
        ):
            raise ValueError(f"unknown parameter {name!r}")
        lv = self.level if level is None else _level(level)
        draws: tuple[float, ...] = getattr(self, name)
        return _summarise(draws, lv)


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-CAL-050")
def _replicate_start(suff: _Suff, prior: EivVariancePrior) -> EivReplicateState:
    """Return the starting point of the sampler.

    Args:
        suff: Sufficient statistics of the readings.
        prior: The declared prior.

    Returns:
        ``xi`` at the point means, the least-squares line of the indication
        means on the reference means, the mean and sample variance of the
        reference means and the pooled within-point variances (the prior
        mode where a pooled variance is zero).

    References:
        [EQ-MEAS-CAL-050]. No mathematical equation is evaluated beyond the
        ordinary least-squares line of [EQ-MEAS-CAL-004].

    """
    n = len(suff.m)
    line = ols_line(suff.xbar, suff.zbar)
    mean = math.fsum(suff.xbar) / n
    var = math.fsum((v - mean) ** 2 for v in suff.xbar) / (n - 1)
    dof_x = sum(suff.m) - n
    dof_z = sum(suff.k) - n
    vx = math.fsum(suff.ssx) / dof_x
    vz = math.fsum(suff.ssz) / dof_z
    return EivReplicateState(
        suff.xbar,
        line.slope,
        line.intercept,
        mean,
        var if var > 0.0 else prior.line.variance_scale,
        vx if vx > 0.0 else prior.x_scale / (prior.x_shape + 1.0),
        vz if vz > 0.0 else prior.z_scale / (prior.z_shape + 1.0),
    )


@_equation("EQ-MEAS-CAL-050")
@_equation("EQ-MEAS-CAL-051")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gaussian regression chapters do not establish this Gibbs model with latent "
        "true values, paired replicate measurements and distinct unknown error "
        "variances. Locator read in the archived open-access copy "
        "(sites.stat.columbia.edu)."
    ),
)
@_scientific_method(
    "uncertis.bayesian_eiv_line_replicates",
    operation="measurement.calibration.line_posterior",
)
def bayesian_eiv_line_replicates(
    x_readings: Sequence[Sequence[float]],
    z_readings: Sequence[Sequence[float]],
    prior: EivVariancePrior,
    *,
    iterations: int = 4000,
    burn_in: int = 1000,
    thin: int = 1,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> BayesianEivReplicatePosterior:
    """Sample the posterior of a line with unknown error variances.

    The model is ``x_ij = xi_i + e_ij`` with ``Var(e) = vx``, ``z_ij = a xi_i
    + b + e'_ij`` with ``Var(e') = vz``, latent ``xi_i ~ N(mu, s)`` and the
    declared :class:`EivVariancePrior`. A Gibbs sweep draws every latent
    value, the pair ``(a, b)``, ``mu``, ``s``, ``vx`` and ``vz`` from their
    conjugate full conditionals ([EQ-MEAS-CAL-050], see
    :func:`eiv_replicate_full_conditional`). The chain starts at the point
    means, their least-squares line and the pooled within-point variances.
    Only the replicate readings identify ``vx`` and ``vz``: without a point
    that has two readings of each quantity the function refuses. The function
    reports what it sampled; no convergence is claimed beyond the effective
    sample size of the summary.

    Args:
        x_readings: Readings of the reference value, one sequence per point
            (at least three points, not all point means equal).
        z_readings: Readings of the indication, one sequence per point.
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
        [EQ-MEAS-CAL-050], [EQ-MEAS-CAL-051], [REF-GELMAN-ETAL-2013, Section 11.1].

    """
    _xr, _zr, suff = _prepare(x_readings, z_readings)
    n = len(suff.m)
    sweeps = _count(iterations, "iterations", 10)
    burn = _count(burn_in, "burn_in", 0)
    step = _count(thin, "thin", 1)
    lv = _level(level)
    stream = resolve_stream(seed)
    rng = stream.child("bayesian-eiv-replicates").generator()
    state = _replicate_start(suff, prior)
    draws: dict[str, list[float]] = {
        name: [] for name in ("a", "b", "mu", "s", "vx", "vz")
    }
    xi_sum = [0.0] * n
    kept = 0
    for sweep in range(burn + sweeps):
        xi = []
        for i in range(n):
            mean, var = _xi_replicate_moments(suff, i, state)
            xi.append(rng.gauss(mean, math.sqrt(var)))
        state = EivReplicateState(tuple(xi), *_tail(state))
        a, b = _sample_conditional(_replicate_law(suff, state, prior, "line"), rng)
        state = EivReplicateState(state.xi, a, b, *_tail(state)[2:])
        for target, field in (
            ("mean_true", "mean_true"),
            ("variance_true", "variance_true"),
            ("variance_x", "variance_x"),
            ("variance_z", "variance_z"),
        ):
            (value,) = _sample_conditional(
                _replicate_law(suff, state, prior, target), rng
            )
            state = _replace(state, field, value)
        if sweep >= burn and (sweep - burn) % step == 0:
            for key, value in (
                ("a", state.slope),
                ("b", state.intercept),
                ("mu", state.mean_true),
                ("s", state.variance_true),
                ("vx", state.variance_x),
                ("vz", state.variance_z),
            ):
                draws[key].append(value)
            for i in range(n):
                xi_sum[i] += state.xi[i]
            kept += 1
    return BayesianEivReplicatePosterior(
        tuple(draws["a"]),
        tuple(draws["b"]),
        tuple(draws["mu"]),
        tuple(draws["s"]),
        tuple(draws["vx"]),
        tuple(draws["vz"]),
        tuple(v / kept for v in xi_sum),
        lv,
        sweeps,
        burn,
        step,
        prior,
        stream.seed,
    )


@_equation("EQ-MEAS-CAL-050")
def _tail(state: EivReplicateState) -> tuple[float, ...]:
    """Return the scalar fields of a state in constructor order.

    Args:
        state: A state.

    Returns:
        ``(slope, intercept, mean_true, variance_true, variance_x,
        variance_z)``.

    References:
        [EQ-MEAS-CAL-050]. No mathematical equation is evaluated.

    """
    return (
        state.slope,
        state.intercept,
        state.mean_true,
        state.variance_true,
        state.variance_x,
        state.variance_z,
    )


@_equation("EQ-MEAS-CAL-050")
def _replace(state: EivReplicateState, field: str, value: float) -> EivReplicateState:
    """Return a copy of a state with one scalar field replaced.

    Args:
        state: A state.
        field: Name of a scalar field.
        value: New value.

    Returns:
        The new state.

    References:
        [EQ-MEAS-CAL-050]. No mathematical equation is evaluated.

    """
    values = dict(zip(_SCALARS, _tail(state), strict=True))
    values[field] = value
    return EivReplicateState(state.xi, *(values[k] for k in _SCALARS))


_SCALARS = (
    "slope",
    "intercept",
    "mean_true",
    "variance_true",
    "variance_x",
    "variance_z",
)


@dataclass(frozen=True)
class EivReplicateCoverageStudy:
    """Simulated coverage of the credible intervals with unknown variances.

    Args:
        replications: Number of simulated data sets.
        covered: Number whose interval of the slope contains the true slope.
        coverage: ``covered / replications`` for the slope.
        mcse: Binomial standard error ``sqrt(p (1 - p) / R)`` of that share.
        variance_x_coverage: Share of intervals containing the true ``vx``.
        variance_x_mcse: Its binomial standard error.
        variance_z_coverage: Share of intervals containing the true ``vz``.
        variance_z_mcse: Its binomial standard error.
        nominal: Credible level.
        z_score: ``(coverage - nominal) / sqrt(nominal (1 - nominal) / R)``.
        mean_length: Mean length of the credible interval of the slope.
        mean_ess: Mean effective sample size of the slope chains.
        prior: The prior used in every replication.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-051].

    """

    replications: int
    covered: int
    coverage: float
    mcse: float
    variance_x_coverage: float
    variance_x_mcse: float
    variance_z_coverage: float
    variance_z_mcse: float
    nominal: float
    z_score: float
    mean_length: float
    mean_ess: float
    prior: EivVariancePrior
    seed: int


@_equation("EQ-MEAS-CAL-050")
@_equation("EQ-MEAS-CAL-051")
@_scientific_method(
    "uncertis.eiv_replicate_coverage_study",
    operation="measurement.calibration.eiv_replicate_coverage",
)
def eiv_replicate_coverage_study(
    n: int,
    *,
    x_replicates: int,
    z_replicates: int,
    slope: float,
    intercept: float,
    mean_true: float,
    variance_true: float,
    variance_x: float,
    variance_z: float,
    prior: EivVariancePrior,
    replications: int = 200,
    iterations: int = 800,
    burn_in: int = 200,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> EivReplicateCoverageStudy:
    """Simulate the coverage of the credible intervals at a declared truth.

    Each replication draws ``xi_i ~ N(mean_true, variance_true)``,
    ``x_ij = xi_i + sqrt(variance_x) e`` for ``j <= x_replicates`` and
    ``z_ij = slope xi_i + intercept + sqrt(variance_z) e'`` for ``j <=
    z_replicates``, runs :func:`bayesian_eiv_line_replicates` and records
    whether the equal-tailed intervals contain the true slope and the true
    error variances [EQ-MEAS-CAL-051]. A credible interval is not a
    confidence interval; the shares are reported with their binomial Monte
    Carlo standard errors and the prior.

    Args:
        n: Points per data set (at least 5).
        x_replicates: Readings of the reference per point (at least 2).
        z_replicates: Readings of the indication per point (at least 2).
        slope: True slope, non-zero.
        intercept: True intercept.
        mean_true: Mean of the true reference values.
        variance_true: Variance of the true reference values, positive.
        variance_x: True variance of a reference reading, positive.
        variance_z: True variance of an indication reading, positive.
        prior: The declared prior.
        replications: Number of simulated data sets (at least 20).
        iterations: Sweeps kept per data set (at least 10).
        burn_in: Discarded sweeps per data set.
        level: Credible level.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The study with the binomial Monte Carlo standard errors.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-051], [EQ-MEAS-CAL-050].

    """
    pts = _count(n, "n", 5)
    mx = _count(x_replicates, "x_replicates", 2)
    mz = _count(z_replicates, "z_replicates", 2)
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    mu = require_finite_real(mean_true, name="mean_true")
    s = require_finite_real(variance_true, name="variance_true")
    vx = require_finite_real(variance_x, name="variance_x")
    vz = require_finite_real(variance_z, name="variance_z")
    if a == 0.0 or s <= 0.0 or vx <= 0.0 or vz <= 0.0:
        raise ValueError("slope must be non-zero; the variances positive")
    reps = _count(replications, "replications", 20)
    lv = _level(level)
    stream = resolve_stream(seed)
    rng = stream.child("eiv-replicate-data").generator()
    sd_true, sd_x, sd_z = math.sqrt(s), math.sqrt(vx), math.sqrt(vz)
    covered = cov_x = cov_z = 0
    lengths: list[float] = []
    ess: list[float] = []
    for rep in range(reps):
        xi = [rng.gauss(mu, sd_true) for _ in range(pts)]
        xs = [[v + sd_x * rng.gauss(0.0, 1.0) for _ in range(mx)] for v in xi]
        zs = [[a * v + b + sd_z * rng.gauss(0.0, 1.0) for _ in range(mz)] for v in xi]
        post = bayesian_eiv_line_replicates(
            xs,
            zs,
            prior,
            iterations=iterations,
            burn_in=burn_in,
            level=lv,
            seed=stream.child("eiv-replicate-chain", rep),
        )
        sl = post.summary("slope")
        covered += int(sl.lower <= a <= sl.upper)
        lengths.append(sl.upper - sl.lower)
        ess.append(sl.ess)
        sx = post.summary("variance_x")
        cov_x += int(sx.lower <= vx <= sx.upper)
        sz = post.summary("variance_z")
        cov_z += int(sz.lower <= vz <= sz.upper)
    p_hat, p_x, p_z = covered / reps, cov_x / reps, cov_z / reps
    return EivReplicateCoverageStudy(
        reps,
        covered,
        p_hat,
        math.sqrt(p_hat * (1.0 - p_hat) / reps),
        p_x,
        math.sqrt(p_x * (1.0 - p_x) / reps),
        p_z,
        math.sqrt(p_z * (1.0 - p_z) / reps),
        lv,
        (p_hat - lv) / math.sqrt(lv * (1.0 - lv) / reps),
        math.fsum(lengths) / reps,
        math.fsum(ess) / reps,
        prior,
        stream.seed,
    )


# ------------------------------------------- uncertain and shared references


@_equation("EQ-MEAS-CAL-052")
def _nonnegative(u: Sequence[float] | float, n: int, name: str) -> tuple[float, ...]:
    """Expand and validate non-negative standard uncertainties.

    Args:
        u: A non-negative scalar or one value per point.
        n: Number of points.
        name: Name used in error messages.

    Returns:
        The values as a tuple.

    Raises:
        ValueError: If a value is negative or not finite or the length is wrong.

    References:
        [EQ-MEAS-CAL-052]. No mathematical equation is evaluated.

    """
    if isinstance(u, int | float):
        vals = (require_finite_real(u, name=name),) * n
    else:
        vals = tuple(require_finite_real(v, name=name) for v in u)
    if len(vals) != n:
        raise ValueError(f"{name} must be a scalar or have one value per point")
    if any(v < 0.0 for v in vals):
        raise ValueError(f"{name} must be non-negative")
    return vals


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
@_scientific_method(
    "uncertis.uncertain_reference_log_likelihood",
    operation="measurement.calibration.line_log_likelihood",
)
def uncertain_reference_log_likelihood(
    x: Sequence[float],
    z: Sequence[float],
    u_z: Sequence[float] | float,
    u_ref: Sequence[float] | float,
    slope: float,
    intercept: float,
    shared_uncertainty: float = 0.0,
) -> float:
    """Return the log-likelihood of a line with uncertain references.

    The indications are normal with mean ``a + b x_i`` and covariance
    ``diag(uz_i^2 + b^2 r_i^2) + b^2 s^2 1 1'`` [EQ-MEAS-CAL-052],
    [EQ-MEAS-CAL-053]. The value is evaluated by the Sherman-Morrison
    identity, ``|Sigma| = |D| (1 + c S)`` and ``r' Sigma^-1 r = r' D^-1 r - c
    (1' D^-1 r)^2 / (1 + c S)`` with ``D`` the diagonal part, ``c = b^2 s^2``
    and ``S = 1' D^-1 1``.

    Args:
        x: Stated reference values.
        z: Indications.
        u_z: Standard uncertainty of an indication (positive, scalar or per
            point).
        u_ref: Standard uncertainty of a reference value (non-negative,
            scalar or per point).
        slope: Slope ``b``.
        intercept: Intercept ``a``.
        shared_uncertainty: Standard uncertainty ``s`` of the single
            reference value shared by all points (non-negative).

    Returns:
        The log-likelihood including the constant ``-(n / 2) ln(2 pi)``.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    xs, zs = _line_data(x, z)
    n = len(xs)
    uz = _uncertainties(u_z, n)
    ur = _nonnegative(u_ref, n, "u_ref")
    s = require_finite_real(shared_uncertainty, name="shared_uncertainty")
    if s < 0.0:
        raise ValueError("shared_uncertainty must be non-negative")
    b = require_finite_real(slope, name="slope")
    a = require_finite_real(intercept, name="intercept")
    return _full_log_likelihood(xs, zs, uz, ur, s, a, b)


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
def _full_log_likelihood(
    xs: Sequence[float],
    zs: Sequence[float],
    uz: Sequence[float],
    ur: Sequence[float],
    s: float,
    a: float,
    b: float,
) -> float:
    """Return the log-likelihood for validated inputs.

    Args:
        xs: Stated reference values.
        zs: Indications.
        uz: Standard uncertainties of the indications.
        ur: Standard uncertainties of the references.
        s: Standard uncertainty of the shared reference.
        a: Intercept.
        b: Slope.

    Returns:
        The log-likelihood.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    var = [u * u + b * b * r * r for u, r in zip(uz, ur, strict=True)]
    res = [q - a - b * p for p, q in zip(xs, zs, strict=True)]
    c = b * b * s * s
    big_s = math.fsum(1.0 / v for v in var)
    t = math.fsum(r / v for r, v in zip(res, var, strict=True))
    quad = math.fsum(r * r / v for r, v in zip(res, var, strict=True))
    quad -= c * t * t / (1.0 + c * big_s)
    logdet = math.fsum(math.log(v) for v in var) + math.log1p(c * big_s)
    return -0.5 * (len(xs) * math.log(2.0 * math.pi) + logdet + quad)


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
def _profile(
    xs: Sequence[float],
    zs: Sequence[float],
    uz: Sequence[float],
    ur: Sequence[float],
    s: float,
    b: float,
    restricted: bool,
) -> tuple[float, float]:
    """Return the profile criterion in the slope and the profiled intercept.

    Args:
        xs: Stated reference values.
        zs: Indications.
        uz: Standard uncertainties of the indications.
        ur: Standard uncertainties of the references.
        s: Standard uncertainty of the shared reference.
        b: Slope.
        restricted: Whether the intercept is integrated out (flat prior)
            instead of profiled.

    Returns:
        ``(criterion, intercept)``. The criterion is the log-likelihood at
        the generalised-least-squares intercept (``-(1/2) ln(1 + c S)``
        included), or, restricted, ``-(1/2) sum ln v_i - (1/2) ln S - (1/2)
        RSS`` where the shared term has cancelled.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    var = [u * u + b * b * r * r for u, r in zip(uz, ur, strict=True)]
    w = [1.0 / v for v in var]
    sw = math.fsum(w)
    a = math.fsum(wi * (q - b * p) for wi, p, q in zip(w, xs, zs, strict=True)) / sw
    rss = math.fsum(
        wi * (q - a - b * p) ** 2 for wi, p, q in zip(w, xs, zs, strict=True)
    )
    base = -0.5 * math.fsum(math.log(v) for v in var) - 0.5 * rss
    if restricted:
        return base - 0.5 * math.log(sw) - 0.5 * (len(xs) - 1) * math.log(
            2.0 * math.pi
        ), a
    c = b * b * s * s
    return base - 0.5 * math.log1p(c * sw) - 0.5 * len(xs) * math.log(2.0 * math.pi), a


@dataclass(frozen=True)
class UncertainReferenceFit:
    """A straight line fitted with uncertain and shared reference values.

    Args:
        slope: Estimated slope.
        intercept: Estimated intercept.
        covariance: Covariance of ``(slope, intercept)``: the inverse of the
            observed information of the full log-likelihood at the estimate
            (the closed-form weighted-line covariance at zero reference
            uncertainty).
        log_likelihood: Full log-likelihood at the estimate.
        restricted: Whether the slope maximises the criterion with the
            intercept integrated out.
        shared_uncertainty: Standard uncertainty of the shared reference.
        slope_baseline: Slope of the weighted line that ignores the reference
            uncertainty.
        intercept_baseline: Its intercept.
        covariance_baseline: Its known-variance covariance.
        closed_form: Whether the weighted-line closed form was used (zero
            reference uncertainty, no shared term that matters).
        n: Number of points.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """

    slope: float
    intercept: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    log_likelihood: float
    restricted: bool
    shared_uncertainty: float
    slope_baseline: float
    intercept_baseline: float
    covariance_baseline: tuple[tuple[float, float], tuple[float, float]]
    closed_form: bool
    n: int

    @property
    @_equation("EQ-MEAS-CAL-052")
    def u_slope(self) -> float:
        """Return the standard uncertainty of the slope.

        References:
            [EQ-MEAS-CAL-052]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance[0][0])

    @property
    @_equation("EQ-MEAS-CAL-053")
    def u_intercept(self) -> float:
        """Return the standard uncertainty of the intercept.

        References:
            [EQ-MEAS-CAL-053]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance[1][1])

    @property
    @_equation("EQ-MEAS-CAL-052")
    def u_slope_baseline(self) -> float:
        """Return the slope uncertainty of the baseline that ignores references.

        References:
            [EQ-MEAS-CAL-052]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance_baseline[0][0])

    @property
    @_equation("EQ-MEAS-CAL-053")
    def u_intercept_baseline(self) -> float:
        """Return the intercept uncertainty of the baseline.

        References:
            [EQ-MEAS-CAL-053]. No mathematical equation is evaluated.

        """
        return math.sqrt(self.covariance_baseline[1][1])


@_equation("EQ-MEAS-CAL-052")
def _maximise_slope(
    xs: Sequence[float],
    zs: Sequence[float],
    uz: Sequence[float],
    ur: Sequence[float],
    s: float,
    restricted: bool,
    b0: float,
    se0: float,
) -> float:
    """Return the slope that maximises the profile criterion.

    Args:
        xs: Stated reference values.
        zs: Indications.
        uz: Standard uncertainties of the indications.
        ur: Standard uncertainties of the references.
        s: Standard uncertainty of the shared reference.
        restricted: Whether the restricted criterion is used.
        b0: Slope of the weighted line without reference uncertainty.
        se0: Its standard error.

    Returns:
        The maximiser: a scan of 401 slopes over ``b0 +- 2 max(|b0|, 5 se0)``
        followed by golden-section search inside the best cell.

    Raises:
        ValueError: If the maximum is at the edge of the scan.

    References:
        [EQ-MEAS-CAL-052].

    """
    scale = max(abs(b0), 5.0 * se0)
    grid = [b0 + scale * (-2.0 + 4.0 * i / 400.0) for i in range(401)]
    crit = [_profile(xs, zs, uz, ur, s, b, restricted)[0] for b in grid]
    best = max(range(len(grid)), key=lambda i: crit[i])
    if best in (0, len(grid) - 1):
        raise ValueError("the criterion has no maximum inside the search range")
    lo, hi = grid[best - 1], grid[best + 1]
    inv = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv * (hi - lo)
    d = lo + inv * (hi - lo)
    fc = _profile(xs, zs, uz, ur, s, c, restricted)[0]
    fd = _profile(xs, zs, uz, ur, s, d, restricted)[0]
    for _ in range(200):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - inv * (hi - lo)
            fc = _profile(xs, zs, uz, ur, s, c, restricted)[0]
        else:
            lo, c, fc = c, d, fd
            d = lo + inv * (hi - lo)
            fd = _profile(xs, zs, uz, ur, s, d, restricted)[0]
        if hi - lo <= 1e-15 * max(abs(lo), abs(hi), 1e-300):
            break
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
def _observed_covariance(
    xs: Sequence[float],
    zs: Sequence[float],
    uz: Sequence[float],
    ur: Sequence[float],
    s: float,
    a: float,
    b: float,
    se_a: float,
    se_b: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the inverse observed information of the full log-likelihood.

    Args:
        xs: Stated reference values.
        zs: Indications.
        uz: Standard uncertainties of the indications.
        ur: Standard uncertainties of the references.
        s: Standard uncertainty of the shared reference.
        a: Intercept.
        b: Slope.
        se_a: Scale of the intercept (step size).
        se_b: Scale of the slope (step size).

    Returns:
        The covariance of ``(slope, intercept)`` from central second
        differences with steps ``1e-3`` of the scales.

    Raises:
        ValueError: If the observed information is not positive definite.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    hb = 1e-3 * max(abs(b), se_b)
    ha = 1e-3 * max(abs(a), se_a)

    def ll(intercept: float, slope: float) -> float:
        """Return the full log-likelihood at ``(intercept, slope)``.

        Args:
            intercept: Intercept.
            slope: Slope.

        Returns:
            The log-likelihood.

        References:
            [EQ-MEAS-CAL-052].

        """
        return _full_log_likelihood(xs, zs, uz, ur, s, intercept, slope)

    f0 = ll(a, b)
    hbb = (ll(a, b + hb) - 2.0 * f0 + ll(a, b - hb)) / hb**2
    haa = (ll(a + ha, b) - 2.0 * f0 + ll(a - ha, b)) / ha**2
    hab = (
        ll(a + ha, b + hb)
        - ll(a + ha, b - hb)
        - ll(a - ha, b + hb)
        + ll(a - ha, b - hb)
    ) / (4.0 * ha * hb)
    i_bb, i_aa, i_ab = -hbb, -haa, -hab
    det = i_bb * i_aa - i_ab * i_ab
    if not (i_bb > 0.0 and i_aa > 0.0 and det > 0.0):
        raise ValueError("the observed information is not positive definite")
    return ((i_aa / det, -i_ab / det), (-i_ab / det, i_bb / det))


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
@_equation("EQ-MEAS-CAL-054")
@_scientific_method(
    "uncertis.uncertain_reference_line",
    operation="measurement.calibration.errors_in_variables_line",
)
def uncertain_reference_line(
    x: Sequence[float],
    z: Sequence[float],
    u_z: Sequence[float] | float,
    u_ref: Sequence[float] | float = 0.0,
    *,
    shared_uncertainty: float = 0.0,
    restricted: bool = False,
) -> UncertainReferenceFit:
    """Fit ``z = a + b X`` when the reference values are uncertain.

    The reference values are known as ``x_i`` with standard uncertainty
    ``r_i``, ``X_i = x_i + delta_i`` with independent ``delta_i ~ N(0,
    r_i^2)``, and one reference value shared by all points adds a common
    ``delta_0 ~ N(0, s^2)``. Marginally the indications are normal with mean
    ``a + b x_i`` and covariance ``diag(uz_i^2 + b^2 r_i^2) + b^2 s^2 1 1'``
    [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053]: the reference uncertainty enters
    through ``b^2``, so the weights depend on the slope. The slope maximises
    the likelihood profiled over the intercept (a scan and a golden-section
    search); with ``restricted=True`` the intercept is integrated out under a
    flat prior, which makes the estimate of ``(a, b)`` independent of ``s``
    exactly, and the shared term adds ``b^2 s^2`` to the variance of the
    intercept. The covariance is the inverse observed information of the full
    log-likelihood. With every ``r_i = 0`` and ``s = 0`` the fit is the
    weighted line for the weights ``1 / uz_i^2`` (closed form, equal to
    :func:`uncertis.measurement.york_line` with zero reference uncertainty,
    [EQ-MEAS-CAL-054]).

    Args:
        x: Stated reference values (at least three, not all equal).
        z: Indications.
        u_z: Standard uncertainty of an indication (positive, scalar or per
            point).
        u_ref: Standard uncertainty of a reference value (non-negative,
            scalar or per point).
        shared_uncertainty: Standard uncertainty ``s`` of the shared
            reference value (non-negative).
        restricted: Integrate the intercept out instead of profiling it.

    Returns:
        The fit, with the weighted line that ignores the reference
        uncertainty beside it.

    Raises:
        ValueError: If an input is invalid, the criterion has no maximum in
            the search range or the observed information is not positive
            definite.

    References:
        [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053], [EQ-MEAS-CAL-054].

    """
    xs, zs = _line_data(x, z)
    n = len(xs)
    uz = _uncertainties(u_z, n)
    ur = _nonnegative(u_ref, n, "u_ref")
    s = require_finite_real(shared_uncertainty, name="shared_uncertainty")
    if s < 0.0:
        raise ValueError("shared_uncertainty must be non-negative")
    w0 = [1.0 / (u * u) for u in uz]
    b0, a0, _rss, _sw, sxx, _xb = _weighted_line(xs, zs, w0)
    cov0 = _line_covariance(w0, xs, zs)
    closed = all(r == 0.0 for r in ur) and (s == 0.0 or restricted)
    if closed:
        # With no independent reference uncertainty the criterion in b is the
        # weighted-line criterion; the shared term only adds b^2 s^2 to the
        # variance of the intercept.
        c = b0 * b0 * s * s
        cov = (cov0[0], (cov0[1][0], cov0[1][1] + c))
        ll = _full_log_likelihood(xs, zs, uz, ur, s, a0, b0)
        return UncertainReferenceFit(
            b0, a0, cov, ll, restricted, s, b0, a0, cov0, True, n
        )
    b = _maximise_slope(xs, zs, uz, ur, s, restricted, b0, 1.0 / math.sqrt(sxx))
    a = _profile(xs, zs, uz, ur, s, b, restricted)[1]
    cov = _observed_covariance(
        xs, zs, uz, ur, s, a, b, math.sqrt(cov0[1][1]), math.sqrt(cov0[0][0])
    )
    ll = _full_log_likelihood(xs, zs, uz, ur, s, a, b)
    return UncertainReferenceFit(b, a, cov, ll, restricted, s, b0, a0, cov0, False, n)


@dataclass(frozen=True)
class UncertainReferenceStudy:
    """Bias and coverage of the line with uncertain references, simulated.

    Args:
        replications: Number of simulated data sets used.
        failed: Data sets whose fit failed (excluded).
        bias_slope: Mean of ``slope_hat - slope``.
        bias_slope_mcse: Standard error of that mean.
        bias_slope_baseline: The same for the weighted line that ignores the
            reference uncertainty.
        coverage_slope: Share of Wald intervals of the slope that contain the
            true slope.
        coverage_slope_mcse: Binomial standard error of that share.
        coverage_slope_baseline: The share for the baseline intervals.
        coverage_slope_baseline_mcse: Its binomial standard error.
        coverage_intercept: Share of Wald intervals of the intercept that
            contain the true intercept.
        coverage_intercept_mcse: Binomial standard error of that share.
        coverage_intercept_baseline: The share for the baseline.
        coverage_intercept_baseline_mcse: Its binomial standard error.
        nominal: Nominal level.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-054].

    """

    replications: int
    failed: int
    bias_slope: float
    bias_slope_mcse: float
    bias_slope_baseline: float
    coverage_slope: float
    coverage_slope_mcse: float
    coverage_slope_baseline: float
    coverage_slope_baseline_mcse: float
    coverage_intercept: float
    coverage_intercept_mcse: float
    coverage_intercept_baseline: float
    coverage_intercept_baseline_mcse: float
    nominal: float
    seed: int


@_equation("EQ-MEAS-CAL-054")
def _share(count: int, total: int) -> tuple[float, float]:
    """Return a share and its binomial standard error.

    Args:
        count: Number of successes.
        total: Number of trials.

    Returns:
        ``(p, sqrt(p (1 - p) / total))``.

    References:
        [EQ-MEAS-CAL-054].

    """
    p = count / total
    return p, math.sqrt(p * (1.0 - p) / total)


@_equation("EQ-MEAS-CAL-052")
@_equation("EQ-MEAS-CAL-053")
@_equation("EQ-MEAS-CAL-054")
@_scientific_method(
    "uncertis.uncertain_reference_study",
    operation="measurement.calibration.line_coverage_study",
)
def uncertain_reference_study(
    x: Sequence[float],
    *,
    slope: float,
    intercept: float,
    u_z: float,
    u_ref: float,
    shared_uncertainty: float = 0.0,
    replications: int = 500,
    restricted: bool = False,
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> UncertainReferenceStudy:
    """Simulate bias and coverage of the line with uncertain references.

    Each replication draws ``delta_i ~ N(0, u_ref^2)`` and the shared
    ``delta_0 ~ N(0, s^2)``, sets ``z_i = intercept + slope (x_i + delta_i +
    delta_0) + u_z e_i``, fits :func:`uncertain_reference_line` and the
    weighted line that ignores the reference uncertainty, and records whether
    the Wald intervals contain the true slope and the true intercept
    [EQ-MEAS-CAL-054]. The Wald interval of the fit is the estimate plus and
    minus the normal quantile times the standard uncertainty. Every share is
    reported with its binomial Monte Carlo standard error.

    Args:
        x: Stated reference values (fixed design).
        slope: True slope, non-zero.
        intercept: True intercept.
        u_z: Standard uncertainty of an indication, positive.
        u_ref: Standard uncertainty of every reference value, non-negative.
        shared_uncertainty: Standard uncertainty of the shared reference.
        replications: Number of simulated data sets (at least 20).
        restricted: Passed to the fit.
        level: Nominal level of the Wald intervals.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid or fewer than ten fits succeed.

    References:
        [EQ-MEAS-CAL-054], [EQ-MEAS-CAL-052], [EQ-MEAS-CAL-053].

    """
    xs = tuple(require_finite_real(v, name="x") for v in x)
    if len(xs) < 3:
        raise ValueError("at least three points are needed")
    a = require_finite_real(intercept, name="intercept")
    b = require_finite_real(slope, name="slope")
    uz = require_finite_real(u_z, name="u_z")
    ur = require_finite_real(u_ref, name="u_ref")
    s = require_finite_real(shared_uncertainty, name="shared_uncertainty")
    if b == 0.0 or uz <= 0.0 or ur < 0.0 or s < 0.0:
        raise ValueError("slope non-zero, u_z positive, uncertainties non-negative")
    reps = _count(replications, "replications", 20)
    lv = _level(level)
    zq = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    stream = resolve_stream(seed)
    rng = stream.child("uncertain-reference-data").generator()
    est: list[float] = []
    base: list[float] = []
    cov_b = cov_b0 = cov_a = cov_a0 = failed = 0
    for _ in range(reps):
        d0 = s * rng.gauss(0.0, 1.0)
        zs = [
            a + b * (p + ur * rng.gauss(0.0, 1.0) + d0) + uz * rng.gauss(0.0, 1.0)
            for p in xs
        ]
        try:
            fit = uncertain_reference_line(
                xs, zs, uz, ur, shared_uncertainty=s, restricted=restricted
            )
        except ValueError:
            failed += 1
            continue
        est.append(fit.slope - b)
        base.append(fit.slope_baseline - b)
        cov_b += int(abs(fit.slope - b) <= zq * fit.u_slope)
        cov_b0 += int(abs(fit.slope_baseline - b) <= zq * fit.u_slope_baseline)
        cov_a += int(abs(fit.intercept - a) <= zq * fit.u_intercept)
        cov_a0 += int(abs(fit.intercept_baseline - a) <= zq * fit.u_intercept_baseline)
    used = len(est)
    if used < 10:
        raise ValueError("fewer than ten data sets could be fitted")
    mean_e, sd_e = _mean_sd(est)
    mean_0 = math.fsum(base) / used
    p_b, m_b = _share(cov_b, used)
    p_b0, m_b0 = _share(cov_b0, used)
    p_a, m_a = _share(cov_a, used)
    p_a0, m_a0 = _share(cov_a0, used)
    return UncertainReferenceStudy(
        used,
        failed,
        mean_e,
        sd_e / math.sqrt(used),
        mean_0,
        p_b,
        m_b,
        p_b0,
        m_b0,
        p_a,
        m_a,
        p_a0,
        m_a0,
        lv,
        stream.seed,
    )


@dataclass(frozen=True)
class SharedReferenceConsensus:
    """Consensus of laboratories compared with one shared reference value.

    Args:
        fit: The consensus fit with the independent reference uncertainties
            added to the stated ones (exactly
            :func:`~uncertis.measurement.consensus_with_reference_uncertainty`).
        shared_uncertainty: Standard uncertainty ``s`` of the reference value
            all laboratories share.
        u_mu: Standard uncertainty of the consensus value including the
            shared reference, ``sqrt(fit.u_mu^2 + s^2)``.

    References:
        [EQ-MEAS-CAL-053].

    """

    fit: ConsensusFit
    shared_uncertainty: float
    u_mu: float

    @property
    @_equation("EQ-MEAS-CAL-053")
    def mu(self) -> float:
        """Return the consensus value (unchanged by the shared reference).

        References:
            [EQ-MEAS-CAL-053]. No mathematical equation is evaluated.

        """
        return self.fit.mu

    @property
    @_equation("EQ-MEAS-CAL-053")
    def tau2(self) -> float:
        """Return the between-laboratory variance (unchanged by it).

        References:
            [EQ-MEAS-CAL-053]. No mathematical equation is evaluated.

        """
        return self.fit.tau2

    @_equation("EQ-MEAS-CAL-053")
    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Return the normal interval of the consensus value.

        Args:
            level: Coverage probability in ``(0, 1)``.

        Returns:
            ``mu +- z_((1 + level) / 2) u_mu``.

        References:
            [EQ-MEAS-CAL-053].

        """
        zq = NormalDist().inv_cdf(0.5 + 0.5 * _level(level))
        return self.fit.mu - zq * self.u_mu, self.fit.mu + zq * self.u_mu


@_equation("EQ-MEAS-CAL-041")
@_equation("EQ-MEAS-CAL-053")
@_equation("EQ-MEAS-CAL-054")
@_scientific_method(
    "uncertis.consensus_with_shared_reference",
    operation="measurement.calibration.consensus_value",
)
def consensus_with_shared_reference(
    x: Sequence[float],
    u: Sequence[float],
    reference_uncertainty: float | Sequence[float] = 0.0,
    *,
    shared_uncertainty: float = 0.0,
    method: str = "DL",
) -> SharedReferenceConsensus:
    """Fit the consensus model with a reference value shared by all laboratories.

    The results are differences from the stated reference value, which has
    one common error ``delta_0 ~ N(0, s^2)``: the covariance of the results
    is ``diag(u_i^2 + r_i^2 + tau^2) + s^2 1 1'`` [EQ-MEAS-CAL-053]. By the
    Sherman-Morrison identity ``1' Sigma^-1 = 1' D^-1 / (1 + s^2 S)`` is
    proportional to the weights of the diagonal model, so the generalised
    least-squares consensus value is the one without the shared term and its
    variance is ``1 / S + s^2``. The restricted likelihood and the moment
    estimators are invariant to a constant added to every result, so the
    estimate of ``tau^2`` does not change either. The maximum-likelihood
    estimator of ``tau^2`` does depend on the shared term and is refused.
    At ``s = 0`` the fit is
    :func:`~uncertis.measurement.consensus_with_reference_uncertainty`
    field for field [EQ-MEAS-CAL-054].

    Args:
        x: Reported values (differences from the reference).
        u: Stated standard uncertainties.
        reference_uncertainty: Independent reference uncertainty, one number
            or one per laboratory.
        shared_uncertainty: Standard uncertainty of the shared reference
            (non-negative).
        method: ``"DL"``, ``"PM"``, ``"REML"`` or ``"FE"``.

    Returns:
        The consensus with its total standard uncertainty.

    Raises:
        ValueError: If an input is invalid or the method is ``"ML"`` or
            unknown.

    References:
        [EQ-MEAS-CAL-053], [EQ-MEAS-CAL-054], [EQ-MEAS-CAL-041].

    """
    s = require_finite_real(shared_uncertainty, name="shared_uncertainty")
    if s < 0.0:
        raise ValueError("shared_uncertainty must be non-negative")
    if method not in ("DL", "PM", "REML", "FE"):
        raise ValueError(
            "method must be 'DL', 'PM', 'REML' or 'FE'; the maximum-likelihood "
            "estimate of tau^2 depends on the shared term"
        )
    fit = consensus_with_reference_uncertainty(
        x,
        u,
        reference_uncertainty,
        method=method,  # type: ignore[arg-type]
    )
    return SharedReferenceConsensus(fit, s, math.sqrt(fit.u_mu**2 + s * s))


@dataclass(frozen=True)
class SharedReferenceStudy:
    """Bias and coverage of the consensus with a shared reference, simulated.

    Args:
        replications: Number of simulated sets.
        bias_mu: Mean of ``mu_hat - mu``.
        bias_mu_mcse: Standard error of that mean.
        bias_tau2: Mean of the untruncated estimate of ``tau^2`` minus the
            true value.
        bias_tau2_mcse: Standard error of that mean.
        coverage: Share of normal intervals that use the total uncertainty
            (including the shared reference) and contain the true ``mu``.
        coverage_mcse: Binomial standard error.
        coverage_ignoring: The share when the shared reference is ignored.
        coverage_ignoring_mcse: Its binomial standard error.
        nominal: Nominal level.
        seed: Seed of the root stream.

    References:
        [EQ-MEAS-CAL-054].

    """

    replications: int
    bias_mu: float
    bias_mu_mcse: float
    bias_tau2: float
    bias_tau2_mcse: float
    coverage: float
    coverage_mcse: float
    coverage_ignoring: float
    coverage_ignoring_mcse: float
    nominal: float
    seed: int


@_equation("EQ-MEAS-CAL-053")
@_equation("EQ-MEAS-CAL-054")
@_scientific_method(
    "uncertis.shared_reference_study",
    operation="measurement.calibration.consensus_coverage_study",
)
def shared_reference_study(
    u: Sequence[float],
    *,
    mu: float,
    tau: float,
    shared_uncertainty: float,
    reference_uncertainty: float = 0.0,
    replications: int = 1000,
    method: str = "DL",
    level: float = 0.95,
    seed: int | RandomStream | None = None,
) -> SharedReferenceStudy:
    """Simulate bias and coverage of the consensus with a shared reference.

    Each replication draws the shared error ``delta_0 ~ N(0, s^2)`` and, for
    laboratory ``i``, ``x_i = mu + delta_0 + lambda_i + e_i`` with ``lambda_i
    ~ N(0, tau^2)``, ``e_i ~ N(0, u_i^2)`` and an independent reference error
    ``N(0, r^2)`` [EQ-MEAS-CAL-054]. It fits
    :func:`consensus_with_shared_reference` and records whether the normal
    interval of the total uncertainty and the interval that ignores the
    shared reference contain ``mu``, and the bias of ``mu`` and of the
    untruncated ``tau^2``, each with its Monte Carlo standard error.

    Args:
        u: Stated standard uncertainties of the laboratories.
        mu: True consensus value.
        tau: True between-laboratory standard deviation, non-negative.
        shared_uncertainty: Standard uncertainty of the shared reference.
        reference_uncertainty: Independent reference uncertainty, one number.
        replications: Number of simulated sets (at least 20).
        method: Estimator, see :func:`consensus_with_shared_reference`.
        level: Nominal level.
        seed: Seed or stream; ``None`` draws OS entropy.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-054], [EQ-MEAS-CAL-053].

    """
    us = tuple(require_finite_real(v, name="u") for v in u)
    if len(us) < 3 or any(v <= 0.0 for v in us):
        raise ValueError("at least three positive uncertainties are needed")
    m = require_finite_real(mu, name="mu")
    t = require_finite_real(tau, name="tau")
    s = require_finite_real(shared_uncertainty, name="shared_uncertainty")
    r = require_finite_real(reference_uncertainty, name="reference_uncertainty")
    if t < 0.0 or s < 0.0 or r < 0.0:
        raise ValueError("tau and the uncertainties must be non-negative")
    reps = _count(replications, "replications", 20)
    lv = _level(level)
    zq = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    stream = resolve_stream(seed)
    rng = stream.child("shared-reference-data").generator()
    bias_mu: list[float] = []
    bias_t2: list[float] = []
    cov = cov0 = 0
    eff = effective_uncertainties(us, r)
    for _ in range(reps):
        d0 = s * rng.gauss(0.0, 1.0)
        xs = [m + d0 + t * rng.gauss(0.0, 1.0) + e * rng.gauss(0.0, 1.0) for e in eff]
        res = consensus_with_shared_reference(
            xs, us, r, shared_uncertainty=s, method=method
        )
        bias_mu.append(res.mu - m)
        bias_t2.append(res.fit.tau2_unconstrained - t * t)
        cov += int(abs(res.mu - m) <= zq * res.u_mu)
        cov0 += int(abs(res.mu - m) <= zq * res.fit.u_mu)
    mean_m, sd_m = _mean_sd(bias_mu)
    mean_t, sd_t = _mean_sd(bias_t2)
    p, mp = _share(cov, reps)
    p0, mp0 = _share(cov0, reps)
    return SharedReferenceStudy(
        reps,
        mean_m,
        sd_m / math.sqrt(reps),
        mean_t,
        sd_t / math.sqrt(reps),
        p,
        mp,
        p0,
        mp0,
        lv,
        stream.seed,
    )
