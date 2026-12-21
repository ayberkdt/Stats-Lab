"""Reference law for a variance component on the boundary and dark uncertainty.

The dark uncertainty ``tau`` of a set of laboratory results is the standard
deviation of an extra between-laboratory effect, ``x_i ~ N(mu, u_i^2 +
tau^2)``. The null hypothesis of no dark uncertainty, ``tau^2 = 0``, lies on
the boundary of the parameter space, so the likelihood-ratio statistic
``LR = 2 (max over tau^2 >= 0 of l - l(tau^2 = 0))`` does not follow the
ordinary chi-square law on one degree of freedom. Its limit law is the
mixture ``(1/2) chi^2_0 + (1/2) chi^2_1`` (a point mass at zero and a
half-weight chi-square variable), derived here from the sign of a standard
normal score [EQ-MEAS-CAL-040]: ``P(LR >= t) = (1/2) P(chi^2_1 >= t)`` for
``t > 0``, so the 95 % critical value is the 90 % quantile of ``chi^2_1``,
2.7055, not the 95 % quantile 3.8415 [EQ-MEAS-CAL-040].

The statistic of the consensus model of
:mod:`uncertis.measurement.quality_control.interlaboratory` is
:func:`dark_uncertainty_lr_test`; the likelihood-ratio statistic that
:func:`uncertis.measurement.dark_uncertainty_fit` reports for a calibration line is
given its reference law by :func:`line_dark_uncertainty_p_value`. A seeded simulation of
the null distribution, :func:`boundary_lr_null_study`, checks the law: the share of
replications above the critical value is compared with the nominal level with its Monte
Carlo standard error.

When the laboratories are compared with reference values that are themselves
uncertain, the standard uncertainty of the reference is added to the
variance of each laboratory, ``u_i^2 + r_i^2``, and the dark variance is what
remains beyond both [EQ-MEAS-CAL-041]. With zero reference uncertainty the
result is the existing fit.

References:
    [REF-PAULE-MANDEL-1982], [REF-DERSIMONIAN-LAIRD-1986].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration_bayes import DarkUncertaintyFit
from uncertis.measurement.comparison.meta_heterogeneity import tau2_boundary_lr
from uncertis.measurement.quality_control.interlaboratory import (
    ConsensusFit,
    Method,
    consensus_value,
)
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "BoundaryNullStudy",
    "DarkUncertaintyTest",
    "boundary_lr_critical_value",
    "boundary_lr_null_study",
    "boundary_lr_p_value",
    "consensus_with_reference_uncertainty",
    "dark_uncertainty_lr_test",
    "effective_uncertainties",
    "line_dark_uncertainty_p_value",
]


# --------------------------------------------------------------- the law


@_equation("EQ-MEAS-CAL-040")
@_scientific_method(
    "uncertis.boundary_lr_p_value",
    operation="stats.inference.boundary_likelihood_ratio_p_value",
)
def boundary_lr_p_value(statistic: float) -> float:
    """Return ``P(T >= t)`` for ``T ~ (1/2) chi^2_0 + (1/2) chi^2_1``.

    Args:
        statistic: Observed likelihood-ratio statistic.

    Returns:
        One for ``statistic <= 0`` (the point mass at zero), otherwise
        ``(1/2) P(chi^2_1 >= statistic)``.

    Raises:
        ValueError: If ``statistic`` is not finite.

    Equation:
        [EQ-MEAS-CAL-040].

    References:
        Derived here: the limit law of the likelihood-ratio statistic when
        the tested variance sits on the boundary (see [EQ-MEAS-CAL-040]).

    """
    t = require_finite_real(statistic, name="statistic")
    if t <= 0.0:
        return 1.0
    return 0.5 * float(ChiSquare(1).sf(t))


@_equation("EQ-MEAS-CAL-040")
@_scientific_method(
    "uncertis.boundary_lr_critical_value",
    operation="stats.inference.boundary_likelihood_ratio_critical_value",
)
def boundary_lr_critical_value(level: float = 0.05) -> float:
    """Return the upper critical value of the boundary mixture law.

    Args:
        level: Size of the test, in ``(0, 1/2)``.

    Returns:
        The ``1 - 2 level`` quantile of ``chi^2_1``, so that
        ``P(T >= c) = level``.

    Raises:
        ValueError: If ``level`` is not in ``(0, 1/2)``.

    Equation:
        [EQ-MEAS-CAL-040].

    References:
        Derived here (see [EQ-MEAS-CAL-040]).

    """
    a = require_finite_real(level, name="level")
    if not 0.0 < a < 0.5:
        raise ValueError("level must lie in (0, 1/2)")
    return float(ChiSquare(1).quantile(1.0 - 2.0 * a))


# ------------------------------------------------------- consensus test


@_equation("EQ-MEAS-CAL-041")
@_scientific_method(
    "uncertis.effective_uncertainties",
    operation="measurement.calibration.reference_adjusted_uncertainties",
)
def effective_uncertainties(
    u: Sequence[float], reference_uncertainty: float | Sequence[float] = 0.0
) -> tuple[float, ...]:
    """Add the reference uncertainty to the variance of every laboratory.

    Args:
        u: Stated standard uncertainties of the laboratories, positive.
        reference_uncertainty: Standard uncertainty ``r`` of the reference
            value each result is compared with: one non-negative number for
            all laboratories or one per laboratory. The references are
            taken as independent of one another.

    Returns:
        ``sqrt(u_i^2 + r_i^2)``; exactly ``u_i`` where ``r_i = 0``.

    Raises:
        ValueError: If an uncertainty is invalid or the lengths differ.

    Equation:
        [EQ-MEAS-CAL-041].

    References:
        Derived here: the difference of a result and an independent
        reference has the sum of the variances ([EQ-MEAS-CAL-041]).

    """
    us = [require_finite_real(a, name="u") for a in u]
    if any(not a > 0.0 for a in us):
        raise ValueError("stated standard uncertainties must be positive")
    if isinstance(reference_uncertainty, int | float):
        rs = [require_finite_real(reference_uncertainty, name="reference")] * len(us)
    else:
        rs = [require_finite_real(a, name="reference") for a in reference_uncertainty]
    if len(rs) != len(us):
        raise ValueError("one reference uncertainty per laboratory is required")
    if any(a < 0.0 for a in rs):
        raise ValueError("reference uncertainties must be non-negative")
    return tuple(
        a if r == 0.0 else math.sqrt(a * a + r * r) for a, r in zip(us, rs, strict=True)
    )


@_equation("EQ-MEAS-CAL-041")
@_scientific_method(
    "uncertis.consensus_with_reference_uncertainty",
    operation="measurement.comparison.consensus_value",
)
def consensus_with_reference_uncertainty(
    x: Sequence[float],
    u: Sequence[float],
    reference_uncertainty: float | Sequence[float] = 0.0,
    *,
    method: Method = "DL",
) -> ConsensusFit:
    """Fit the consensus model with uncertain reference values.

    The results are fitted by :func:`uncertis.measurement.consensus_value`
    with the effective uncertainties ``sqrt(u_i^2 + r_i^2)``; the dark
    variance ``tau^2`` of the fit is what the results show beyond the stated
    and the reference uncertainty. The ``u`` of the returned fit holds the
    effective uncertainties. At zero reference uncertainty the fit is the
    existing one, field for field.

    Args:
        x: Reported values (or differences from the references).
        u: Stated standard uncertainties.
        reference_uncertainty: Standard uncertainty of the reference values.
        method: Estimator of ``tau^2``.

    Returns:
        The :class:`~uncertis.measurement.ConsensusFit`.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-CAL-041].

    References:
        Derived here ([EQ-MEAS-CAL-041]); the fit is
        :func:`uncertis.measurement.consensus_value`.

    """
    return consensus_value(
        x, effective_uncertainties(u, reference_uncertainty), method=method
    )


@dataclass(frozen=True)
class DarkUncertaintyTest:
    """Likelihood-ratio test of no dark uncertainty in a consensus model.

    Attributes:
        k: Number of laboratories.
        statistic: ``LR = 2 (l(tau_ML^2) - l(0))``.
        p_value: Upper tail of the boundary law ``(1/2) chi^2_0 + (1/2)
            chi^2_1`` at ``LR``.
        p_value_chi2_1: Upper tail of ``chi^2_1`` at ``LR``, exactly twice
            ``p_value`` for ``LR > 0``; shown so that the conservative
            reading is visible, not as the test.
        level: Size of the test.
        critical_value: ``c`` with ``P(T >= c) = level``.
        reject: ``statistic >= critical_value``.
        restricted: Whether the restricted likelihood was used.
        tau2: (Restricted) maximum-likelihood dark variance.
        tau: ``sqrt(tau2)``, the dark uncertainty.
        mean: Pooled value at ``tau2``.
        at_boundary: Whether ``tau2 = 0`` (then ``LR = 0``).
        effective_u: Uncertainties used, with the reference uncertainty.
        notes: Remarks that belong next to the result.

    References:
        [EQ-MEAS-CAL-040], [EQ-MEAS-CAL-041].

    """

    k: int
    statistic: float
    p_value: float
    p_value_chi2_1: float
    level: float
    critical_value: float
    reject: bool
    restricted: bool
    tau2: float
    tau: float
    mean: float
    at_boundary: bool
    effective_u: tuple[float, ...]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-CAL-040")
def _lr_statistic(
    x: Sequence[float], v: Sequence[float], restricted: bool
) -> tuple[float, float]:
    """Return ``(LR, tau^2)`` for effects and variances.

    Args:
        x: Reported values.
        v: Total variances ``u^2 (+ r^2)``.
        restricted: Whether the restricted likelihood is used.

    Returns:
        The likelihood-ratio statistic of ``tau^2 = 0`` and the (restricted)
        maximum-likelihood estimate.

    References:
        [EQ-MEAS-CAL-040].

    """
    return tau2_boundary_lr(x, v, restricted=restricted)


@_equation("EQ-MEAS-CAL-040")
@_equation("EQ-MEAS-CAL-041")
@_scientific_method(
    "uncertis.dark_uncertainty_lr_test",
    operation="measurement.calibration.dark_uncertainty_test",
)
def dark_uncertainty_lr_test(
    x: Sequence[float],
    u: Sequence[float],
    *,
    reference_uncertainty: float | Sequence[float] = 0.0,
    level: float = 0.05,
    restricted: bool = True,
) -> DarkUncertaintyTest:
    """Test the absence of dark uncertainty by the boundary likelihood ratio.

    The statistic is twice the gain in the normal log-likelihood of
    ``x_i ~ N(mu, u_i^2 + r_i^2 + tau^2)`` from freeing ``tau^2 >= 0``; its
    reference law under ``tau^2 = 0`` is ``(1/2) chi^2_0 + (1/2) chi^2_1``
    [EQ-MEAS-CAL-040]. The test is asymptotic in the number of laboratories;
    :func:`boundary_lr_null_study` shows how close it is for a given set of
    stated uncertainties.

    Args:
        x: Reported values (at least two).
        u: Stated standard uncertainties, positive.
        reference_uncertainty: Standard uncertainty of the reference values,
            added to the variance of each laboratory [EQ-MEAS-CAL-041].
        level: Size of the test, in ``(0, 1/2)``.
        restricted: Use the restricted likelihood (default) or the ordinary
            one. The restricted statistic is much closer to its limit law
            at a moderate number of laboratories (see the null study).

    Returns:
        The test with its p-value and the dark uncertainty.

    Raises:
        ValueError: If the inputs are invalid or ``level`` is not in
            ``(0, 1/2)``.

    Equation:
        [EQ-MEAS-CAL-040], [EQ-MEAS-CAL-041].

    References:
        Derived here ([EQ-MEAS-CAL-040]); the model is that of
        :func:`uncertis.measurement.consensus_value`.

    """
    xs = [require_finite_real(a, name="x") for a in x]
    if len(xs) != len(u):
        raise ValueError("one standard uncertainty per result is required")
    if len(xs) < 2:
        raise ValueError("a consensus needs at least two results")
    eff = effective_uncertainties(u, reference_uncertainty)
    v = [a * a for a in eff]
    crit = boundary_lr_critical_value(level)
    stat, tau2 = _lr_statistic(xs, v, restricted)
    w = [1.0 / (a + tau2) for a in v]
    mean = math.fsum(a * b for a, b in zip(w, xs, strict=True)) / math.fsum(w)
    notes: list[str] = []
    if len(xs) < 10:
        notes.append("fewer than ten laboratories: the boundary law is asymptotic")
    if tau2 == 0.0:
        notes.append("tau^2 estimate at zero: no dark uncertainty is indicated")
    return DarkUncertaintyTest(
        k=len(xs),
        statistic=stat,
        p_value=boundary_lr_p_value(stat),
        p_value_chi2_1=1.0 if stat <= 0.0 else float(ChiSquare(1).sf(stat)),
        level=level,
        critical_value=crit,
        reject=stat >= crit,
        restricted=restricted,
        tau2=tau2,
        tau=math.sqrt(tau2),
        mean=mean,
        at_boundary=tau2 == 0.0,
        effective_u=eff,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-CAL-040")
@_scientific_method(
    "uncertis.line_dark_uncertainty_p_value",
    operation="measurement.calibration.dark_uncertainty_test",
)
def line_dark_uncertainty_p_value(fit: DarkUncertaintyFit) -> float:
    """Return the boundary p-value of the dark-uncertainty fit of a line.

    :func:`uncertis.measurement.dark_uncertainty_fit` reports
    ``lr_statistic`` without a reference law; the dark variance of a line
    has the same boundary structure (one variance component, the slope and
    intercept orthogonal to it in the information), so the law of
    [EQ-MEAS-CAL-040] applies, for the restricted criterion too.

    Args:
        fit: The fit with its likelihood-ratio statistic.

    Returns:
        ``P(T >= fit.lr_statistic)`` under ``(1/2) chi^2_0 + (1/2) chi^2_1``.

    Equation:
        [EQ-MEAS-CAL-040].

    References:
        Derived here ([EQ-MEAS-CAL-040]).

    """
    return boundary_lr_p_value(max(0.0, fit.lr_statistic))


# ------------------------------------------------------- null simulation


@dataclass(frozen=True)
class BoundaryNullStudy:
    """Seeded simulation of the null distribution of the statistic.

    Attributes:
        replications: Number of simulated sets of results.
        level: Nominal size.
        restricted: Whether the restricted likelihood was used.
        critical_value: Critical value of the boundary law.
        share_above: Share of replications with ``LR >= critical_value``.
        share_above_se: Binomial Monte Carlo standard error of that share
            at the nominal level, ``sqrt(level (1 - level) / replications)``.
        share_above_chi2_1: Share above the ordinary ``chi^2_1`` critical
            value of the same level (``3.8415`` for 5 %), for comparison.
        share_zero: Share of replications with ``LR = 0``.
        share_zero_se: Binomial standard error of that share at ``1/2``.
        seed: Integer seed of the stream.

    References:
        [EQ-MEAS-CAL-040].

    """

    replications: int
    level: float
    restricted: bool
    critical_value: float
    share_above: float
    share_above_se: float
    share_above_chi2_1: float
    share_zero: float
    share_zero_se: float
    seed: int


@_equation("EQ-MEAS-CAL-040")
@_scientific_method(
    "uncertis.boundary_lr_null_study",
    operation="measurement.calibration.dark_uncertainty_null_study",
)
def boundary_lr_null_study(
    u: Sequence[float],
    *,
    replications: int = 4000,
    level: float = 0.05,
    restricted: bool = True,
    seed: int | RandomStream | None = 0,
) -> BoundaryNullStudy:
    """Simulate the null distribution of the likelihood-ratio statistic.

    Results ``x_i ~ N(0, u_i^2)`` are drawn (the null hypothesis, with the
    mean immaterial) and the statistic of
    :func:`dark_uncertainty_lr_test` is computed for each set.

    Args:
        u: Stated standard uncertainties of the laboratories.
        replications: Number of simulated sets, at least 100.
        level: Nominal size, in ``(0, 1/2)``.
        restricted: Whether the restricted likelihood is used.
        seed: Integer seed or stream.

    Returns:
        The shares above the critical values and at zero, each with the
        standard error it should be compared with.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-CAL-040].

    References:
        Derived here ([EQ-MEAS-CAL-040]); the check is by simulation.

    """
    us = effective_uncertainties(u)
    if len(us) < 2:
        raise ValueError("at least two laboratories are required")
    if replications < 100:
        raise ValueError("replications must be at least 100")
    crit = boundary_lr_critical_value(level)
    crit_naive = float(ChiSquare(1).quantile(1.0 - level))
    stream = resolve_stream(seed)
    rng = stream.generator()
    v = [a * a for a in us]
    above = naive = zero = 0
    for _ in range(replications):
        x = [rng.gauss(0.0, a) for a in us]
        stat = _lr_statistic(x, v, restricted)[0]
        above += stat >= crit
        naive += stat >= crit_naive
        zero += stat == 0.0
    n = float(replications)
    return BoundaryNullStudy(
        replications=replications,
        level=level,
        restricted=restricted,
        critical_value=crit,
        share_above=above / n,
        share_above_se=math.sqrt(level * (1.0 - level) / n),
        share_above_chi2_1=naive / n,
        share_zero=zero / n,
        share_zero_se=math.sqrt(0.25 / n),
        seed=stream.integer_seed(),
    )
