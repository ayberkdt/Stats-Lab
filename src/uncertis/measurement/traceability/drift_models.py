"""Recalibration intervals from a fitted drift and held-out validation.

:func:`~uncertis.measurement.fit_linear_drift` estimates the drift of an
instrument from an inspection history in which some entries are only known
to be out of tolerance [EQ-MEAS-TRC-005]. This module connects that fit to
the planning of the recalibration interval:

- :func:`fitted_drift_risks` gives the out-of-tolerance probability at each
  of a list of times from the fitted line and its covariance: the predictive
  law at ``t`` is ``N(a + b t, sigma^2 + Var(a + b t))`` with
  ``Var(a + b t) = C_aa + 2 t C_ab + t^2 C_bb``, so the cross term between
  the initial bias and the drift rate is kept [EQ-MEAS-TRC-006];
- :func:`recalibration_interval_from_fit` applies the longest-interval rule
  of :func:`~uncertis.measurement.recalibration_interval` to those risks:
  the longest candidate whose risk is within the limit, never beyond the
  mandated maximum, always for a person to review [EQ-MEAS-TRC-006];
- :func:`holdout_drift_check` fits the early part of a history and compares
  the later inspections with the prediction: a standardized residual for
  each exact entry and the predicted probability of each interval entry
  [EQ-MEAS-TRC-007].

Assumptions:
    Linear drift with one normal error scale, taken between adjustments; the
    covariance is the asymptotic one of the maximum-likelihood fit and is
    unreliable for short histories. The predictive deviation includes the
    error scale ``sigma`` of the inspections, which is the scatter of an
    as-found reading and not only of the true bias.

Common pitfalls:
    - A fit that did not converge, or whose covariance is not available, is
      refused when the covariance is requested; no plug-in risk is returned
      in its place.
    - Dropping the parameter uncertainty (``parameter_uncertainty=False``)
      gives the plug-in risk, which is lower whenever the mean deviation is
      inside the tolerance; both are reported so that the difference is
      visible.
    - A recommended interval is a policy input for review, not an expiry
      date; the held-out check imposes no pass or fail threshold.

References:
    [REF-ILAC-G24-2022], [REF-KLEIN-MOESCHBERGER-2003],
    [EQ-MEAS-TRC-002], [EQ-MEAS-TRC-003], [EQ-MEAS-TRC-005],
    [EQ-MEAS-TRC-006], [EQ-MEAS-TRC-007].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.traceability._shared import (
    two_sided_exceedance as _two_sided_exceedance,
)
from uncertis.measurement.traceability.multi_parent_chains import (
    DriftObservation,
    LinearDriftFit,
    fit_linear_drift,
)
from uncertis.measurement.traceability.traceability import IntervalRecommendation

__all__ = [
    "FittedIntervalRecommendation",
    "HoldoutDriftCheck",
    "fitted_drift_risks",
    "holdout_drift_check",
    "recalibration_interval_from_fit",
]


@_equation("EQ-MEAS-TRC-005")
@_equation("EQ-MEAS-TRC-006")
def _check_fit(fit: LinearDriftFit, *, need_covariance: bool) -> None:
    """Refuse a fit that cannot support a risk statement.

    Args:
        fit: The fitted drift.
        need_covariance: Whether the covariance must be available.

    Raises:
        ValueError: If the fit did not converge, or the covariance is
            required and missing.

    References:
        [EQ-MEAS-TRC-005], [EQ-MEAS-TRC-006]. No mathematical equation is
        evaluated.

    """
    if not fit.converged:
        raise ValueError("the drift fit did not converge")
    if need_covariance and fit.covariance is None:
        raise ValueError(
            "the fit has no covariance (the history does not identify the "
            "drift); use parameter_uncertainty=False for the plug-in risk"
        )


@_equation("EQ-MEAS-TRC-006")
def _risk(
    fit: LinearDriftFit, t: float, tolerance: float, parameter_uncertainty: bool
) -> float:
    """Return the predictive out-of-tolerance probability at one time.

    Args:
        fit: A converged fit with a covariance when it is used.
        t: Non-negative time since adjustment.
        tolerance: Positive tolerance.
        parameter_uncertainty: Add ``Var(a + b t)`` to ``sigma^2``.

    Returns:
        ``P(|a + b t + eps| > tolerance)`` under the predictive law.

    References:
        [EQ-MEAS-TRC-006].

    """
    sd = fit.predictive_sd(t, parameter_uncertainty=parameter_uncertainty)
    return _two_sided_exceedance(fit.intercept + fit.slope * t, sd, tolerance)


@_equation("EQ-MEAS-TRC-006")
def _check_times(times: Sequence[float]) -> tuple[float, ...]:
    """Validate non-negative times.

    Args:
        times: Candidate times since adjustment.

    Returns:
        The times as floats.

    Raises:
        ValueError: If a time is negative or non-finite.

    References:
        [EQ-MEAS-TRC-006]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(t, name="time") for t in times)
    if any(t < 0.0 for t in out):
        raise ValueError("times must be non-negative")
    return out


@_equation("EQ-MEAS-TRC-006")
def _check_tolerance(tolerance: float) -> float:
    """Validate a positive tolerance.

    Args:
        tolerance: Candidate tolerance.

    Returns:
        The tolerance as a float.

    Raises:
        ValueError: If it is not positive.

    References:
        [EQ-MEAS-TRC-006]. No mathematical equation is evaluated.

    """
    value = require_finite_real(tolerance, name="tolerance")
    if value <= 0.0:
        raise ValueError("tolerance must be positive")
    return value


@_equation("EQ-MEAS-TRC-002")
@_equation("EQ-MEAS-TRC-005")
@_equation("EQ-MEAS-TRC-006")
@_scientific_method(
    "uncertis.fitted_drift_risks", operation="measurement.traceability.drift_risk"
)
def fitted_drift_risks(
    fit: LinearDriftFit,
    tolerance: float,
    times: Sequence[float],
    *,
    parameter_uncertainty: bool = True,
) -> tuple[float, ...]:
    """Return the out-of-tolerance probability of a fitted drift over time.

    The predictive deviation at ``t`` is normal with mean ``a + b t`` and
    variance ``sigma^2 + C_aa + 2 t C_ab + t^2 C_bb`` (delta method, the
    covariance of the maximum-likelihood fit), and the risk is
    ``P(|dev| > tolerance)`` [EQ-MEAS-TRC-006].

    Args:
        fit: A converged fit of :func:`fit_linear_drift`.
        tolerance: Positive tolerance limit.
        times: Non-negative times since the last adjustment.
        parameter_uncertainty: Include the covariance of the parameters;
            ``False`` gives the plug-in risk with ``sigma`` only.

    Returns:
        One probability per time.

    Raises:
        ValueError: If the fit did not converge, the covariance is needed
            and missing, the tolerance is not positive or a time is
            negative.

    References:
        [EQ-MEAS-TRC-006], [EQ-MEAS-TRC-005], [EQ-MEAS-TRC-002].

    """
    _check_fit(fit, need_covariance=parameter_uncertainty)
    limit = _check_tolerance(tolerance)
    grid = _check_times(times)
    return tuple(_risk(fit, t, limit, parameter_uncertainty) for t in grid)


@dataclass(frozen=True)
class FittedIntervalRecommendation:
    """Recalibration interval from a fitted drift, for a person to review.

    Attributes:
        recommendation: The interval, its risk, the limit, the policy
            maximum, what limited it, the candidates within the maximum and
            their risks (with the parameter uncertainty when it was used).
        tolerance: Tolerance limit used.
        parameter_uncertainty: Whether the covariance entered the risks.
        plug_in_risks: Risk of each candidate with ``sigma`` only, for
            comparison.
        slope: Fitted drift rate.
        slope_standard_error: Its asymptotic standard error, or ``None``.
        warnings: Plain-language limits of the recommendation.

    References:
        [EQ-MEAS-TRC-006], [REF-ILAC-G24-2022].

    """

    recommendation: IntervalRecommendation
    tolerance: float
    parameter_uncertainty: bool
    plug_in_risks: tuple[float, ...]
    slope: float
    slope_standard_error: float | None
    warnings: tuple[str, ...]


@_equation("EQ-MEAS-TRC-005")
def _warnings(fit: LinearDriftFit) -> tuple[str, ...]:
    """Return the identifiability warnings of a fit.

    Args:
        fit: The fit.

    Returns:
        Warnings for a missing covariance and for a drift rate that is not
        distinguishable from zero at one standard error.

    References:
        [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

    """
    out: list[str] = []
    se = fit.slope_standard_error
    if fit.covariance is None:
        out.append("no covariance: the history does not identify the drift")
    elif se is not None and se >= abs(fit.slope):
        out.append("the drift rate is within one standard error of zero")
    return tuple(out)


@_equation("EQ-MEAS-TRC-003")
@_equation("EQ-MEAS-TRC-006")
@_source("REF-ILAC-G24-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.recalibration_interval_from_fit",
    operation="measurement.traceability.recalibration_interval",
)
def recalibration_interval_from_fit(
    fit: LinearDriftFit,
    *,
    tolerance: float,
    risk_limit: float,
    candidates: Sequence[float],
    policy_maximum: float,
    parameter_uncertainty: bool = True,
) -> FittedIntervalRecommendation:
    """Return the longest candidate interval within a risk limit, from a fit.

    The candidates are scanned in increasing order with the risks of
    :func:`fitted_drift_risks`; the scan stops at the first candidate over
    the limit, so a later candidate is not chosen across a violation, and
    candidates beyond ``policy_maximum`` are excluded [EQ-MEAS-TRC-006],
    [EQ-MEAS-TRC-003]. The interval is never extended beyond the maximum and
    is a recommendation for a person to review.

    Args:
        fit: A converged fit of :func:`fit_linear_drift`.
        tolerance: Positive tolerance limit on the absolute deviation.
        risk_limit: Largest acceptable out-of-tolerance probability, in
            ``(0, 1)``.
        candidates: Positive candidate intervals.
        policy_maximum: Mandated maximum interval, positive.
        parameter_uncertainty: Use the covariance of the fit; ``False``
            gives the plug-in risk.

    Returns:
        The recommendation, the plug-in risks and the warnings.

    Raises:
        ValueError: If the fit did not converge, the covariance is needed
            and missing, or the limit, the maximum, the tolerance or a
            candidate is invalid.

    References:
        [EQ-MEAS-TRC-006], [EQ-MEAS-TRC-003], [REF-ILAC-G24-2022].

    """
    _check_fit(fit, need_covariance=parameter_uncertainty)
    limit = _check_tolerance(tolerance)
    if not 0.0 < require_finite_real(risk_limit, name="risk_limit") < 1.0:
        raise ValueError("risk_limit must lie in (0, 1)")
    if require_finite_real(policy_maximum, name="policy_maximum") <= 0.0:
        raise ValueError("policy_maximum must be positive")
    grid = sorted({require_finite_real(c, name="candidate") for c in candidates})
    if not grid or grid[0] <= 0.0:
        raise ValueError("candidates must be positive and non-empty")
    eligible = [c for c in grid if c <= policy_maximum]
    risks = tuple(_risk(fit, c, limit, parameter_uncertainty) for c in eligible)
    plug = tuple(_risk(fit, c, limit, False) for c in eligible)
    best: int | None = None
    exceeded = False
    for i, r in enumerate(risks):
        if r > risk_limit:
            exceeded = True
            break
        best = i
    if exceeded:
        limited = "risk"
    elif len(eligible) < len(grid):
        limited = "policy_maximum"
    else:
        limited = "grid"
    recommendation = IntervalRecommendation(
        None if best is None else eligible[best],
        None if best is None else risks[best],
        risk_limit,
        policy_maximum,
        limited,
        tuple(eligible),
        risks,
    )
    return FittedIntervalRecommendation(
        recommendation,
        limit,
        parameter_uncertainty,
        plug,
        fit.slope,
        fit.slope_standard_error,
        _warnings(fit),
    )


@dataclass(frozen=True)
class HoldoutDriftCheck:
    """Predictions of a drift fitted to early inspections against later ones.

    Attributes:
        fit: The fit to the training entries.
        cutoff_time: Entries with ``time <= cutoff_time`` were used for the
            fit, the others were held out.
        n_train: Number of training entries.
        n_heldout: Number of held-out entries.
        exact_residuals: ``(time, z)`` for each exact held-out entry, with
            ``z = (dev - a - b t) / sd_pred(t)``.
        mean_z: Mean of the ``z`` values, ``None`` without exact entries;
            near zero when the drift is predicted without bias.
        rms_z: Root mean square of the ``z`` values, ``None`` without exact
            entries; near one when the predictive spread is right.
        interval_probabilities: ``(time, probability)`` for each interval
            held-out entry: the predictive probability of the observed
            interval, which is small when the entry is surprising.
        warnings: Identifiability warnings of the training fit.

    References:
        [EQ-MEAS-TRC-007].

    """

    fit: LinearDriftFit
    cutoff_time: float
    n_train: int
    n_heldout: int
    exact_residuals: tuple[tuple[float, float], ...]
    mean_z: float | None
    rms_z: float | None
    interval_probabilities: tuple[tuple[float, float], ...]
    warnings: tuple[str, ...]


@_equation("EQ-MEAS-TRC-007")
def _normal_cdf(z: float) -> float:
    """Return the standard normal distribution function.

    Args:
        z: Argument, infinite values allowed.

    Returns:
        ``Phi(z)`` through ``erfc``.

    References:
        [EQ-MEAS-TRC-007].

    """
    if z == math.inf:
        return 1.0
    if z == -math.inf:
        return 0.0
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


@_equation("EQ-MEAS-TRC-005")
@_equation("EQ-MEAS-TRC-007")
@_scientific_method(
    "uncertis.holdout_drift_check",
    operation="measurement.traceability.drift_validation",
)
def holdout_drift_check(
    observations: Sequence[DriftObservation],
    *,
    cutoff_time: float,
    parameter_uncertainty: bool = True,
) -> HoldoutDriftCheck:
    """Validate a drift fit on inspections later than the data it used.

    The entries up to ``cutoff_time`` are fitted by
    :func:`fit_linear_drift`; each later exact entry gives the standardized
    residual ``z = (dev - a - b t) / sd_pred(t)`` with the predictive
    standard deviation of [EQ-MEAS-TRC-005], and each later interval entry
    gives the predictive probability ``Phi(z_hi) - Phi(z_lo)`` of its
    interval [EQ-MEAS-TRC-007]. The values are summaries to be read, and
    no threshold decides a pass or a fail.

    Args:
        observations: The whole history, in any order.
        cutoff_time: Entries with time up to this value train the fit.
        parameter_uncertainty: Include the covariance in the predictive
            spread.

    Returns:
        The fit, the residuals, their summaries and the warnings.

    Raises:
        ValueError: If the training part is too short to be fitted, the
            fit did not converge or lacks a required covariance, or there
            is nothing held out.

    References:
        [EQ-MEAS-TRC-007], [EQ-MEAS-TRC-005].

    """
    cut = require_finite_real(cutoff_time, name="cutoff_time")
    train = [o for o in observations if o.time <= cut]
    held = [o for o in observations if o.time > cut]
    if not held:
        raise ValueError("no entry lies after the cutoff time")
    fit = fit_linear_drift(train)
    _check_fit(fit, need_covariance=parameter_uncertainty)
    residuals: list[tuple[float, float]] = []
    probabilities: list[tuple[float, float]] = []
    for o in held:
        sd = fit.predictive_sd(o.time, parameter_uncertainty=parameter_uncertainty)
        centre = fit.intercept + fit.slope * o.time
        if o.censored:
            hi = _normal_cdf((o.upper - centre) / sd)
            lo = _normal_cdf((o.lower - centre) / sd)
            probabilities.append((o.time, hi - lo))
        else:
            residuals.append((o.time, (o.lower - centre) / sd))
    zs = [z for _, z in residuals]
    mean_z = math.fsum(zs) / len(zs) if zs else None
    rms_z = math.sqrt(math.fsum(z * z for z in zs) / len(zs)) if zs else None
    return HoldoutDriftCheck(
        fit,
        cut,
        len(train),
        len(held),
        tuple(residuals),
        mean_z,
        rms_z,
        tuple(probabilities),
        _warnings(fit),
    )
