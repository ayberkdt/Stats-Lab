"""Held-out reference levels: checking a calibration on a level it did not see.

A calibration that reproduces its own data proves little. One reference
level is kept out of the fit; its indication is inverted through the fitted
line and the prediction is compared with the known reference value, scaled
by the combined standard uncertainty of the two [EQ-MEAS-HOLD-001]. The
acceptance limit is the user's; none is assumed.

References:
    [REF-JCGM-100-2008], [REF-JCGM-200-2012, entry 2.39].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.calibration.calibration import (
    InversePrediction,
    StraightLineFit,
)
from uncertis.measurement.data.records import IndicationRecord, IndicationTable


@dataclass(frozen=True)
class HoldoutSplit:
    """Records split into a calibration set and a held-out level.

    Args:
        calibration: Complete records used for the fit.
        holdout: Complete records at the held-out reference value.
        holdout_reference: The held-out reference value.
        excluded: Records left out because they are missing or flagged.

    References:
        [REF-JCGM-200-2012, entry 2.39]. No mathematical equation is
        evaluated.

    """

    calibration: tuple[IndicationRecord, ...]
    holdout: tuple[IndicationRecord, ...]
    holdout_reference: float
    excluded: tuple[IndicationRecord, ...]


@_source("REF-JCGM-200-2012", where="entry 2.39", relation="background")
def split_holdout(table: IndicationTable, holdout_reference: float) -> HoldoutSplit:
    """Separate the records at one reference value from the rest.

    Args:
        table: Imported indications.
        holdout_reference: Reference value to hold out; it must occur in the
            complete records, and at least two other distinct reference
            values must remain.

    Returns:
        The split; missing or flagged records are reported, not used.

    Raises:
        ValueError: If the held-out value is absent or too few levels remain.

    References:
        [REF-JCGM-200-2012, entry 2.39]. No mathematical equation is
        evaluated.

    """
    ref = require_finite_real(holdout_reference, name="holdout_reference")
    usable = table.complete()
    holdout = tuple(r for r in usable if r.reference == ref)
    calibration = tuple(r for r in usable if r.reference != ref)
    if not holdout:
        raise ValueError(f"no complete record at reference value {ref!r}")
    if len({r.reference for r in calibration}) < 2:
        raise ValueError("at least two other reference values must remain for the fit")
    return HoldoutSplit(calibration, holdout, ref, table.excluded())


@dataclass(frozen=True)
class HoldoutCheck:
    """Comparison of an inverse prediction with a held-out reference value.

    Args:
        reference: Known reference value of the held-out level.
        u_reference: Standard uncertainty of that reference value.
        indication: Mean indication observed at the held-out level.
        prediction: Inverse prediction of the reference value.
        normalized_error: ``(x_hat - x_ref) / sqrt(u(x_hat)^2 + u_ref^2)``.
        limit: Acceptance limit on ``|normalized_error|``.
        passed: Whether ``|normalized_error| <= limit``.

    References:
        [EQ-MEAS-HOLD-001], [REF-JCGM-100-2008].

    """

    reference: float
    u_reference: float
    indication: float
    prediction: InversePrediction
    normalized_error: float
    limit: float
    passed: bool


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-HOLD-001")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2",
    review="pending",
    relation="background",
    note=(
        "The guide's calibration example does not establish the "
        "held-out-validation procedure implemented here."
    ),
)
@_scientific_method(
    "uncertis.holdout_check", operation="measurement.calibration.held_out_validation"
)
def holdout_check(
    fit: StraightLineFit,
    indications: Sequence[float],
    reference: float,
    *,
    u_indication: float,
    limit: float,
    u_reference: float = 0.0,
) -> HoldoutCheck:
    """Invert the mean held-out indication and compare it with the reference.

    The mean of ``n`` held-out indications has standard uncertainty
    ``u_indication / sqrt(n)``; the fitted coefficients enter through
    their covariance [EQ-MEAS-CAL-004].

    Args:
        fit: Calibration line with a covariance.
        indications: Indications observed at the held-out level.
        reference: Known reference value of that level.
        u_indication: Standard uncertainty of one indication.
        limit: Positive acceptance limit on the absolute normalized error.
        u_reference: Standard uncertainty of the reference value.

    Returns:
        The check.

    Raises:
        ValueError: If the fit has no covariance, no indication is given or
            the limit is not positive.

    References:
        [EQ-MEAS-HOLD-001], [EQ-MEAS-CAL-004], [REF-JCGM-100-2008].

    """
    if fit.covariance is None:
        raise ValueError("the fit gives no covariance; use ols_line or york_line")
    values = [require_finite_real(v, name="indication") for v in indications]
    if not values:
        raise ValueError("at least one held-out indication is required")
    lim = require_finite_real(limit, name="limit")
    if lim <= 0.0:
        raise ValueError("limit must be positive")
    uz = require_finite_real(u_indication, name="u_indication")
    ur = require_finite_real(u_reference, name="u_reference")
    if uz < 0.0 or ur < 0.0:
        raise ValueError("uncertainties must be non-negative")
    ref = require_finite_real(reference, name="reference")
    mean = math.fsum(values) / len(values)
    pred = fit.inverse_prediction(mean, uz / math.sqrt(len(values)))
    scale = math.hypot(pred.u_first_order, ur)
    if scale == 0.0:
        raise ValueError("the combined uncertainty is zero; the check is undefined")
    error = (pred.x - ref) / scale
    return HoldoutCheck(ref, ur, mean, pred, error, lim, abs(error) <= lim)
