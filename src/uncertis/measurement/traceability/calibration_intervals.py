"""Calibration-interval review rules of ILAC-G24:2007 / OIML D 10:2007.

The guide lists five methods of reviewing a calibration interval (its
section 3). Only the ones whose text states a decision rule are implemented;
the others are named in :data:`OIML_D10_METHODS` with the reason.

- Method 1, "staircase" (automatic adjustment): at each routine calibration
  the next interval is extended when the as-found error is within, for
  example, 80 % of the maximum permissible error, and reduced when it is
  outside that error [EQ-MEAS-TRC-009]. :func:`staircase_step` applies it
  once and :func:`staircase_history` replays it over a sequence of
  calibrations.
- Method 3, "in-use" time: the same rule with the interval stated in hours
  of use; the instrument is returned when its elapsed-time indicator reaches
  the specified value [EQ-MEAS-TRC-010]. :func:`usage_status` applies it.
- Method 4, "black box" or in-service checking: an instrument found outside
  the maximum permissible error by a frequent check is returned for a full
  calibration [EQ-MEAS-TRC-010]. :func:`check_trigger` applies it.

Method 2 (control chart) and Method 5 (other statistical approaches) are
described in the text only as principles (plot results against time, compute
dispersion and drift, "the optimum interval may be calculated"; statistical
analysis of groups) and no formula is given, so none is implemented here. A
drift-based interval is available from
:func:`~uncertis.measurement.recalibration_interval` and
:func:`~uncertis.measurement.recalibration_interval_from_fit`, which are not
taken from this guide. The guide names cost as a factor but gives no cost
rule, so no cost-based plan is implemented.

Assumptions:
    The deviation is the as-found error of the instrument at the calibration
    and the tolerance is its maximum permissible error, both in the same
    unit. The guide does not say how the uncertainty of the calibration
    enters the comparison; it is not used here. Only the 2007 English text
    was read; the 2022 edition of ILAC-G24 was not.

Common pitfalls:
    - The guide says "extended" and "reduced" without a factor, and does not
      say what happens between 80 % and 100 % of the error; the factors are
      required arguments and an error in that band keeps the interval, which
      is a reading of the text and not a quotation of it.
    - The guide warns that taking an interval to extremes is inappropriate,
      so a minimum and a maximum interval are required arguments and the
      result is clipped to them.
    - A result is a recommendation for a person to review, not an expiry
      date.

References:
    [REF-ILAC-G24-OIML-D10-2007], [EQ-MEAS-TRC-009], [EQ-MEAS-TRC-010].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real

__all__ = [
    "OIML_D10_METHODS",
    "CheckTrigger",
    "IntervalAction",
    "StaircaseStep",
    "UsageStatus",
    "check_trigger",
    "staircase_history",
    "staircase_step",
    "usage_status",
]

#: The five methods of section 3 of ILAC-G24:2007 / OIML D 10:2007 and what
#: this module does with each: ``(name, implemented, note)``.
OIML_D10_METHODS: Final[dict[int, tuple[str, bool, str]]] = {
    1: (
        "automatic adjustment or staircase (calendar-time)",
        True,
        "staircase_step, staircase_history",
    ),
    2: (
        "control chart (calendar-time)",
        False,
        "the text gives the principle and no formula; see "
        "recalibration_interval_from_fit for a drift-based interval that is "
        "not taken from the guide",
    ),
    3: ('"in-use" time', True, "staircase_step on hours of use; usage_status"),
    4: (
        'in-service checking or "black-box" testing',
        True,
        "check_trigger",
    ),
    5: (
        "other statistical approaches",
        False,
        "the text names software and groups of instruments and gives no rule",
    ),
}


class IntervalAction(StrEnum):
    """What a staircase step does to the interval.

    References:
        [EQ-MEAS-TRC-009]. No mathematical equation is evaluated.

    """

    EXTEND = "extend"
    KEEP = "keep"
    SHORTEN = "shorten"


@dataclass(frozen=True)
class StaircaseStep:
    """One application of the staircase rule.

    Attributes:
        deviation: The as-found error.
        tolerance: The maximum permissible error.
        ratio: ``|deviation| / tolerance``.
        action: Extend, keep or shorten.
        interval_before: The interval that ended at this calibration.
        interval_after: The recommended next interval, after clipping.
        clipped: Whether the minimum or maximum changed the result.
        requires_review: Always ``True``; no interval is applied
            automatically.

    References:
        [EQ-MEAS-TRC-009], [REF-ILAC-G24-OIML-D10-2007].

    """

    deviation: float
    tolerance: float
    ratio: float
    action: IntervalAction
    interval_before: float
    interval_after: float
    clipped: bool
    requires_review: bool = True


@_equation("EQ-MEAS-TRC-009")
def _positive(value: float, name: str) -> float:
    """Return a finite positive real.

    Args:
        value: Value to check.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not finite and positive.

    References:
        [EQ-MEAS-TRC-009]. No mathematical equation is evaluated.

    """
    number = require_finite_real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


@_equation("EQ-MEAS-TRC-009")
def _check_rule(
    extend_factor: float,
    shorten_factor: float,
    minimum: float,
    maximum: float,
    extend_threshold: float,
) -> tuple[float, float, float, float, float]:
    """Validate the parameters of the staircase rule.

    Args:
        extend_factor: Multiplier on an extension, above 1.
        shorten_factor: Multiplier on a reduction, in ``(0, 1)``.
        minimum: Shortest interval allowed.
        maximum: Longest interval allowed.
        extend_threshold: Fraction of the tolerance, in ``(0, 1]``.

    Returns:
        The five values as floats.

    Raises:
        ValueError: If a value is outside its range or ``minimum`` exceeds
            ``maximum``.

    References:
        [EQ-MEAS-TRC-009]. No mathematical equation is evaluated.

    """
    up = require_finite_real(extend_factor, name="extend_factor")
    down = require_finite_real(shorten_factor, name="shorten_factor")
    lo = _positive(minimum, "minimum")
    hi = _positive(maximum, "maximum")
    cut = require_finite_real(extend_threshold, name="extend_threshold")
    if up <= 1.0:
        raise ValueError("extend_factor must exceed 1")
    if not 0.0 < down < 1.0:
        raise ValueError("shorten_factor must lie in (0, 1)")
    if lo > hi:
        raise ValueError("minimum must not exceed maximum")
    if not 0.0 < cut <= 1.0:
        raise ValueError("extend_threshold must lie in (0, 1]")
    return up, down, lo, hi, cut


@_equation("EQ-MEAS-TRC-009")
@_source(
    "REF-ILAC-G24-OIML-D10-2007",
    where="Section 3, Method 1",
    relation="background",
)
@_scientific_method(
    "uncertis.staircase_step",
    operation="measurement.traceability.calibration_interval_review",
)
def staircase_step(
    deviation: float,
    tolerance: float,
    interval: float,
    *,
    extend_factor: float,
    shorten_factor: float,
    minimum: float,
    maximum: float,
    extend_threshold: float = 0.8,
) -> StaircaseStep:
    """Apply the staircase rule of Method 1 once.

    The interval is extended when ``|deviation| <= extend_threshold *
    tolerance`` (the guide says "e.g. 80 %"), reduced when ``|deviation| >
    tolerance`` ("outside the maximum permissible error"), and kept in
    between; the result is clipped to ``[minimum, maximum]``.

    Args:
        deviation: As-found error at this calibration.
        tolerance: Maximum permissible error, positive.
        interval: Interval that ended at this calibration, within the
            bounds. For Method 3 the unit is hours of use.
        extend_factor: Multiplier applied on an extension, above 1; the
            guide gives no value.
        shorten_factor: Multiplier applied on a reduction, in ``(0, 1)``;
            the guide gives no value.
        minimum: Shortest interval allowed.
        maximum: Longest interval allowed.
        extend_threshold: Fraction of the tolerance up to which the interval
            is extended, in ``(0, 1]``.

    Returns:
        The step with the recommended next interval.

    Raises:
        ValueError: If an argument is invalid or ``interval`` is outside
            ``[minimum, maximum]``.

    References:
        [EQ-MEAS-TRC-009], [REF-ILAC-G24-OIML-D10-2007].

    """
    e = require_finite_real(deviation, name="deviation")
    limit = _positive(tolerance, "tolerance")
    current = _positive(interval, "interval")
    up, down, lo, hi, cut = _check_rule(
        extend_factor, shorten_factor, minimum, maximum, extend_threshold
    )
    if not lo <= current <= hi:
        raise ValueError("interval must lie within [minimum, maximum]")
    ratio = abs(e) / limit
    if ratio <= cut:
        action, proposed = IntervalAction.EXTEND, current * up
    elif ratio > 1.0:
        action, proposed = IntervalAction.SHORTEN, current * down
    else:
        action, proposed = IntervalAction.KEEP, current
    bounded = min(max(proposed, lo), hi)
    return StaircaseStep(e, limit, ratio, action, current, bounded, bounded != proposed)


@_equation("EQ-MEAS-TRC-009")
@_source(
    "REF-ILAC-G24-OIML-D10-2007",
    where="Section 3, Method 1",
    relation="background",
)
@_scientific_method(
    "uncertis.staircase_history",
    operation="measurement.traceability.calibration_interval_history",
)
def staircase_history(
    deviations: Sequence[float],
    tolerance: float,
    initial_interval: float,
    *,
    extend_factor: float,
    shorten_factor: float,
    minimum: float,
    maximum: float,
    extend_threshold: float = 0.8,
) -> tuple[StaircaseStep, ...]:
    """Replay the staircase rule over successive calibrations.

    The interval after one calibration is the interval that ended at the
    next, so the sequence of steps is the history of the recommended
    intervals.

    Args:
        deviations: As-found errors at successive calibrations.
        tolerance: Maximum permissible error, positive.
        initial_interval: First interval, within the bounds.
        extend_factor: See :func:`staircase_step`.
        shorten_factor: See :func:`staircase_step`.
        minimum: Shortest interval allowed.
        maximum: Longest interval allowed.
        extend_threshold: See :func:`staircase_step`.

    Returns:
        One step per deviation, in order.

    Raises:
        ValueError: If there is no deviation or an argument is invalid.

    References:
        [EQ-MEAS-TRC-009], [REF-ILAC-G24-OIML-D10-2007].

    """
    if len(deviations) == 0:
        raise ValueError("at least one deviation is required")
    steps: list[StaircaseStep] = []
    interval = initial_interval
    for e in deviations:
        step = staircase_step(
            e,
            tolerance,
            interval,
            extend_factor=extend_factor,
            shorten_factor=shorten_factor,
            minimum=minimum,
            maximum=maximum,
            extend_threshold=extend_threshold,
        )
        steps.append(step)
        interval = step.interval_after
    return tuple(steps)


@dataclass(frozen=True)
class UsageStatus:
    """Position of an instrument against an interval in hours of use.

    Attributes:
        used: Value of the elapsed-time indicator since the last calibration.
        limit: The specified value at which the instrument is returned.
        remaining: ``limit - used`` (negative when overdue).
        due: Whether ``used >= limit``.

    References:
        [EQ-MEAS-TRC-010], [REF-ILAC-G24-OIML-D10-2007].

    """

    used: float
    limit: float
    remaining: float
    due: bool


@_equation("EQ-MEAS-TRC-010")
@_source(
    "REF-ILAC-G24-OIML-D10-2007",
    where="Section 3, Method 3",
    relation="background",
)
@_scientific_method(
    "uncertis.usage_status", operation="measurement.traceability.usage_due_status"
)
def usage_status(used: float, limit: float) -> UsageStatus:
    """Return whether an elapsed-time indicator has reached its limit.

    Method 3 of the guide: the instrument is returned for calibration when
    its indicator reaches the specified value. The guide advises against
    this method for passive instruments, for instruments that drift on the
    shelf and for many short on-off cycles; nothing here can detect those.

    Args:
        used: Hours of use since the last calibration, non-negative.
        limit: Specified value, positive.

    Returns:
        The status.

    Raises:
        ValueError: If ``used`` is negative or ``limit`` is not positive.

    References:
        [EQ-MEAS-TRC-010], [REF-ILAC-G24-OIML-D10-2007].

    """
    spent = require_finite_real(used, name="used")
    if spent < 0.0:
        raise ValueError("used must be non-negative")
    cap = _positive(limit, "limit")
    return UsageStatus(spent, cap, cap - spent, spent >= cap)


@dataclass(frozen=True)
class CheckTrigger:
    """Result of in-service checks against the maximum permissible error.

    Attributes:
        triggered: Whether some check was outside the error.
        first_index: Index of the first check outside it, or ``None``.
        first_time: Its time when times were given, else ``None``.
        largest_ratio: The largest ``|deviation| / tolerance``.
        checks: Number of checks examined.

    References:
        [EQ-MEAS-TRC-010], [REF-ILAC-G24-OIML-D10-2007].

    """

    triggered: bool
    first_index: int | None
    first_time: float | None
    largest_ratio: float
    checks: int


@_equation("EQ-MEAS-TRC-010")
@_source(
    "REF-ILAC-G24-OIML-D10-2007",
    where="Section 3, Method 4",
    relation="background",
)
@_scientific_method(
    "uncertis.check_trigger",
    operation="measurement.traceability.in_service_check_decision",
)
def check_trigger(
    deviations: Sequence[float],
    tolerance: float,
    *,
    times: Sequence[float] | None = None,
) -> CheckTrigger:
    """Return whether an in-service check calls for a full calibration.

    Method 4 of the guide: critical parameters are checked often, and an
    instrument found outside the maximum permissible error by the check is
    returned for a full calibration. A check inside the error says nothing
    about parameters the check does not measure, and the check standard may
    itself change; the guide states both and gives no rule for them.

    Args:
        deviations: Deviations found by the checks, in time order.
        tolerance: Maximum permissible error, positive.
        times: Optional times of the checks, one per deviation.

    Returns:
        The trigger.

    Raises:
        ValueError: If there is no check, a number is invalid or ``times``
            has another length.

    References:
        [EQ-MEAS-TRC-010], [REF-ILAC-G24-OIML-D10-2007].

    """
    limit = _positive(tolerance, "tolerance")
    if len(deviations) == 0:
        raise ValueError("at least one check is required")
    if times is not None and len(times) != len(deviations):
        raise ValueError("times and deviations must have the same length")
    values = [require_finite_real(d, name="deviation") for d in deviations]
    stamps = (
        None if times is None else [require_finite_real(t, name="time") for t in times]
    )
    first = next((i for i, d in enumerate(values) if abs(d) > limit), None)
    largest = max(abs(d) for d in values) / limit
    return CheckTrigger(
        first is not None,
        first,
        None if first is None or stamps is None else stamps[first],
        largest,
        len(values),
    )
