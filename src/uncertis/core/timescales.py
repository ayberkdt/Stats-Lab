"""Timestamps that carry their time scale and epoch.

A time value is meaningful only with its scale (UTC, TAI, GPS, TT, or a
relative experiment clock) and its epoch. :class:`TimeStamp` keeps both, and
arithmetic between two timestamps is allowed only when scale and epoch
agree. No conversion between scales is implemented: UTC differs from the
atomic scales by leap seconds, and a relative clock has no fixed relation to
any of them, so every conversion request fails explicitly instead of
returning a silently shifted value [EQ-MEAS-TIME-001].

References:
    [REF-BIPM-TIME-METROLOGY]. Equation [EQ-MEAS-TIME-001].

"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.validation import require_finite_real

__all__ = ["TimeScale", "TimeStamp", "convert_timestamp", "elapsed_seconds"]


class TimeScale(StrEnum):
    """Declared time scale of a timestamp.

    References:
        [EQ-MEAS-TIME-001]. No mathematical equation is evaluated.

    """

    UTC = "UTC"
    TAI = "TAI"
    GPS = "GPS"
    TT = "TT"
    RELATIVE = "relative"


@dataclass(frozen=True)
class TimeStamp:
    """Seconds since a named epoch on a declared time scale.

    Attributes:
        seconds: Seconds since the epoch.
        scale: Time scale of the clock.
        epoch: Identifier of the epoch, for example ``"1980-01-06T00:00:00"``
            or ``"run-17 trigger"``; required.

    References:
        [EQ-MEAS-TIME-001]. No mathematical equation is evaluated.

    """

    seconds: float
    scale: TimeScale
    epoch: str

    @_equation("EQ-MEAS-TIME-001")
    def __post_init__(self) -> None:
        """Validate the value, the scale and the epoch.

        References:
            [EQ-MEAS-TIME-001]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self, "seconds", require_finite_real(self.seconds, name="seconds")
        )
        object.__setattr__(self, "scale", TimeScale(self.scale))
        if not isinstance(self.epoch, str) or not self.epoch.strip():
            raise ValueError("a timestamp needs a named epoch")


@_equation("EQ-MEAS-TIME-001")
@_scientific_method(
    "uncertis.elapsed_seconds", operation="measurement.time.elapsed_interval"
)
def elapsed_seconds(later: TimeStamp, earlier: TimeStamp) -> float:
    """Return ``later - earlier`` in seconds for two compatible timestamps.

    Args:
        later: Later timestamp.
        earlier: Earlier timestamp.

    Returns:
        The difference of the two values.

    Raises:
        ValueError: If the scales or the epochs differ.

    References:
        [EQ-MEAS-TIME-001].

    """
    if later.scale != earlier.scale:
        raise ValueError(
            f"timestamps on {later.scale} and {earlier.scale} cannot be "
            "subtracted; convert one of them upstream"
        )
    if later.epoch != earlier.epoch:
        raise ValueError(
            f"timestamps from epochs {later.epoch!r} and {earlier.epoch!r} "
            "cannot be subtracted"
        )
    return later.seconds - earlier.seconds


@_equation("EQ-MEAS-TIME-001")
@_scientific_method(
    "uncertis.convert_timestamp", operation="measurement.time.scale_conversion"
)
def convert_timestamp(stamp: TimeStamp, scale: TimeScale) -> TimeStamp:
    """Return the timestamp on another scale; only the identity is supported.

    Args:
        stamp: Timestamp to convert.
        scale: Target scale.

    Returns:
        ``stamp`` unchanged when ``scale`` is its own scale.

    Raises:
        ValueError: For any other target: leap seconds and clock relations
            are not modelled here.

    References:
        [EQ-MEAS-TIME-001]. No mathematical equation is evaluated.

    """
    target = TimeScale(scale)
    if target == stamp.scale:
        return stamp
    raise ValueError(
        f"conversion from {stamp.scale} to {target} is not supported: it needs "
        "a leap-second table or a clock model; convert with a dedicated tool "
        "and record the conversion"
    )
