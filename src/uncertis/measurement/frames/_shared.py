"""Private helpers shared by modules of ``uncertis.measurement.frames``."""

from __future__ import annotations

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-TIME-060")
def is_leap(year: int) -> bool:
    """Return whether a year of the Gregorian calendar has 366 days.

    Args:
        year: Calendar year.

    Returns:
        ``True`` when divisible by 4, except centuries not divisible by 400.

    References:
        [EQ-MEAS-TIME-060].

    """
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
