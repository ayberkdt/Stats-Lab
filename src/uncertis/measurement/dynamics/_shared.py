"""Private helpers shared by modules of ``uncertis.measurement.dynamics``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-SIG-074")
def grid(low: int, high: int, name: str) -> range:
    """Return the integer range ``low .. high`` of one order.

    Args:
        low: Smallest order.
        high: Largest order.
        name: Name for the message.

    Returns:
        The range.

    Raises:
        ValueError: If the bounds are not integers with ``low <= high``.

    References:
        [EQ-MEAS-SIG-074]. No mathematical equation is evaluated.

    """
    for value in (low, high):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} bounds must be non-negative integers")
    if low > high:
        raise ValueError(f"{name}: the lower bound exceeds the upper bound")
    return range(low, high + 1)


@_equation("EQ-MEAS-SIG-023")
def wrap(angle: float) -> float:
    """Wrap an angle to ``(-pi, pi]``.

    Args:
        angle: Angle in radians.

    Returns:
        ``atan2(sin, cos)`` of the angle.

    References:
        [EQ-MEAS-SIG-023]. No mathematical equation is evaluated.

    """
    return math.atan2(math.sin(angle), math.cos(angle))
