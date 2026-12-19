"""Private helpers shared by modules of ``uncertis.measurement.quality_control``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-MSA-061")
def wald(value: float, se: float, z: float) -> tuple[float, float]:
    """Return the log-scale Wald interval ``value * exp(-+ z se)``.

    Args:
        value: Positive estimate.
        se: Standard error of its logarithm.
        z: Normal quantile.

    Returns:
        The interval; an end that overflows is ``inf`` and one that
        underflows is 0.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    half = z * se
    if half > 700.0:
        return 0.0, math.inf
    return value * math.exp(-half), value * math.exp(half)
