"""Private helpers shared by modules of ``uncertis.measurement.design.sequential``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-PLAN-060")
def raw_moments(previous: Sequence[float]) -> tuple[float, float]:
    """Return the empirical mean and variance (divisor ``t - 1``).

    Args:
        previous: ``X_1, ..., X_{t-1}``, at least one.

    Returns:
        The mean and the mean squared deviation about it.

    References:
        [EQ-MEAS-PLAN-060]. The unregularised plug-in.

    """
    k = len(previous)
    mean = math.fsum(previous) / k
    return mean, math.fsum((v - mean) ** 2 for v in previous) / k
