"""Private helpers shared by modules of ``uncertis.engineering.risk.conformity``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-VOI-001")
def after_sd(sd_now: float, noise_sd: float) -> float:
    """Return the posterior sd after one reading of noise sd ``noise_sd``.

    The value ``sqrt(s^2 n^2 / (s^2 + n^2))`` is evaluated as
    ``a / sqrt(1 + (a / b)^2)`` with ``a = min(s, n)`` and ``b = max(s, n)``,
    so that squares of very small or very large standard deviations neither
    underflow to zero (a zero posterior spread) nor overflow to infinity.

    Args:
        sd_now: Current posterior standard deviation, positive.
        noise_sd: Positive standard deviation of the new reading, possibly
            infinite (an uninformative reading).

    Returns:
        The posterior standard deviation, at most ``min(sd_now, noise_sd)``.

    References:
        [EQ-MEAS-VOI-001]; precision-weighted combination of two normal
        sources.

    """
    small, large = min(sd_now, noise_sd), max(sd_now, noise_sd)
    ratio = small / large
    return small / math.sqrt(1.0 + ratio * ratio)
