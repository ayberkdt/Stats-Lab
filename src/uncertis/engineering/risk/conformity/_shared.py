"""Private helpers shared by modules of ``uncertis.engineering.risk.conformity``."""

from __future__ import annotations

import math


def after_sd(sd_now: float, noise_sd: float) -> float:
    """Return the posterior sd after one reading of noise sd ``noise_sd``.

    Args:
        sd_now: Current posterior standard deviation.
        noise_sd: Positive standard deviation of the new reading.

    Returns:
        ``sqrt(sd_now^2 r / (sd_now^2 + r))`` with ``r = noise_sd^2``.

    References:
        [EQ-MEAS-VOI-001]; precision-weighted combination of two normal
        sources.

    """
    r = noise_sd * noise_sd
    return math.sqrt(sd_now * sd_now * r / (sd_now * sd_now + r))
