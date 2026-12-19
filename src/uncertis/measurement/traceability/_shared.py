"""Private helpers shared by modules of ``uncertis.measurement.traceability``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-TRC-002")
@_equation("EQ-MEAS-TRC-006")
def two_sided_exceedance(mean: float, sd: float, tolerance: float) -> float:
    """Return ``P(|Y| > tolerance)`` for ``Y ~ N(mean, sd^2)``.

    Args:
        mean: Mean of ``Y``.
        sd: Positive standard deviation.
        tolerance: Positive tolerance.

    Returns:
        The two tail masses added; ``erfc`` keeps small tails accurate.

    References:
        [EQ-MEAS-TRC-002], [EQ-MEAS-TRC-006].

    """
    s = sd * math.sqrt(2.0)
    return 0.5 * math.erfc((tolerance - mean) / s) + 0.5 * math.erfc(
        (tolerance + mean) / s
    )
