"""Private helpers shared by modules of ``uncertis.measurement.design``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-DES-NOED-001")
def log_mean_exp(values: Sequence[float]) -> float:
    """Return ``log(mean(exp(values)))`` stably.

    Args:
        values: Finite numbers.

    Returns:
        The log-mean-exp.

    References:
        [EQ-DES-NOED-001].

    """
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values) / len(values))
