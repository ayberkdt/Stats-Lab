"""Private helpers shared by modules of ``uncertis.inverse.nonlinear``."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sample_variance(values: Sequence[float]) -> float:
    """Return the unbiased sample variance (zero for one value).

    Equation:
        [EQ-MC-VAR-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3].

    """
    if len(values) < 2:
        return 0.0
    center = math.fsum(values) / len(values)
    return math.fsum((v - center) ** 2 for v in values) / (len(values) - 1)
