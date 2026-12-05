"""Private helpers shared by modules of ``uncertis.uq``."""

from __future__ import annotations

import math
from collections.abc import Sequence


def fsum_product(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``sum l_i r_i`` with ``math.fsum`` (fallback for Python 3.11).

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=False))
