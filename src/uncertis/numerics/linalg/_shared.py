"""Private helpers shared by modules of ``uncertis.numerics.linalg``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-LINALG-SPCHOL-002")
def check_rhs(rhs: Sequence[float], size: int) -> list[float]:
    """Return ``rhs`` as a list of finite floats of length ``size``.

    Args:
        rhs: Candidate right-hand side.
        size: Required length.

    Raises:
        ValueError: If the length is wrong or an entry is not finite.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    values = [float(v) for v in rhs]
    if len(values) != size:
        raise ValueError(f"right-hand side has length {len(values)}, expected {size}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("right-hand side must be finite")
    return values
