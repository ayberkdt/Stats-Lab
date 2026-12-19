"""Private helpers shared by modules of ``uncertis.inverse.identification``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-INV-PROF-001")
def real(value: object, name: str) -> float:
    """Return a real number (infinity allowed) or raise.

    References:
        [EQ-INV-PROF-001]; implementation helper.

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} entries must be real numbers")
    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{name} entries must not be NaN")
    return result
