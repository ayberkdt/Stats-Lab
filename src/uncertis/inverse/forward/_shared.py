"""Private helpers shared by modules of ``uncertis.inverse.forward``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-INV-PDE2-001")
def positive(name: str, value: object) -> float:
    """Validate a positive finite real.

    Args:
        name: Argument name.
        value: Candidate.

    Returns:
        The float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not positive and finite.

    References:
        [EQ-INV-PDE2-001]. Input validation only.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be positive and finite")
    return number
