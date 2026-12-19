"""Private helpers shared by modules of ``uncertis.engineering.aerospace``."""

from __future__ import annotations

from uncertis._scimeta import equation as _equation
from uncertis.core.validation import require_finite_real


@_equation("EQ-AERO-MMOD-001")
def integer(value: object, *, name: str, minimum: int) -> int:
    """Return an integer at least ``minimum`` (``bool`` rejected).

    References:
        [EQ-AERO-MMOD-001]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


@_equation("EQ-AERO-DECAY-001")
def real(value: object, *, name: str) -> float:
    """Return a finite real number (``bool`` rejected).

    References:
        [EQ-AERO-DECAY-001]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number")
    return require_finite_real(value, name=name)
