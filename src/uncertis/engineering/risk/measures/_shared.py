"""Private helpers shared by modules of ``uncertis.engineering.risk.measures``."""

from __future__ import annotations

from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis.core import require_finite_real


@_equation("EQ-RISK-DRO-003")
def exact_fraction(value: object, *, name: str) -> Fraction:
    """Return a finite real number as the exact fraction it denotes.

    Args:
        value: A finite real, ``int`` or ``Fraction``.
        name: Parameter name for error messages.

    Returns:
        The exact rational value.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is not finite.

    References:
        [EQ-RISK-DRO-003]. No equation is evaluated.

    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    return Fraction(require_finite_real(value, name=name))
