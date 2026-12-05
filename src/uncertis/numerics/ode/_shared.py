"""Private helpers shared by modules of ``uncertis.numerics.ode``."""

from __future__ import annotations


def is_real(value: object) -> bool:
    """Return whether ``value`` is a plain real number (not a bool, not a dual).

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)
