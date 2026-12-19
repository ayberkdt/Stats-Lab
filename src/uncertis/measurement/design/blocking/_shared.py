"""Private helpers shared by modules of ``uncertis.measurement.design.blocking``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-DOE-030")
def checked_int(value: int, name: str) -> int:
    """Check that ``value`` is an integer and not a boolean.

    Args:
        value: Candidate.
        name: Argument name for the message.

    Returns:
        The same value.

    Raises:
        TypeError: If it is not an integer.

    References:
        [EQ-MEAS-DOE-030]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


@_equation("EQ-MEAS-DOE-032")
def is_prime(n: int) -> bool:
    """Return whether ``n`` is prime.

    Args:
        n: Integer.

    Returns:
        ``True`` for a prime.

    References:
        [EQ-MEAS-DOE-032]. No mathematical equation is evaluated.

    """
    if n < 2:
        return False
    return all(n % d for d in range(2, math.isqrt(n) + 1))
