"""Roots of unity with exact index reduction.

Every algorithm of this package multiplies by ``exp(-2 pi i j / n)``. The
accuracy of a fast transform is limited by the accuracy of these factors
[REF-SCHATZMAN-1996], so they are evaluated in one place and one way:

- the index is reduced modulo ``n`` in integer arithmetic, so no angle is
  ever larger than a full turn and no multiple of ``2 pi`` is subtracted in
  floating point;
- the turn is cut into eight octants, again in integer arithmetic, and the
  library sine and cosine are called only for an angle in ``[0, pi / 4]``;
- the octant is restored by exact sign changes and exchanges of the two
  components [EQ-NUM-FFT-002].

Consequences that hold exactly, not to rounding: ``root(0) = 1``, the roots
at quarter turns are ``-i``, ``-1`` and ``i``, the root at ``n - j`` is the
complex conjugate of the root at ``j``, and the root at ``j + n / 2`` is the
negative of the root at ``j`` for even ``n``.

References:
    [EQ-NUM-FFT-002], [REF-SCHATZMAN-1996], [REF-PYTHON-MATH].

"""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

_SQRT_HALF = math.sqrt(0.5)


@_equation("EQ-NUM-FFT-002")
@_source("REF-SCHATZMAN-1996", where=None, relation="background")
def unit_root(index: int, order: int) -> complex:
    """Return ``exp(-2 pi i index / order)``.

    Args:
        index: Any integer ``j``; it is reduced modulo ``order`` exactly.
        order: Positive integer ``n``.

    Returns:
        The root of unity, with components that are exact where the value is
        ``0``, ``1`` or ``-1`` and equal to each other at odd eighths of a
        turn.

    Equation:
        [EQ-NUM-FFT-002].

    References:
        [EQ-NUM-FFT-002], [REF-SCHATZMAN-1996].

    """
    octant, rest = divmod(8 * (index % order), order)
    if octant & 1:
        if rest == 0:
            cosine = sine = _SQRT_HALF
        else:
            angle = math.pi * (order - rest) / (4 * order)
            cosine, sine = math.sin(angle), math.cos(angle)
        octant -= 1
    elif rest == 0:
        cosine, sine = 1.0, 0.0
    else:
        angle = math.pi * rest / (4 * order)
        cosine, sine = math.cos(angle), math.sin(angle)
    quarter = octant // 2
    if quarter == 1:
        cosine, sine = -sine, cosine
    elif quarter == 2:
        cosine, sine = -cosine, -sine
    elif quarter == 3:
        cosine, sine = sine, -cosine
    return complex(cosine + 0.0, 0.0 - sine)


@_equation("EQ-NUM-FFT-002")
def unit_roots(order: int, count: int, step: int = 1) -> list[complex]:
    """Return ``exp(-2 pi i step j / order)`` for ``j = 0 .. count - 1``.

    Args:
        order: Positive integer ``n``.
        count: Number of roots.
        step: Integer multiplier of the index.

    Returns:
        The roots as a list.

    Equation:
        [EQ-NUM-FFT-002].

    References:
        [EQ-NUM-FFT-002].

    """
    return [unit_root(step * j, order) for j in range(count)]
