"""The functions of an angle that occur in rotations and motions.

Written with the square ``s`` of the angle, every coefficient that is needed is one of
``c_k(s) = sum_j (-s)^j / (2j + k)!``: ``c_0 = cos t``, ``c_1 = sin(t) / t``,
``c_2 = (1 - cos t) / t^2`` and so on. They have no singular point, so derivatives exist
at the angle zero as well ([EQ-LIE-ANGLE-001]).

Main entry points:
    ``cosine_family``: the first functions ``c_0, c_1, ...`` for one ``s``.
    ``half_cotangent``: ``(1 - (t/2) cot(t/2)) / t^2``, the coefficient of the inverse
        Jacobian.
    ``angle_factor``: ``2 atan2(n, w) / n`` for the logarithm of a quaternion.

Assumptions:
    ``s`` is not negative. It may be a dual number, a power series or an interval, if
    the comparison with a float works.

Common pitfalls:
    - ``half_cotangent`` has a pole at ``t = 2 pi``, where the exponential map is
      singular.

References:
    [EQ-LIE-ANGLE-001], [REF-SOLA-ETAL-2018].

"""

from __future__ import annotations

import math
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics import admath

__all__ = ["angle_factor", "cosine_family", "half_cotangent"]

_INVERSE_FACTORIALS = tuple(1.0 / math.factorial(k) for k in range(48))
# Below this square all functions come from their series, above the second one all from
# the sine and the cosine.
_SMALL = 1.0
_LARGE = 10.0


@_equation("EQ-LIE-ANGLE-001")
@_source("REF-SOLA-ETAL-2018", where=None, relation="background")
def cosine_family(s: Any, count: int) -> list[Any]:
    """Return ``c_0(s), ..., c_(count-1)(s)`` with ``count >= 3``.

    References:
        [EQ-LIE-ANGLE-001], [REF-SOLA-ETAL-2018].

    """
    size = max(count, 3)
    if s < _LARGE:
        terms = 9 if s < _SMALL else 20
        values: list[Any] = [None] * size
        for k in (size - 2, size - 1):
            total: Any = _INVERSE_FACTORIALS[2 * terms + k]
            for j in range(terms - 1, -1, -1):
                total = _INVERSE_FACTORIALS[2 * j + k] - s * total
            values[k] = total
        for k in range(size - 3, -1, -1):
            values[k] = _INVERSE_FACTORIALS[k] - s * values[k + 2]
        if s < _SMALL:
            return values[:count]
    else:
        values = [None] * size
    if not s >= 0.0:
        raise ValueError("the square of an angle must be a number that is not negative")
    angle = admath.sqrt(s)
    half = admath.sin(0.5 * angle)
    values[0] = admath.cos(angle)
    values[1] = admath.sin(angle) / angle
    values[2] = 2.0 * half * half / s
    if s >= _LARGE:
        for k in range(3, size):
            values[k] = (_INVERSE_FACTORIALS[k - 2] - values[k - 2]) / s
    return values[:count]


@_equation("EQ-LIE-ANGLE-001")
@_source("REF-SOLA-ETAL-2018", where=None, relation="background")
def half_cotangent(family: list[Any]) -> Any:
    """Return ``(1 - (t/2) cot(t/2)) / t^2`` from ``c_0, ..., c_4``.

    References:
        [EQ-LIE-ANGLE-001], [REF-SOLA-ETAL-2018].

    """
    return (0.5 * family[3] - family[4]) / family[2]


@_equation("EQ-LIE-ANGLE-001")
@_source("REF-SOLA-ETAL-2018", where=None, relation="background")
def angle_factor(square: Any, w: Any) -> Any:
    """Return ``2 atan2(n, w) / n`` with ``n^2 = square`` and ``w >= 0``.

    References:
        [EQ-LIE-ANGLE-001], [REF-SOLA-ETAL-2018].

    """
    if square < 1e-2 * w * w:
        t = square / (w * w)
        total: Any = 1.0 / 19.0
        for k in range(8, -1, -1):
            total = 1.0 / (2 * k + 1) - t * total
        return 2.0 * total / w
    n = admath.sqrt(square)
    return 2.0 * admath.atan2(n, w) / n
