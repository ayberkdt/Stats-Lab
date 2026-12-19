"""Private helpers shared by modules of ``uncertis.measurement``."""

from __future__ import annotations

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg.dense import Matrix


@_equation("EQ-MEAS-DES-104")
def add(left: Matrix, right: Matrix) -> Matrix:
    """Return the sum of two square matrices.

    Args:
        left: Matrix.
        right: Matrix of the same shape.

    Returns:
        ``left + right``.

    References:
        [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(a + b for a, b in zip(r1, r2, strict=True))
        for r1, r2 in zip(left, right, strict=True)
    )
