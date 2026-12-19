"""Private helpers shared by modules of ``uncertis.numerics``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-IMPL-KKT-003")
def matrix_norm_inf(matrix: Sequence[Sequence[float]]) -> float:
    """Return the infinity norm (largest absolute row sum) of a matrix.

    Args:
        matrix: Rows.

    Returns:
        ``max_i sum_j |M_ij|``.

    References:
        [EQ-IMPL-KKT-003].

    """
    return max((math.fsum(abs(v) for v in row) for row in matrix), default=0.0)
