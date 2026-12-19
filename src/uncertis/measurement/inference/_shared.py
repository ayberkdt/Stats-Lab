"""Private helpers shared by modules of ``uncertis.measurement.inference``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import Matrix, Vector


@_equation("EQ-MEAS-INT-090")
def check_grid(grid: Sequence[float] | None, m: int) -> tuple[float, ...]:
    """Validate or build the grid.

    Args:
        grid: Optional ``m`` finite grid values (``0, 1, ...`` when ``None``).
        m: Number of grid points.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If the grid has the wrong length or a non-finite value.

    References:
        [EQ-MEAS-INT-090]. No mathematical equation is evaluated.

    """
    if grid is None:
        return tuple(float(j) for j in range(m))
    pts = tuple(float(g) for g in grid)
    if len(pts) != m or any(not math.isfinite(g) for g in pts):
        raise ValueError("grid must be finite with one value per grid point")
    return pts


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def solve_upper_transpose(lower: Matrix, rhs: Vector) -> Vector:
    """Solve ``L' w = rhs`` for a lower triangular ``L``.

    Args:
        lower: Lower triangular matrix with a positive diagonal.
        rhs: Right-hand side.

    Returns:
        The vector ``w``.

    References:
        [REF-GOLUB-VANLOAN-2013]. Back substitution is evaluated.

    """
    n = len(rhs)
    w = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = rhs[i] - math.fsum(lower[k][i] * w[k] for k in range(i + 1, n))
        w[i] = total / lower[i][i]
    return tuple(w)
