"""Private helpers shared by modules of ``uncertis.measurement.estimation``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import Matrix, Vector


@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def matrix(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Validate a finite rectangular real matrix.

    Args:
        values: Rows of the matrix.
        name: Name used in diagnostics.

    Returns:
        The matrix as a tuple of tuples of floats.

    Raises:
        ValueError: If it is empty, ragged or not finite.

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. No mathematical equation is
        evaluated.

    """
    rows = tuple(tuple(float(v) for v in row) for row in values)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError(f"{name} must be finite")
    return rows


@_equation("EQ-MEAS-FUS-007")
def vec(values: Sequence[float], name: str) -> Vector:
    """Validate a non-empty finite vector.

    Args:
        values: Entries.
        name: Name used in diagnostics.

    Returns:
        The vector as a tuple of floats.

    Raises:
        ValueError: If it is empty or not finite.

    References:
        [EQ-MEAS-FUS-007]. No mathematical equation is evaluated.

    """
    vec = tuple(float(v) for v in values)
    if not vec or any(not math.isfinite(v) for v in vec):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return vec
