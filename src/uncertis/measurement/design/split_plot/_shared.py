"""Private helpers shared by modules of ``uncertis.measurement.design.split_plot``."""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-DOE-090")
def tuple_matrix(info: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    """Convert a nested list into the tuple form the linear algebra expects.

    Args:
        info: Square matrix as nested sequences.

    Returns:
        The same matrix as nested tuples.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation is evaluated.

    """
    return tuple(tuple(row) for row in info)
