"""Private helpers shared by modules of ``uncertis.measurement.design.bayesian``."""

from __future__ import annotations

import random

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-DES-094")
def plain_normals(generator: random.Random, dimension: int) -> tuple[float, ...]:
    """Draw one standard normal vector from a ``random.Random``.

    Args:
        generator: A ``random.Random`` instance.
        dimension: Length of the vector.

    Returns:
        ``dimension`` standard normal numbers.

    References:
        [EQ-MEAS-DES-094]. No mathematical equation is evaluated.

    """
    return tuple(generator.gauss(0.0, 1.0) for _ in range(dimension))
