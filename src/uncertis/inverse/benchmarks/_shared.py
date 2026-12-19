"""Private helpers shared by modules of ``uncertis.inverse.benchmarks``."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg.dense import Vector


@_equation("EQ-INV-APP-GRAV-006")
def gauss_legendre(order: int) -> tuple[Vector, Vector]:
    """Return Gauss-Legendre nodes and weights on ``[-1, 1]`` (Newton).

    Raises:
        ValueError: If ``order`` is not an integer of at least one.

    References:
        [EQ-INV-APP-GRAV-006]. No equation is evaluated.

    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be an integer of at least 1")
    nodes: list[float] = []
    weights: list[float] = []
    for i in range(order):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        derivative = 1.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, order + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            derivative = order * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / derivative
            x -= step
            if abs(step) < 1e-15:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * derivative * derivative))
    pairs = sorted(zip(nodes, weights, strict=True))
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)
