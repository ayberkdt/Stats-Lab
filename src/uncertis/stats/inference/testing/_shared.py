"""Private helpers shared by modules of ``uncertis.stats.inference.testing``."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from numbers import Real

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source


@_equation("EQ-INF-DIST-NCT-002")
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def gauss_legendre_rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return Gauss-Legendre nodes and weights on ``[-1, 1]`` by Newton's method.

    Each node is a root of ``P_n``, refined from the Tricomi-type starting
    value ``cos(pi (i - 1/4)/(n + 1/2))`` with the three-term recurrence;
    the weight is ``2 / ((1 - x^2) P_n'(x)^2)``.

    Args:
        order: Number of nodes ``n >= 1``.

    Returns:
        Nodes and positive weights (summing to two).

    Raises:
        ValueError: If ``order`` is not an integer of at least one.

    Equation:
        [EQ-INF-DIST-NCT-002].

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7].

    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be an integer of at least 1")
    nodes: list[float] = []
    weights: list[float] = []
    for index in range(1, order + 1):
        x = math.cos(math.pi * (index - 0.25) / (order + 0.5))
        derivative = 1.0
        for _ in range(100):
            previous, current = 1.0, x
            for degree in range(2, order + 1):
                previous, current = (
                    current,
                    ((2 * degree - 1) * x * current - (degree - 1) * previous) / degree,
                )
            derivative = order * (x * current - previous) / (x * x - 1.0)
            step = current / derivative
            x -= step
            if abs(step) <= 1e-16:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * derivative * derivative))
    return tuple(nodes), tuple(weights)


@_equation("EQ-INF-GOF-AD-001")
def require_statistic(statistic: object) -> float:
    """Validate a real, non-NaN statistic argument.

    Args:
        statistic: Candidate argument.

    Returns:
        The argument as a float (infinite values allowed).

    Raises:
        TypeError: If the argument is not real.
        ValueError: If the argument is NaN.

    References:
        [EQ-INF-GOF-AD-001].

    """
    if isinstance(statistic, bool) or not isinstance(statistic, Real):
        raise TypeError("statistic must be a real number")
    value = float(statistic)
    if math.isnan(value):
        raise ValueError("statistic must not be NaN")
    return value


@_source("REF-HOLLANDER-WOLFE-CHICKEN-2014", where="Chapter 6", relation="background")
def tie_sum(values: Iterable[float]) -> float:
    """Return ``sum (t^3 - t)`` over groups of equal values.

    References:
        [REF-HOLLANDER-WOLFE-CHICKEN-2014, Chapter 6]. No new equation.

    """
    return float(sum(t**3 - t for t in Counter(values).values()))
