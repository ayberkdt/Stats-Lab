"""Private helpers shared by modules of ``uncertis.stats.processes``."""

from __future__ import annotations

from collections.abc import Sequence


def draw(probabilities: Sequence[float], uniform: float) -> int:
    """Return an index drawn by inversion of a probability vector.

    Args:
        probabilities: Non-negative weights summing to (about) one.
        uniform: Draw from ``[0, 1)``.

    Returns:
        Index whose cumulative probability first exceeds ``uniform``; zero
        weights are never returned.

    References:
        [REF-DEVROYE-1986, Chapter III]. No named equation is needed.

    """
    running = 0.0
    last = 0
    for index, value in enumerate(probabilities):
        if value > 0.0:
            running += value
            last = index
            if uniform < running:
                return index
    return last
