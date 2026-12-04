"""Top-level block tasks for the streaming-state tests.

Process pools use the spawn start method, so a task must be importable by name
in the worker; these functions therefore live in a module of their own.
"""

from __future__ import annotations

import math
from typing import Any

from probstat.foundations import RandomStream
from probstat.statistics import ModelCallCounter, RunningMoments

BLOCK = 50
FAILURE_CLASSES = ("ValueError",)


def model(u: float) -> float:
    """Return a toy model value; fail or return NaN for some inputs."""
    if u > 0.9:
        raise ValueError("deliberate model failure")
    if u < 0.02:
        return math.nan
    return 1e9 + 8.0 * u - 4.0


def moment_block(index: int, stream: RandomStream) -> dict[str, Any]:
    """Run ``BLOCK`` model calls and return the states of two accumulators."""
    rng = stream.generator()
    moments = RunningMoments(nonfinite="count")
    counter = ModelCallCounter(FAILURE_CLASSES)
    for _ in range(BLOCK):
        value = counter.evaluate(model, rng.random(), catch=(ValueError,))
        if value is not None:
            moments.push(value)
    return {"moments": moments.to_state(), "calls": counter.to_state()}


def combine_states(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge two block results by restoring, merging and saving the states."""
    return {
        "moments": RunningMoments.from_state(left["moments"])
        .merge(RunningMoments.from_state(right["moments"]))
        .to_state(),
        "calls": ModelCallCounter.from_state(left["calls"])
        .merge(ModelCallCounter.from_state(right["calls"]))
        .to_state(),
    }
