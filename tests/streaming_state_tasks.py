"""Top-level block tasks for the streaming-state tests.

Process pools use the spawn start method, so a task must be importable by name
in the worker; these functions therefore live in a module of their own.
"""

from __future__ import annotations

import math
from typing import Any

from uncertis.foundations import RandomStream
from uncertis.statistics import (
    ExceedanceCounter,
    LogWeightAccumulator,
    ModelCallCounter,
    RunningCovariance,
    RunningMoments,
    WeightedRunningMoments,
)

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


def all_states_block(index: int, stream: RandomStream) -> dict[str, Any]:
    """Return the states of all six mergeable accumulators for one block."""
    rng = stream.generator()
    moments = RunningMoments(nonfinite="count")
    covariance = RunningCovariance(2)
    weighted = WeightedRunningMoments(nonfinite="count")
    exceed = ExceedanceCounter(0.5)
    logw = LogWeightAccumulator(nonfinite="count")
    counter = ModelCallCounter(FAILURE_CLASSES)
    for _ in range(BLOCK):
        u = rng.random()
        value = counter.evaluate(model, u, catch=(ValueError,))
        if value is not None:
            moments.push(value)
            weighted.push(value, u)
        covariance.push((u, 3.0 * u - rng.random()))
        exceed.push(u)
        logw.push(40.0 * (u - 0.5) if u > 0.01 else -math.inf)
    return {
        "moments": moments.to_state(),
        "covariance": covariance.to_state(),
        "weighted": weighted.to_state(),
        "exceed": exceed.to_state(),
        "logw": logw.to_state(),
        "calls": counter.to_state(),
    }


_ALL = {
    "moments": RunningMoments,
    "covariance": RunningCovariance,
    "weighted": WeightedRunningMoments,
    "exceed": ExceedanceCounter,
    "logw": LogWeightAccumulator,
    "calls": ModelCallCounter,
}


def combine_all(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge two results of :func:`all_states_block` through their states."""
    return {
        key: cls.from_state(left[key]).merge(cls.from_state(right[key])).to_state()
        for key, cls in _ALL.items()
    }


def overflow_block(index: int, stream: RandomStream) -> dict[str, Any]:
    """Return states whose fourth sums and weight squares overflowed."""
    rng = stream.generator()
    moments = RunningMoments()
    weighted = WeightedRunningMoments()
    for _ in range(BLOCK):
        moments.push(1e80 * (rng.random() - 0.5))
        weighted.push(rng.random(), 1e200 * (1.0 + rng.random()))
    return {"moments": moments.to_state(), "weighted": weighted.to_state()}


def combine_overflow(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge two results of :func:`overflow_block` through their states."""
    return {
        "moments": RunningMoments.from_state(left["moments"])
        .merge(RunningMoments.from_state(right["moments"]))
        .to_state(),
        "weighted": WeightedRunningMoments.from_state(left["weighted"])
        .merge(WeightedRunningMoments.from_state(right["weighted"]))
        .to_state(),
    }
