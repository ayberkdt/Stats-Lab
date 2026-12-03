"""Top-level block tasks for the parallel executor tests.

Process pools use the spawn start method, so a task must be importable by
name in the worker; these functions therefore live in a module of their own.
"""

from __future__ import annotations

import os
import time
from typing import Any

from probstat.foundations import RandomStream

BLOCK = 64


def sample_block(index: int, stream: RandomStream) -> list[float]:
    """Return ``BLOCK`` uniform draws of the block stream."""
    rng = stream.generator()
    return [rng.random() for _ in range(BLOCK)]


def sample_block_slow_early(index: int, stream: RandomStream) -> list[float]:
    """Like :func:`sample_block` but early blocks finish last."""
    time.sleep(0.02 * max(0, 6 - index))
    return sample_block(index, stream)


def fail_at(index: int, stream: RandomStream, *, bad: int) -> list[float]:
    """Raise ``ValueError`` for block ``bad`` and sample otherwise."""
    if index == bad:
        raise ValueError(f"deliberate failure in block {index}")
    return sample_block(index, stream)


def crash_at(index: int, stream: RandomStream, *, bad: int) -> list[float]:
    """Kill the worker process for block ``bad``."""
    if index == bad:
        os._exit(3)
    return sample_block(index, stream)


def nan_block(index: int, stream: RandomStream) -> float:
    """Return a non-finite number."""
    return float("nan")


def object_block(index: int, stream: RandomStream) -> Any:
    """Return something that is not JSON data."""
    return {1, 2, 3}


def cpu_block(index: int, stream: RandomStream) -> float:
    """Return a CPU-bound pure-Python sum over a block stream."""
    rng = stream.generator()
    total = 0.0
    for _ in range(300_000):
        total += rng.random() ** 2
    return total
