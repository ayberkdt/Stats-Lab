"""Top-level block tasks for the block timeout tests.

Process workers are spawned, so a task must be importable by name in the
worker; these functions therefore live in a module of their own.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any

from probstat.foundations import RandomStream

# These tasks do not import ``parallel_executor_tasks``: that module pulls in
# ``probstat.statistics``, which would make every spawned worker start about
# half a second later.
BLOCK = 64
# Identifies this worker process even if the operating system reuses its id.
TOKEN = uuid.uuid4().hex


def sample_block(index: int, stream: RandomStream) -> list[float]:
    """Return ``BLOCK`` uniform draws of the block stream."""
    rng = stream.generator()
    return [rng.random() for _ in range(BLOCK)]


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


def exit_block(index: int, stream: RandomStream) -> int:
    """Raise ``SystemExit`` in block 1."""
    if index == 1:
        raise SystemExit(2)
    return index


def flaky_once(
    index: int, stream: RandomStream, *, bad: int, marks: str
) -> list[float]:
    """Raise ``OSError`` in the first attempt of block ``bad``."""
    if index == bad:
        taken = sum(1 for n in os.listdir(marks) if n.startswith(f"b{index}_"))
        open(os.path.join(marks, f"b{index}_{taken}"), "w").close()
        if taken == 0:
            stream.generator().random()
            raise OSError(f"transient failure of block {index}")
    return sample_block(index, stream)


def stuck(
    index: int,
    stream: RandomStream,
    *,
    bad: tuple[int, ...],
    marks: str,
    stuck_first: int,
    seconds: float = 120.0,
) -> list[float]:
    """Sleep ``seconds`` in the first ``stuck_first`` attempts of blocks ``bad``.

    Attempts are counted by marker files in ``marks``, so the count survives a
    worker process that is terminated, and the process id of every attempt is
    stored with a random token in ``pid<block>_<attempt>`` so that a test can tell
    the workers of two attempts apart even if a process id is reused.
    """
    if index in bad:
        taken = sum(1 for n in os.listdir(marks) if n.startswith(f"b{index}_"))
        open(os.path.join(marks, f"b{index}_{taken}"), "w").close()
        with open(os.path.join(marks, f"pid{index}_{taken}"), "w") as handle:
            handle.write(f"{os.getpid()}:{TOKEN}")
        if taken < stuck_first:
            time.sleep(seconds)
    return sample_block(index, stream)


def slow_ok(index: int, stream: RandomStream, *, seconds: float) -> list[float]:
    """Sleep ``seconds`` and then return the ordinary block result."""
    time.sleep(seconds)
    return sample_block(index, stream)


def lock_result(index: int, stream: RandomStream) -> Any:
    """Return an object that cannot be pickled (a lock)."""
    return threading.Lock()
