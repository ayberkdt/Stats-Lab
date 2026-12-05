"""Top-level block tasks for the parallel executor tests.

Process pools use the spawn start method, so a task must be importable by
name in the worker; these functions therefore live in a module of their own.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from uncertis.foundations import RandomStream
from uncertis.statistics import RunningMoments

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


def _wait_for(path: str) -> None:
    """Poll until ``path`` exists (the gate that orders the processes)."""
    end = time.monotonic() + 60.0
    while not os.path.exists(path):
        if time.monotonic() > end:
            raise TimeoutError(path)
        time.sleep(0.005)


def gated_crash_after_finish(index: int, stream: RandomStream, *, gate: str) -> Any:
    """Block 0 returns at once; block 1 dies only after ``gate`` exists."""
    if index == 1:
        _wait_for(gate)
        os._exit(5)
    return [float(index)]


def gated_attribution(
    index: int, stream: RandomStream, *, started: str, never: str
) -> Any:
    """Block 1 announces itself and waits; block 2 dies once block 1 runs."""
    if index == 1:
        open(started, "w").close()
        _wait_for(never)
        return [1.0]
    if index == 2:
        _wait_for(started)
        os._exit(7)
    return [0.0]


def exit_block(index: int, stream: RandomStream) -> int:
    """Raise ``SystemExit`` in block 1."""
    if index == 1:
        raise SystemExit(2)
    return index


def moments_block(index: int, stream: RandomStream) -> RunningMoments:
    """Return the running moments of one block of draws."""
    return RunningMoments(sample_block(index, stream))


def flaky(
    index: int,
    stream: RandomStream,
    *,
    bad: tuple[int, ...],
    marks: str,
    fails: int,
    error: str = "OSError",
) -> list[float]:
    """Fail the first ``fails`` attempts of the blocks in ``bad``.

    Attempts are counted by files in ``marks``, so the count survives a worker
    process. A failing attempt first draws from its stream, to show that the
    retry does not continue a used stream.
    """
    if index in bad:
        taken = sum(1 for n in os.listdir(marks) if n.startswith(f"b{index}_"))
        open(os.path.join(marks, f"b{index}_{taken}"), "w").close()
        if taken < fails:
            stream.generator().random()
            kinds = {
                "OSError": OSError,
                "TypeError": TypeError,
                "ValueError": ValueError,
            }
            raise kinds[error](f"transient failure of block {index}, try {taken + 1}")
    return sample_block(index, stream)


def interrupt_block(index: int, stream: RandomStream) -> int:
    """Raise ``KeyboardInterrupt`` in block 1."""
    if index == 1:
        raise KeyboardInterrupt
    return index


def report_thread_cap(index: int, stream: RandomStream) -> str | None:
    """Return the ``OMP_NUM_THREADS`` value this worker process sees."""
    return os.environ.get("OMP_NUM_THREADS")


def index_block(index: int, stream: RandomStream) -> int:
    """Return the block index (a hashable result)."""
    return index


def flaky_index(
    index: int, stream: RandomStream, *, bad: tuple[int, ...], marks: str, fails: int
) -> int:
    """Like :func:`flaky` but return the block index."""
    flaky(index, stream, bad=bad, marks=marks, fails=fails)
    return index


def dict_block(index: int, stream: RandomStream) -> dict[str, int]:
    """Return a dict with the digit-string key ``"3"`` in every block."""
    return {"3": 1, "w": index}


class TwoArgError(OSError):
    """An error that pickles but cannot be unpickled (two-argument init)."""

    def __init__(self, a: str, b: str) -> None:
        """Store both parts in the message."""
        super().__init__(a + b)


class LockedError(OSError):
    """An error that cannot be pickled (it holds a lock)."""

    def __init__(self, msg: str) -> None:
        """Keep a lock so that pickling fails."""
        super().__init__(msg)
        self.lock = threading.Lock()


def hard_error(
    index: int, stream: RandomStream, *, kind: str, marks: str, fails: int = 1
) -> list[float]:
    """Raise an OSError subclass that cannot cross a process boundary."""
    if index == 1:
        taken = sum(1 for n in os.listdir(marks) if n.startswith("b1_"))
        open(os.path.join(marks, f"b1_{taken}"), "w").close()
        if taken < fails:
            if kind == "LockedError":
                raise LockedError("transient")
            raise TwoArgError("trans", "ient")
    return sample_block(index, stream)


def flaky_nan(index: int, stream: RandomStream, *, marks: str) -> Any:
    """Fail once in block 1 with OSError, then return NaN there."""
    if index == 1:
        taken = sum(1 for n in os.listdir(marks) if n.startswith("b1_"))
        open(os.path.join(marks, f"b1_{taken}"), "w").close()
        if taken == 0:
            raise OSError("once")
        return float("nan")
    return sample_block(index, stream)
