"""Bounded-memory streaming benchmark (ADR-0354).

Usage (from the repository root)::

    python benchmarks/streaming_memory.py                    # 1e5, 1e6, 1e7
    python benchmarks/streaming_memory.py --sizes 100000 --chunk 4096

A stream of ``N`` cheap scalar samples ``u = random()`` is consumed through a
chunked loop: every chunk (at most 65536 values) is generated as a list,
summarized by a fresh :class:`uncertis.stats.descriptive.RunningMoments` (of ``u``)
and a fresh :class:`uncertis.stats.descriptive.LogWeightAccumulator` (of
``log w = 40 (u - 0.5)``), merged into the running totals, and dropped. Only
one chunk is alive at a time, so the memory should not grow with ``N``.

Per size the script makes two passes with the same seed:

* a timed pass without any tracing, giving the wall time and the throughput;
* a pass under ``tracemalloc``, giving the peak of the traced Python
  allocations (``tracemalloc`` slows the loop; its time is recorded but is not
  the throughput).

On Windows the peak working set of the whole process (``PeakWorkingSetSize``)
is read after each size as well; it is a high-water mark of the process, so
it can only grow from one size to the next and includes the interpreter and
the imported modules. Nothing here is part of ``benchmarks/run.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Imported before any timer starts, so the first size does not pay for it.
from uncertis.stats.descriptive import (  # noqa: E402
    LogWeightAccumulator,
    RunningMoments,
)

SCHEMA = "streaming_memory/1"
MAX_CHUNK = 65536


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[100_000, 1_000_000, 10_000_000]
    )
    parser.add_argument("--chunk", type=int, default=MAX_CHUNK)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument(
        "--json", default=str(ROOT / "benchmarks/results/streaming_memory.json")
    )
    return parser.parse_args(argv)


def peak_working_set_bytes() -> int | None:
    """Return the peak working set of this process on Windows, else ``None``."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        """Layout of the Win32 ``PROCESS_MEMORY_COUNTERS`` record."""

        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    )
    ok = psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return int(counters.PeakWorkingSetSize) if ok else None


def consume(n: int, chunk: int, seed: int) -> dict[str, Any]:
    """Stream ``n`` samples through chunked accumulators and return the summary."""
    rng = random.Random(seed)
    moments = RunningMoments()
    weights = LogWeightAccumulator()
    remaining = n
    first_chunk_seconds = None
    started = time.perf_counter()
    while remaining > 0:
        size = min(chunk, remaining)
        draws = [rng.random() for _ in range(size)]
        moments = moments.merge(RunningMoments(draws))
        weights = weights.merge(LogWeightAccumulator([40.0 * (u - 0.5) for u in draws]))
        remaining -= size
        if first_chunk_seconds is None:
            first_chunk_seconds = time.perf_counter() - started
    summary: dict[str, Any] = {
        "count": moments.count,
        "mean": moments.mean,
        "variance": moments.variance(),
        "log_total_weight": weights.log_total_weight,
        "effective_sample_size": weights.effective_sample_size,
        "max_normalized_weight": weights.max_normalized_weight,
        "first_chunk_seconds": first_chunk_seconds,
    }
    text = " ".join(
        float(summary[k]).hex()
        for k in (
            "count",
            "mean",
            "variance",
            "log_total_weight",
            "effective_sample_size",
            "max_normalized_weight",
        )
    )
    summary["digest"] = hashlib.sha256(text.encode()).hexdigest()
    return summary


def run_size(n: int, chunk: int, seed: int) -> dict[str, Any]:
    """Time one size untraced, then measure its tracemalloc peak."""
    started = time.perf_counter()
    plain = consume(n, chunk, seed)
    wall = time.perf_counter() - started
    tracemalloc.start()
    started = time.perf_counter()
    traced = consume(n, chunk, seed)
    traced_wall = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if traced["digest"] != plain["digest"]:
        raise RuntimeError("the traced pass gave a different result")
    return {
        "n": n,
        "chunk": chunk,
        "wall_seconds": wall,
        "samples_per_second": n / wall,
        "first_chunk_seconds": plain["first_chunk_seconds"],
        "traced_wall_seconds": traced_wall,
        "tracemalloc_peak_bytes": peak,
        "tracemalloc_peak_mib": peak / 2**20,
        "process_peak_working_set_bytes_after": peak_working_set_bytes(),
        "result_digest": plain["digest"],
        "mean": plain["mean"],
        "variance": plain["variance"],
        "effective_sample_size": plain["effective_sample_size"],
    }


def main(argv: list[str]) -> int:
    """Run the benchmark and write the JSON."""
    arguments = parse_arguments(argv)
    if not 1 <= arguments.chunk <= MAX_CHUNK:
        print(f"--chunk must lie in [1, {MAX_CHUNK}]", file=sys.stderr)
        return 2
    baseline = peak_working_set_bytes()
    records = []
    for n in sorted(arguments.sizes):
        record = run_size(n, arguments.chunk, arguments.seed)
        records.append(record)
        print(
            f"n={n:>10}  wall={record['wall_seconds']:8.2f} s  "
            f"{record['samples_per_second']:10.0f} samples/s  "
            f"tracemalloc peak={record['tracemalloc_peak_mib']:7.3f} MiB"
        )
    document = {
        "schema": SCHEMA,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": arguments.seed,
        "chunk": arguments.chunk,
        "process_peak_working_set_bytes_at_start": baseline,
        "records": records,
    }
    path = Path(arguments.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
