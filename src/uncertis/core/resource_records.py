"""Wall time, traced Python memory and process memory of a call, as a record.

A benchmark that reports a time without saying how it was measured cannot be
compared with another one. :func:`measure_resources` runs a callable and
returns a :class:`ResourceRecord` that holds, next to the numbers, the method
that produced each of them:

- **Wall time**: ``time.perf_counter`` around the call. A callable is run
  ``warmup`` times first (not recorded) and then ``repeats`` times; every
  repeat is kept, with the median and the spread (maximum minus minimum).
- **Python allocations**: ``tracemalloc`` peak of one *additional* run of the
  callable, made after the timed runs because tracing slows Python code down;
  the figure is the peak above the traced size at the start of that run.
  Native buffers (a C library, a memory map) are not traced.
- **Process memory (RSS)**: the resident set of the process before the
  measurement, after it, and the peak of the process lifetime so far. Windows
  reads ``K32GetProcessMemoryInfo`` through ``ctypes`` (working set and peak
  working set), Linux reads ``VmRSS`` and ``VmHWM`` from ``/proc/self/status``
  and falls back to ``resource.getrusage`` (peak only). Where no source exists
  the value is ``None`` and the method says so; a missing number is never
  replaced by zero.

The record is plain data with a canonical JSON form and a SHA-256 digest
(through :func:`uncertis.core.canonical_json`). The digest of a record
with timings is of course not reproducible; it identifies *this* record.

Assumptions:
    The process peak (``VmHWM``, peak working set, ``ru_maxrss``) is a
    high-water mark of the whole process: it does not come down after a call
    and it includes memory allocated before the call. Use the difference of
    ``rss_before_bytes`` and ``rss_after_bytes`` and the tracemalloc peak to
    attribute memory to a call, and run a memory measurement in a fresh
    process when the peak matters.

Common pitfalls:
    - RSS counts pages the operating system has resident, in whole pages;
      freed memory is often not returned at once, so ``rss_after_bytes`` can
      stay high after the callable ends.
    - The wall times of a loaded machine are loose: no test or gate should
      assert a time bound tighter than "positive and finite".
    - A callable that raises propagates its exception; no record is made.

Experimental (unreleased; ADR-0447).

References:
    [REF-PYTHON-DATAMODEL]. No mathematical equation
    is evaluated.

"""

from __future__ import annotations

import math
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.evidence_records import canonical_json, sha256_digest

__all__ = [
    "RESOURCE_RECORD_SCHEMA_VERSION",
    "ResourceRecord",
    "RssSnapshot",
    "measure_resources",
    "rss_snapshot",
]

RESOURCE_RECORD_SCHEMA_VERSION = 1
"""Schema version written into every resource record."""

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class RssSnapshot:
    """Resident memory of the current process at one instant.

    Attributes:
        current_bytes: Resident set now, or ``None`` if the platform offers no
            reading of it.
        peak_bytes: Highest resident set of the process so far, or ``None``.
        method: How the numbers were read (``"windows:K32GetProcessMemoryInfo"``,
            ``"linux:/proc/self/status"``, ``"posix:getrusage"``,
            ``"unavailable"``).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    current_bytes: int | None
    peak_bytes: int | None
    method: str


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _rss_windows() -> RssSnapshot | None:
    """Read the working set through ``K32GetProcessMemoryInfo`` (Windows).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        """The ``PROCESS_MEMORY_COUNTERS_EX`` structure of the Windows API."""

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
            ("PrivateUsage", ctypes.c_size_t),
        )

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.K32GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    )
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb
    ):
        return None
    return RssSnapshot(
        int(counters.WorkingSetSize),
        int(counters.PeakWorkingSetSize),
        "windows:K32GetProcessMemoryInfo",
    )


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _rss_linux() -> RssSnapshot | None:
    """Read ``VmRSS`` and ``VmHWM`` from ``/proc/self/status`` (Linux).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    values: dict[str, int] = {}
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("VmRSS", "VmHWM"):
                    values[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    if "VmRSS" not in values:
        return None
    return RssSnapshot(values["VmRSS"], values.get("VmHWM"), "linux:/proc/self/status")


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _rss_posix_peak() -> RssSnapshot | None:
    """Read the peak resident set through ``resource.getrusage`` (POSIX).

    ``ru_maxrss`` is in kibibytes on Linux and in bytes on macOS.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    try:
        import resource
    except ImportError:
        return None
    usage = getattr(resource, "getrusage")(getattr(resource, "RUSAGE_SELF"))  # noqa: B009
    peak = int(usage.ru_maxrss)
    if sys.platform != "darwin":
        peak *= 1024
    return RssSnapshot(None, peak, "posix:getrusage")


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method("uncertis.rss_snapshot", operation="core.resources.resident_memory")
def rss_snapshot() -> RssSnapshot:
    """Return the resident memory of this process, with the method used.

    Returns:
        An :class:`RssSnapshot`. On a platform with no source both numbers are
        ``None`` and the method is ``"unavailable"``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    readers = (
        (_rss_windows,) if sys.platform == "win32" else (_rss_linux, _rss_posix_peak)
    )
    for reader in readers:
        try:
            snapshot = reader()
        except (OSError, AttributeError):
            snapshot = None
        if snapshot is not None:
            return snapshot
    return RssSnapshot(None, None, "unavailable")


@dataclass(frozen=True, slots=True)
class ResourceRecord:
    """The resources one callable used, with the way each was measured.

    Attributes:
        label: Name of the measured operation.
        repeats: Number of timed runs.
        warmup: Number of untimed runs before them.
        wall_seconds: Wall time of every timed run, in run order.
        wall_median_seconds: Median of ``wall_seconds``.
        wall_spread_seconds: Maximum minus minimum of ``wall_seconds``.
        tracemalloc_peak_bytes: Peak of Python-traced allocations above the
            traced size at the start of one extra run, or ``None`` if tracing
            was not requested.
        rss_before_bytes: Resident set before the first run (``None`` if
            unavailable).
        rss_after_bytes: Resident set after the last run (``None`` if
            unavailable).
        rss_peak_bytes: Process peak resident set after the last run (``None``
            if unavailable); a whole-process high-water mark.
        methods: Mapping (as sorted pairs) from quantity to the method that
            measured it: ``wall``, ``tracemalloc``, ``rss``.
        platform: ``platform.platform()`` text.
        python: Implementation and version (``CPython 3.12.1``).
        schema_version: Schema version of the record.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    label: str
    repeats: int
    warmup: int
    wall_seconds: tuple[float, ...]
    wall_median_seconds: float
    wall_spread_seconds: float
    tracemalloc_peak_bytes: int | None
    rss_before_bytes: int | None
    rss_after_bytes: int | None
    rss_peak_bytes: int | None
    methods: tuple[tuple[str, str], ...]
    platform: str
    python: str
    schema_version: int = RESOURCE_RECORD_SCHEMA_VERSION

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain data (lists and mappings).

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return {
            "schema_version": self.schema_version,
            "label": self.label,
            "repeats": self.repeats,
            "warmup": self.warmup,
            "wall_seconds": list(self.wall_seconds),
            "wall_median_seconds": self.wall_median_seconds,
            "wall_spread_seconds": self.wall_spread_seconds,
            "tracemalloc_peak_bytes": self.tracemalloc_peak_bytes,
            "rss_before_bytes": self.rss_before_bytes,
            "rss_after_bytes": self.rss_after_bytes,
            "rss_peak_bytes": self.rss_peak_bytes,
            "methods": dict(self.methods),
            "platform": self.platform,
            "python": self.python,
        }

    @_equation("EQ-MEAS-OBS-005")
    def to_json(self) -> str:
        """Return the canonical JSON text of the record.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.to_dict())

    @_equation("EQ-MEAS-OBS-005")
    def digest(self) -> str:
        """Return the SHA-256 digest of :meth:`to_json`.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return sha256_digest(self.to_json())


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _median(values: tuple[float, ...]) -> float:
    """Return the median of a non-empty tuple.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_scientific_method(
    "uncertis.measure_resources", operation="core.resources.resource_measurement"
)
def measure_resources(
    func: Callable[[], _T],
    *,
    label: str,
    repeats: int = 5,
    warmup: int = 1,
    trace_memory: bool = True,
) -> tuple[_T, ResourceRecord]:
    """Run ``func`` and return its last result and a :class:`ResourceRecord`.

    Order of the runs: ``warmup`` untimed runs, ``repeats`` timed runs without
    tracing, then (if ``trace_memory``) one more run under ``tracemalloc``. If
    ``tracemalloc`` is already running in the caller it is left running and
    only its peak is reset.

    Args:
        func: Callable with no argument. It is called ``warmup + repeats``
            times (one more with ``trace_memory``), so it must be repeatable.
        label: Non-empty name of the operation.
        repeats: Number of timed runs, a positive integer (the specification
            asks for at least five when timings are compared).
        warmup: Number of untimed runs, a non-negative integer.
        trace_memory: Whether to measure the traced Python peak.

    Returns:
        The result of the last run and the record.

    Raises:
        ValueError: If ``label`` is empty or a count is invalid.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    before = rss_snapshot()
    result: Any = None
    for _ in range(warmup):
        result = func()
    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - started)
    peak: int | None = None
    if trace_memory:
        already = tracemalloc.is_tracing()
        if already:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
        try:
            baseline = tracemalloc.get_traced_memory()[0]
            result = func()
            peak = max(0, tracemalloc.get_traced_memory()[1] - baseline)
        finally:
            if not already:
                tracemalloc.stop()
    after = rss_snapshot()
    wall = tuple(times)
    methods = (
        ("rss", after.method),
        ("tracemalloc", "tracemalloc peak of one extra run" if trace_memory else "off"),
        ("wall", "time.perf_counter, warmup runs excluded"),
    )
    if not all(math.isfinite(t) for t in wall):
        raise ValueError("a wall time is not finite")
    record = ResourceRecord(
        label=label,
        repeats=repeats,
        warmup=warmup,
        wall_seconds=wall,
        wall_median_seconds=_median(wall),
        wall_spread_seconds=max(wall) - min(wall),
        tracemalloc_peak_bytes=peak,
        rss_before_bytes=before.current_bytes,
        rss_after_bytes=after.current_bytes,
        rss_peak_bytes=after.peak_bytes,
        methods=methods,
        platform=platform.platform(),
        python=f"{platform.python_implementation()} {platform.python_version()}",
    )
    return result, record
