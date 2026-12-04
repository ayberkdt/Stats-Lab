"""Indexed block streams and a deterministic executor with checkpoints.

A study of ``N`` samples is cut into fixed *logical blocks* of ``B`` samples.
The cut depends only on ``N`` and ``B``, never on the number of workers or on
how blocks are handed to them. Block ``i`` draws from
``RandomStream(derive_seed(root, "block", i))`` [EQ-RNG-SPLITMIX-001], so the
samples of a block are the same bytes under any executor, any worker count and
any completion order. This is a new, versioned stream rule; the legacy
single-stream and :class:`~probstat.foundations.SeedLineage` seeds are not
touched.

:func:`run_blocks` runs ``task(block_index, stream)`` for every block on a
serial loop, a thread pool or a spawn-context process pool, returns the results
in block order, and optionally reduces them with a fixed pairwise merge tree
(:func:`merge_tree`), so that a floating-point reduction does not depend on
which block finished first. With a ``checkpoint`` path each completed block is
recorded in a JSON manifest that is rewritten through a temporary file in the
same directory (``fsync``, then ``os.replace``; the replace is atomic on POSIX,
is not documented as atomic on Windows, and the directory is not ``fsync``-ed);
a later call with the same settings reruns only the blocks that are missing.
One checkpoint file must not be used by two concurrent runs.

Three opt-in additions keep every default call unchanged (ADR-0359). With
``retries=n`` a block that raised one of the declared ``retry_on`` types is
rerun, at most ``n`` times, from its original stream, so a block that succeeds
on a retry returns the same bytes as a first-time success; every attempt is
recorded. With ``cancel`` (a :class:`CancelToken` or a callable), checked
before each block is started, a run stops cleanly and raises
:class:`BlockRunCancelled`, which lists the finished and the unfinished
blocks and never carries a reduced total. :func:`checkpoint_status` reads a
manifest and reports its finished blocks, its gaps, duplicate ids and any
temporary files exactly.

Limits stated here and not hidden: results must be plain JSON data when a
checkpoint is used (``NaN`` and infinity are refused) and are then returned in
their JSON-decoded form, tuples becoming lists, for computed and resumed blocks
alike; the manifest is rewritten in full for every block, so the total cost of
a checkpointed run grows quadratically with the number of blocks; a retry or a
cancellation never interrupts a running block (there is no timeout and no
worker is killed), and there is no delay between retries; the process mode
needs a picklable callable that a spawned worker can import (a function defined
in ``__main__`` under ``-c``, a REPL or a notebook is pickled but cannot be
imported, and then the pool breaks) and never falls back to another executor.

Experimental (unreleased; ADR-0350, ADR-0359).

References:
    [REF-STEELE-LEA-FLOOD-2014], [EQ-RNG-SPLITMIX-001], [EQ-RNG-BLOCK-001].

"""

from __future__ import annotations

import contextlib
import glob
import json
import multiprocessing
import os
import pickle
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from probstat.foundations.evidence_records import canonical_json, sha256_digest
from probstat.foundations.random_streams import RandomStream, derive_seed

__all__ = [
    "BLOCK_RNG_RULE",
    "CHECKPOINT_SCHEMA_VERSION",
    "THREAD_CAP_VARIABLES",
    "BlockAttempt",
    "BlockExecutionError",
    "BlockRun",
    "BlockRunCancelled",
    "CancelToken",
    "CheckpointError",
    "CheckpointStatus",
    "block_ranges",
    "block_seed",
    "block_stream",
    "checkpoint_status",
    "merge_tree",
    "run_blocks",
]

T = TypeVar("T")

CHECKPOINT_SCHEMA_VERSION = 1
BLOCK_RNG_RULE = "splitmix64-derive_seed(root,'block',index)-v1"
_EXECUTORS = ("serial", "thread", "process")
_REPLACE_ATTEMPTS = 6
_REPLACE_BACKOFF = 0.02
_MESSAGE_LIMIT = 500
THREAD_CAP_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


class BlockExecutionError(RuntimeError):
    """A block raised an exception, or the process pool broke.

    Attributes:
        block_index: Index of the failed block (lowest index if several
            blocks raised), or ``None`` if the process pool broke because a
            worker died: then the crashing block cannot be identified and
            ``in_flight`` lists the blocks that were running.
        completed: Results of the blocks that finished before the run
            stopped, keyed by block index; with a checkpoint these are also
            stored there.
        in_flight: Blocks that were running when the pool broke (empty
            otherwise); they are lost and not recorded.
        attempts: Every attempt recorded before the stop when ``retries`` was
            positive (empty otherwise).

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    def __init__(
        self,
        block_index: int | None,
        message: str,
        completed: dict[int, Any],
        in_flight: tuple[int, ...] = (),
        attempts: tuple[BlockAttempt, ...] = (),
    ) -> None:
        """Store the failed index and the finished results.

        Args:
            block_index: Index of the failed block, or ``None`` for a broken
                pool.
            message: Text of the underlying failure.
            completed: Results finished before the stop.
            in_flight: Blocks running when a pool broke.
            attempts: Attempts recorded so far (retry runs only).

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        if block_index is None:
            text = (
                f"process pool broke (a worker died); blocks in flight were "
                f"{list(in_flight)} and the crashing block cannot be identified: "
                f"{message}"
            )
        else:
            text = f"block {block_index} failed: {message}"
        super().__init__(text)
        self.block_index = block_index
        self.completed = completed
        self.in_flight = in_flight
        self.attempts = attempts


class CheckpointError(ValueError):
    """A checkpoint is damaged, belongs to another run, or cannot be written.

    Attributes:
        completed: For a failed write during a run, the results that are in
            the file (the block whose write failed is not included), keyed by
            block index; empty when the error comes from reading a
            checkpoint.

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    completed: dict[int, Any]

    def __init__(self, message: str, completed: dict[int, Any] | None = None) -> None:
        """Store the message and any finished results.

        Args:
            message: Text of the failure.
            completed: Results finished before the failure, if any.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        super().__init__(message)
        self.completed = {} if completed is None else completed


@dataclass(frozen=True, slots=True)
class BlockRun:
    """Outcome of :func:`run_blocks`.

    Attributes:
        results: Block results in block order.
        reduced: Result of the merge tree, or ``None`` if no combine function
            was given.
        n_blocks: Number of logical blocks.
        executor: ``"serial"``, ``"thread"`` or ``"process"``.
        workers: Worker count used.
        root_seed: Root seed of the block streams.
        rng_rule: Name of the block stream rule.
        computed: Block indices computed in this call, ascending.
        resumed: Block indices read from the checkpoint, ascending.
        block_digests: SHA-256 digest of each block result (canonical JSON),
            in block order, or ``None`` if a result is not plain JSON data and
            no checkpoint was used.
        attempts: Attempts recorded by a run with ``retries > 0`` or a
            ``cancel`` argument, oldest first, including those read from the
            manifest of an earlier call; empty otherwise.
        thread_caps: The thread-cap environment variables (see
            ``THREAD_CAP_VARIABLES``) that were set in the calling process,
            with their values; empty if none is set.
        recovered_from: File name of the temporary file whose complete
            manifest was adopted because the manifest itself was missing, or
            ``None``.

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    results: tuple[Any, ...]
    reduced: Any
    n_blocks: int
    executor: str
    workers: int
    root_seed: int
    rng_rule: str
    computed: tuple[int, ...]
    resumed: tuple[int, ...]
    block_digests: tuple[str, ...] | None
    attempts: tuple[BlockAttempt, ...] = ()
    thread_caps: dict[str, str] = field(default_factory=dict)
    recovered_from: str | None = None


@dataclass(frozen=True, slots=True)
class BlockAttempt:
    """One attempt to run a block, as recorded by a retrying run.

    Attributes:
        block: Block index.
        attempt: Attempt number, 1 for the first attempt of the call.
        outcome: ``"failed"`` or ``"ok"``. An ``"ok"`` record is written only
            for a block that had failed before in the same call.
        error_type: Name of the exception class, or ``None`` for ``"ok"``.
        message: Text of the exception, or an empty string for ``"ok"``.

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    block: int
    attempt: int
    outcome: str
    error_type: str | None
    message: str


class BlockRunCancelled(RuntimeError):
    """A run was cancelled before every block finished.

    The run is incomplete by construction: no reduced total is attached, and
    ``complete`` is always ``False``. With a checkpoint, the finished blocks are
    in the manifest and a later call with the same settings runs only the
    ``unfinished`` ones.

    Attributes:
        n_blocks: Number of logical blocks of the run.
        finished: Indices of the blocks with a result, ascending.
        unfinished: Indices of the blocks without a result, ascending.
        completed: Results of the finished blocks keyed by block index (JSON
            decoded when a checkpoint is used).
        attempts: Attempts recorded so far (see :class:`BlockAttempt`).
        complete: Always ``False``.

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    complete = False

    def __init__(
        self,
        n_blocks: int,
        completed: dict[int, Any],
        attempts: tuple[BlockAttempt, ...] = (),
    ) -> None:
        """Store the finished and unfinished block lists.

        Args:
            n_blocks: Number of logical blocks.
            completed: Results of the finished blocks.
            attempts: Attempts recorded so far.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        self.n_blocks = n_blocks
        self.completed = dict(sorted(completed.items()))
        self.finished = tuple(self.completed)
        self.unfinished = tuple(i for i in range(n_blocks) if i not in completed)
        self.attempts = attempts
        super().__init__(
            f"run cancelled: {len(self.finished)} of {n_blocks} blocks finished; "
            f"unfinished blocks {list(self.unfinished)}; the result is incomplete"
        )


class CancelToken:
    """A thread-safe flag that asks a run to stop between blocks.

    Pass the token as ``cancel=token`` to :func:`run_blocks` and call
    :meth:`cancel` from another thread, a signal handler or a callback. The
    token is read in the calling process only, never in a worker.

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    def __init__(self) -> None:
        """Create a token that is not cancelled.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        self._event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation; it cannot be undone.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        self._event.set()

    def is_set(self) -> bool:
        """Return whether cancellation was requested.

        Returns:
            ``True`` once :meth:`cancel` was called.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        return self._event.is_set()


@dataclass(frozen=True, slots=True)
class CheckpointStatus:
    """What a checkpoint file contains, read without running anything.

    Attributes:
        path: The manifest path.
        n_blocks: Number of logical blocks the manifest was written for.
        finished: Block indices with a result in the manifest, ascending.
        gaps: Indices in ``range(n_blocks)`` with no result, ascending.
        attempts: Attempts stored in the manifest, oldest first.
        thread_caps: Thread-cap variables stored in the manifest.
        temp_files: Names of ``<manifest>.*.tmp`` files next to it, sorted
            (leftovers of an interrupted write).

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    path: str
    n_blocks: int
    finished: tuple[int, ...]
    gaps: tuple[int, ...]
    attempts: tuple[BlockAttempt, ...]
    thread_caps: dict[str, str]
    temp_files: tuple[str, ...]


def _check_count(value: object, name: str, minimum: int) -> int:
    """Return an integer that is at least ``minimum``.

    Args:
        value: Candidate integer.
        name: Name used in the message.
        minimum: Smallest allowed value.

    Returns:
        The integer.

    Raises:
        ValueError: If the value is not an integer of at least ``minimum``.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].
        No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def block_ranges(n_samples: int, block_size: int) -> tuple[tuple[int, int], ...]:
    """Cut ``n_samples`` into fixed logical blocks of ``block_size``.

    Args:
        n_samples: Non-negative number of samples.
        block_size: Positive size of every block except possibly the last.

    Returns:
        Half-open ``(start, stop)`` index pairs; the last block holds the
        remainder. The cut does not depend on any worker count.

    Raises:
        ValueError: If an argument is not an integer in range.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-BLOCK-001].

    """
    n = _check_count(n_samples, "n_samples", 0)
    size = _check_count(block_size, "block_size", 1)
    return tuple((start, min(start + size, n)) for start in range(0, n, size))


def block_seed(root_seed: int, block_index: int) -> int:
    """Return the seed of logical block ``block_index``.

    Args:
        root_seed: Non-negative root seed.
        block_index: Non-negative integer block index.

    Returns:
        ``derive_seed(root_seed, "block", block_index)``.

    Raises:
        TypeError: If the root seed or the block index is not an integer
            (a text or boolean index would address no logical block).
        ValueError: If the root seed or the index is negative.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-SPLITMIX-001], [REF-STEELE-LEA-FLOOD-2014].

    """
    if isinstance(block_index, bool) or not isinstance(block_index, int):
        raise TypeError("block_index must be an integer")
    return derive_seed(root_seed, "block", block_index)


def block_stream(root_seed: int, block_index: int) -> RandomStream:
    """Return the random stream of logical block ``block_index``.

    Args:
        root_seed: Non-negative root seed.
        block_index: Non-negative block index.

    Returns:
        ``RandomStream(block_seed(root_seed, block_index))``.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-SPLITMIX-001], [REF-STEELE-LEA-FLOOD-2014].

    """
    return RandomStream(block_seed(root_seed, block_index))


def merge_tree(items: Sequence[T], combine: Callable[[T, T], T]) -> T:
    """Reduce ``items`` with a fixed pairwise merge tree.

    Level by level, items ``(0, 1)``, ``(2, 3)``, ... are combined and an odd
    last item is carried up unchanged, so the association of a floating-point
    ``combine`` depends only on the number of items.

    Args:
        items: Non-empty sequence in canonical (block) order.
        combine: Function of two items, called as ``combine(left, right)``
            with the earlier block on the left.

    Returns:
        The single reduced item.

    Raises:
        ValueError: If ``items`` is empty.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-BLOCK-001].

    """
    if len(items) == 0:
        raise ValueError("merge_tree needs at least one item")
    level = list(items)
    while len(level) > 1:
        merged = [combine(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            merged.append(level[-1])
        level = merged
    return level[0]


def _call_block(task: Callable[[int, RandomStream], Any], index: int, root: int) -> Any:
    """Run one block; this top-level function is what a worker executes.

    Args:
        task: The block task.
        index: Block index.
        root: Root seed.

    Returns:
        The task result.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    return task(index, block_stream(root, index))


def _jsonable(result: Any, index: int) -> Any:
    """Return ``result`` as JSON-decoded plain data.

    Args:
        result: Block result.
        index: Block index for the message.

    Returns:
        The decoded canonical JSON of the result.

    Raises:
        TypeError: If the result is not plain JSON data.
        ValueError: If a number is not finite.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    try:
        return json.loads(canonical_json(result))
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"result of block {index} cannot be checkpointed: it must be plain "
            f"finite JSON data ({exc})"
        ) from exc


def _write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` by ``text`` through a temporary file in its directory.

    The temporary file is flushed and ``fsync``-ed, then ``os.replace`` swaps
    it in; that swap is atomic on POSIX and not documented as atomic on
    Windows, and the directory itself is not ``fsync``-ed, so after a power
    loss the previous manifest may come back (it is still valid). On Windows
    ``os.replace`` fails with ``PermissionError`` while another handle (a
    reader, a scanner, a second run) holds the file; the swap is retried a few
    times with a short backoff before the failure is reported.

    Args:
        path: Target file.
        text: UTF-8 content.

    Raises:
        CheckpointError: If the file cannot be written or replaced; the
            message names the path.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    tmp = ""
    try:
        fd, tmp = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        attempts = _REPLACE_ATTEMPTS if sys.platform == "win32" else 1
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(_REPLACE_BACKOFF * 2**attempt)
    except OSError as exc:
        if tmp:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise CheckpointError(
            f"cannot write checkpoint {path}: {type(exc).__name__}: {exc}"
        ) from exc
    except BaseException:
        if tmp:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise


def _manifest_text(
    header: dict[str, Any],
    blocks: dict[int, tuple[str, Any]],
    extras: dict[str, Any] | None = None,
) -> str:
    """Return the manifest JSON text with its self digest.

    Args:
        header: Run settings stored in the manifest.
        blocks: Mapping from block index to ``(digest, result)``.
        extras: Optional further top-level fields (attempt records, thread
            caps); they are covered by the digest but never compared on
            resume. ``None`` or empty leaves the text exactly as before.

    Returns:
        JSON text; ``manifest_digest`` covers every other field.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    body = dict(header)
    body["blocks"] = {
        str(i): {"digest": blocks[i][0], "result": blocks[i][1]} for i in sorted(blocks)
    }
    if extras:
        body.update(extras)
    body["manifest_digest"] = sha256_digest(canonical_json(body))
    return canonical_json(body)


class _DuplicateKeys(ValueError):
    """A JSON object repeated a key (the keys are in ``keys``).

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    def __init__(self, keys: list[str]) -> None:
        """Store the repeated keys.

        Args:
            keys: Keys that occurred more than once, in order of detection.

        References:
            No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

        """
        super().__init__(f"duplicate keys {keys}")
        self.keys = keys


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a dict from JSON pairs and refuse a repeated key.

    Args:
        pairs: Key and value pairs of one JSON object, in file order.

    Returns:
        The dict.

    Raises:
        _DuplicateKeys: If a key occurs twice.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    out: dict[str, Any] = {}
    repeated: list[str] = []
    for key, value in pairs:
        if key in out:
            repeated.append(key)
        out[key] = value
    if repeated:
        raise _DuplicateKeys(repeated)
    return out


def _parse_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest file and check that it is intact.

    Args:
        path: Manifest file.

    Returns:
        The decoded manifest without its ``manifest_digest`` field.

    Raises:
        CheckpointError: If the file is unreadable, not a JSON object, has a
            repeated key (a block id listed twice is named exactly), or fails
            its manifest digest.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    try:
        doc = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except _DuplicateKeys as exc:
        if all(k.isdigit() for k in exc.keys):
            ids = sorted({int(k) for k in exc.keys})
            raise CheckpointError(
                f"checkpoint {path} lists block ids {ids} more than once"
            ) from exc
        raise CheckpointError(
            f"checkpoint {path} repeats the fields {sorted(set(exc.keys))}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"checkpoint {path} is unreadable: {exc}") from exc
    if not isinstance(doc, dict):
        raise CheckpointError(f"checkpoint {path} is not a JSON object")
    claimed = doc.pop("manifest_digest", None)
    try:
        actual = sha256_digest(canonical_json(doc))
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"checkpoint {path} is malformed: {exc}") from exc
    if claimed != actual:
        raise CheckpointError(f"checkpoint {path} fails its manifest digest")
    return doc


def _doc_blocks(
    path: Path, doc: dict[str, Any], n_blocks: int
) -> dict[int, tuple[str, Any]]:
    """Validate the block table of a parsed manifest.

    Args:
        path: Manifest file, for messages.
        doc: Parsed manifest from :func:`_parse_manifest`.
        n_blocks: Number of logical blocks.

    Returns:
        Mapping from block index to ``(digest, result)``.

    Raises:
        CheckpointError: If the table is missing or malformed, a key is not a
            canonical index in range, or a block fails its digest.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    raw = doc.get("blocks")
    if not isinstance(raw, dict):
        raise CheckpointError(f"checkpoint {path} has no block table")
    blocks: dict[int, tuple[str, Any]] = {}
    for key, entry in raw.items():
        try:
            index = int(key)
        except ValueError as exc:
            raise CheckpointError(f"checkpoint block key {key!r} invalid") from exc
        if str(index) != key or not 0 <= index < n_blocks:
            raise CheckpointError(f"checkpoint block {key!r} is out of range")
        if not isinstance(entry, dict) or set(entry) != {"digest", "result"}:
            raise CheckpointError(f"checkpoint block {index} is malformed")
        if sha256_digest(canonical_json(entry["result"])) != entry["digest"]:
            raise CheckpointError(f"checkpoint block {index} fails its digest")
        blocks[index] = (entry["digest"], entry["result"])
    return blocks


def _doc_extras(
    path: Path, doc: dict[str, Any]
) -> tuple[tuple[BlockAttempt, ...], dict[str, str]]:
    """Read the optional attempt records and thread caps of a manifest.

    Args:
        path: Manifest file, for messages.
        doc: Parsed manifest.

    Returns:
        The stored attempts (oldest first) and thread caps; both empty for a
        manifest written without them.

    Raises:
        CheckpointError: If either field is present but malformed.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    attempts: list[BlockAttempt] = []
    for raw in doc.get("attempts", []):
        ok = (
            isinstance(raw, dict)
            and set(raw) == {"block", "attempt", "outcome", "error_type", "message"}
            and type(raw["block"]) is int
            and type(raw["attempt"]) is int
            and raw["outcome"] in ("failed", "ok")
            and (raw["error_type"] is None or isinstance(raw["error_type"], str))
            and isinstance(raw["message"], str)
        )
        if not ok:
            raise CheckpointError(f"checkpoint {path} has a malformed attempt record")
        attempts.append(BlockAttempt(**raw))
    caps = doc.get("thread_caps", {})
    if not isinstance(caps, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in caps.items()
    ):
        raise CheckpointError(f"checkpoint {path} has malformed thread caps")
    return tuple(attempts), dict(caps)


def _read_manifest(
    path: Path, header: dict[str, Any], n_blocks: int
) -> tuple[dict[int, tuple[str, Any]], tuple[BlockAttempt, ...], dict[str, str]]:
    """Read a checkpoint of this run: blocks, attempts and thread caps.

    Args:
        path: Manifest file.
        header: Settings of the present run, to compare with the file.
        n_blocks: Number of logical blocks.

    Returns:
        Blocks as ``(digest, result)`` by index, the stored attempts and the
        stored thread caps.

    Raises:
        CheckpointError: As :func:`_load_manifest`, and for a repeated key or
            a malformed attempt record.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    doc = _parse_manifest(path)
    for key, expected in header.items():
        found = doc.get(key)
        if found != expected or type(found) is not type(expected):
            raise CheckpointError(
                f"checkpoint {path} differs in {key!r}: file has "
                f"{found!r}, this run has {expected!r}"
            )
    blocks = _doc_blocks(path, doc, n_blocks)
    attempts, caps = _doc_extras(path, doc)
    return blocks, attempts, caps


def _load_manifest(
    path: Path, header: dict[str, Any], n_blocks: int
) -> dict[int, tuple[str, Any]]:
    """Read and validate a checkpoint written by an earlier call.

    Args:
        path: Manifest file.
        header: Settings of the present run, to compare with the file.
        n_blocks: Number of logical blocks.

    Returns:
        Mapping from block index to ``(digest, result)``.

    Raises:
        CheckpointError: If the file is unreadable, malformed, damaged
            (digest mismatch; the digests are unkeyed, so they do not detect
            a deliberate forgery), lists a block id twice, or belongs to a
            different run.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    return _read_manifest(path, header, n_blocks)[0]


def _temp_files(path: Path) -> list[Path]:
    """Return the ``<manifest>.*.tmp`` files next to a manifest.

    Args:
        path: Manifest file.

    Returns:
        The files, sorted by name.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    pattern = glob.escape(path.name) + ".*.tmp"
    return sorted(f for f in path.parent.glob(pattern) if f.is_file())


def _adopt_temp(path: Path, header: dict[str, Any], n_blocks: int) -> str | None:
    """Recover a manifest from a complete temporary file when it is missing.

    A killed writer can leave the target absent (on Windows the replace is not
    atomic) beside a temporary file that was flushed and ``fsync``-ed in full.
    Among the temporary files that pass every check of a resume (digest,
    settings, blocks) the one with the most blocks is written to ``path``
    and removed; other temporary files are left alone.

    Args:
        path: Manifest path that does not exist.
        header: Settings of the present run.
        n_blocks: Number of logical blocks.

    Returns:
        The name of the adopted file, or ``None`` if there was none.

    Raises:
        CheckpointError: If the adopted text cannot be written to ``path``.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    best: tuple[int, float, str] | None = None
    best_file: Path | None = None
    for tmp in _temp_files(path):
        try:
            blocks, _, _ = _read_manifest(tmp, header, n_blocks)
            key = (len(blocks), tmp.stat().st_mtime, tmp.name)
        except (CheckpointError, OSError):
            continue
        if best is None or key > best:
            best, best_file = key, tmp
    if best_file is None:
        return None
    _write_atomic(path, best_file.read_text(encoding="utf-8"))
    with contextlib.suppress(OSError):
        best_file.unlink()
    return best_file.name


def checkpoint_status(path: str | os.PathLike[str]) -> CheckpointStatus:
    """Report what a checkpoint holds, without running or changing anything.

    Every block is checked against its digest, the manifest against its own
    digest, and the table against duplicate ids and out-of-range ids. The gaps
    are the indices of ``range(n_blocks)`` that have no result.

    Args:
        path: Manifest file.

    Returns:
        A :class:`CheckpointStatus`; ``temp_files`` lists any leftover
        ``<manifest>.*.tmp`` files (an interrupted write).

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged, lists a
            block id twice or has no valid block count. The message names the
            ids.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-BLOCK-001].

    """
    target = Path(path)
    doc = _parse_manifest(target)
    n_blocks = doc.get("n_blocks")
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 0:
        raise CheckpointError(f"checkpoint {target} has no valid block count")
    blocks = _doc_blocks(target, doc, n_blocks)
    attempts, caps = _doc_extras(target, doc)
    finished = tuple(sorted(blocks))
    return CheckpointStatus(
        path=str(target),
        n_blocks=n_blocks,
        finished=finished,
        gaps=tuple(i for i in range(n_blocks) if i not in blocks),
        attempts=attempts,
        thread_caps=caps,
        temp_files=tuple(f.name for f in _temp_files(target)),
    )


def _thread_caps() -> dict[str, str]:
    """Return the thread-cap environment variables that are set.

    Returns:
        Mapping from variable name (see ``THREAD_CAP_VARIABLES``) to its
        value, for the variables present in ``os.environ``. Nothing is set or
        changed.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    return {n: os.environ[n] for n in THREAD_CAP_VARIABLES if n in os.environ}


def _check_retry_on(retry_on: object) -> tuple[type[Exception], ...]:
    """Validate the declared retryable exception types.

    Args:
        retry_on: One exception class or a sequence of classes.

    Returns:
        The classes as a tuple.

    Raises:
        ValueError: If an entry is not a class derived from ``Exception``
            (``KeyboardInterrupt`` and ``SystemExit`` are never retried).

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].
        No mathematical equation is evaluated.

    """
    items: Any = (retry_on,) if isinstance(retry_on, type) else retry_on
    try:
        types = tuple(items)
    except TypeError as exc:
        raise ValueError("retry_on must be a tuple of exception classes") from exc
    for item in types:
        if not (isinstance(item, type) and issubclass(item, Exception)):
            raise ValueError(
                "retry_on must hold classes derived from Exception; "
                "KeyboardInterrupt and SystemExit are never retried"
            )
    return types


def _cancel_check(cancel: object) -> Callable[[], bool] | None:
    """Turn a cancel token or callable into a zero-argument check.

    Args:
        cancel: ``None``, an object with ``is_set()`` (a
            :class:`CancelToken` or ``threading.Event``) or a callable
            returning a truth value.

    Returns:
        The check, or ``None`` if ``cancel`` is ``None``.

    Raises:
        TypeError: If ``cancel`` is none of these.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION].
        No mathematical equation is evaluated.

    """
    if cancel is None:
        return None
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        return lambda: bool(is_set())
    if callable(cancel):
        return lambda: bool(cancel())
    raise TypeError("cancel must be a CancelToken, an Event or a callable")


def _check_task_for_process(task: Callable[[int, RandomStream], Any]) -> None:
    """Refuse a callable that cannot be pickled, before any block runs.

    This is a test pickle: the callable is pickled again for every submitted
    block, so large bound state is serialised once per block. A function
    defined in ``__main__`` under ``-c``, a REPL or a notebook pickles fine
    but cannot be imported by a spawned worker; that case is not detected here
    and breaks the pool (reported as :class:`BlockExecutionError`).

    Args:
        task: The block task.

    Raises:
        TypeError: If the task cannot be pickled (lambda, nested function,
            bound state that is not picklable).

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    try:
        pickle.dumps(task)
    except Exception as exc:
        raise TypeError(
            "executor='process' needs a picklable top-level callable "
            f"({type(exc).__name__}: {exc}); use executor='thread' or "
            "'serial' for a task that cannot be pickled"
        ) from exc


def run_blocks(
    task: Callable[[int, RandomStream], Any],
    n_blocks: int,
    *,
    root_seed: int,
    executor: str = "serial",
    workers: int = 1,
    checkpoint: str | os.PathLike[str] | None = None,
    config_digest: str = "",
    block_size: int | None = None,
    n_samples: int | None = None,
    combine: Callable[[Any, Any], Any] | None = None,
    max_in_flight: int | None = None,
    retries: int = 0,
    retry_on: type[Exception] | Sequence[type[Exception]] = (OSError,),
    cancel: CancelToken | Callable[[], bool] | None = None,
) -> BlockRun:
    """Run ``task(block_index, stream)`` for every logical block.

    Args:
        task: Function of the block index and the block's
            :class:`~probstat.foundations.RandomStream`. For
            ``executor="process"`` it must be a picklable top-level callable;
            with a checkpoint its results must be plain finite JSON data.
        n_blocks: Non-negative number of logical blocks.
        root_seed: Non-negative root seed; block ``i`` uses
            ``derive_seed(root_seed, "block", i)``.
        executor: ``"serial"``, ``"thread"`` or ``"process"``. The process
            pool uses the ``spawn`` start method and is never replaced by
            another executor.
        workers: Positive worker count; must be 1 for ``"serial"``.
        checkpoint: Optional manifest path. Existing manifests are validated
            and only missing blocks are run. If the manifest is missing and a
            temporary file of an interrupted write passes every check, that
            file is adopted (``BlockRun.recovered_from``).
        config_digest: Caller-supplied text identifying the model, inputs and
            code version; required (non-empty) with a checkpoint and compared
            on resume.
        block_size: Optional samples per block, stored and checked on resume.
        n_samples: Optional total samples; with ``block_size`` it must equal
            the blocks' coverage, ``ceil(n_samples / block_size) == n_blocks``.
        combine: Optional ``combine(left, right)`` for :func:`merge_tree`.
        max_in_flight: Cap on submitted, unfinished blocks (default
            ``2 * workers``); at least ``workers``.
        retries: Non-negative number of reruns of a failed block (default 0,
            no retry). A block runs at most ``retries + 1`` times, always from
            its original stream ``derive_seed(root_seed, "block", i)``, so a
            block that succeeds on a retry returns what a first-time success
            would. There is no delay between attempts, and a block that is
            running is never interrupted.
        retry_on: Exception class or classes that may be retried (default
            ``(OSError,)``); every class must derive from ``Exception``, so
            ``KeyboardInterrupt`` and ``SystemExit`` are never retried, and an
            exception of any other type, such as ``TypeError``, fails the block
            at once. Used only if ``retries > 0``.
        cancel: Optional :class:`CancelToken`, ``threading.Event`` or callable
            returning a truth value, read in the calling process before each
            block is started. Once it is true no new block is started, blocks
            already running finish and are recorded, and
            :class:`BlockRunCancelled` is raised. A request that arrives when
            every block has been started does not cancel the run.

    Returns:
        A :class:`BlockRun`; the results are in block order whatever the
        completion order. With ``retries > 0`` or ``cancel``, ``attempts`` and
        ``thread_caps`` are also written to the manifest. ``attempts`` holds
        every failed attempt, and an ``"ok"`` record for a block that failed
        before it succeeded; the message of an exception is stored verbatim up
        to 500 characters, so it must not carry secrets.

    Raises:
        ValueError: For invalid arguments or an empty reduction.
        TypeError: In process mode, if the task cannot be pickled (the test
            is a pickle of the callable; a function defined in ``__main__``
            under ``-c``, a REPL or a notebook passes it and then breaks the
            pool).
        CheckpointError: If a checkpoint is damaged (a block id listed twice
            is named), or belongs to another run, or if writing the manifest
            fails (on Windows after a few retries of ``os.replace``); a failed
            write carries the finished results in ``completed``. One
            checkpoint file must not be used by two concurrent runs; the last
            writer wins and the other run's blocks are recomputed.
        BlockRunCancelled: If ``cancel`` became true while blocks were left;
            it lists the finished and the unfinished blocks, carries no
            reduced total, and with a checkpoint the finished blocks are
            stored, so a later call resumes.
        BlockExecutionError: If a block raised an ``Exception`` that was not
            retried or whose retries are used up, or if its result cannot be
            encoded as finite JSON for the checkpoint (``__cause__`` is the
            original error); ``block_index`` is the lowest failed block and
            ``completed`` holds the finished results, which with a checkpoint
            are also stored there. If a worker process dies the pool breaks:
            ``block_index`` is ``None`` and ``in_flight`` lists the blocks
            that were running (the crashing one cannot be identified and they
            are not recorded). After the first failure no new block is
            submitted; blocks already running finish and are recorded, except
            after a failed manifest write, when later results are not
            recorded. With a checkpoint the attempts recorded so far are
            written before the error is raised (best effort).

    Note:
        An exception that is not an ``Exception`` (``SystemExit``,
        ``KeyboardInterrupt``) raised by a task is propagated unwrapped in
        every executor. To cap BLAS or OpenMP threads of process workers,
        set the variables in ``THREAD_CAP_VARIABLES`` (for example
        ``OMP_NUM_THREADS=1``) in the environment of the calling process
        before the pool is created; spawned workers inherit it. This function
        reads them (``BlockRun.thread_caps``) and never sets them.

    Equation:
        [EQ-RNG-BLOCK-001].

    References:
        [EQ-RNG-SPLITMIX-001], [REF-STEELE-LEA-FLOOD-2014],
        [EQ-RNG-BLOCK-001].

    """
    _check_count(n_blocks, "n_blocks", 0)
    derive_seed(root_seed)
    if executor not in _EXECUTORS:
        raise ValueError(f"executor must be one of {_EXECUTORS}")
    _check_count(workers, "workers", 1)
    if executor == "serial" and workers != 1:
        raise ValueError("executor='serial' runs one worker; use 'thread' or 'process'")
    cap = 2 * workers if max_in_flight is None else max_in_flight
    _check_count(cap, "max_in_flight", workers)
    _check_count(retries, "retries", 0)
    retry_types = _check_retry_on(retry_on)
    check_cancel = _cancel_check(cancel)
    if block_size is not None:
        _check_count(block_size, "block_size", 1)
    if n_samples is not None:
        _check_count(n_samples, "n_samples", 0)
        if block_size is None:
            raise ValueError("n_samples needs block_size")
        if len(block_ranges(n_samples, block_size)) != n_blocks:
            raise ValueError("n_blocks does not match n_samples and block_size")
    if combine is not None and n_blocks == 0:
        raise ValueError("a combine function needs at least one block")
    if executor == "process":
        _check_task_for_process(task)
    path: Path | None = None
    header: dict[str, Any] = {}
    stored: dict[int, tuple[str, Any]] = {}
    attempts: list[BlockAttempt] = []
    recovered: str | None = None
    caps = _thread_caps()
    if checkpoint is not None:
        if not isinstance(config_digest, str) or not config_digest:
            raise ValueError("a checkpoint needs a non-empty config_digest")
        path = Path(checkpoint)
        if not path.parent.is_dir():
            raise ValueError(f"checkpoint directory {path.parent} does not exist")
        header = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "rng_rule": BLOCK_RNG_RULE,
            "root_seed": int(root_seed),
            "n_blocks": int(n_blocks),
            "block_size": None if block_size is None else int(block_size),
            "n_samples": None if n_samples is None else int(n_samples),
            "config_digest": config_digest,
        }
        if not path.exists():
            recovered = _adopt_temp(path, header, n_blocks)
        if path.exists():
            stored, prior, _ = _read_manifest(path, header, n_blocks)
            attempts.extend(prior)
    resumed = tuple(sorted(stored))
    results: dict[int, Any] = {i: stored[i][1] for i in stored}
    pending = [i for i in range(n_blocks) if i not in stored]
    computed: list[int] = []
    track = retries > 0
    keep_caps = track or cancel is not None
    tries: dict[int, int] = {}
    unsaved = False

    def extras() -> dict[str, Any] | None:
        """Return the optional manifest fields for the current state.

        Returns:
            Attempt records and, for a retrying or cancellable run, the
            thread caps; ``None`` if there is nothing to add.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        out: dict[str, Any] = {}
        if attempts:
            out["attempts"] = [
                {
                    "block": a.block,
                    "attempt": a.attempt,
                    "outcome": a.outcome,
                    "error_type": a.error_type,
                    "message": a.message,
                }
                for a in attempts
            ]
        if keep_caps and caps:
            out["thread_caps"] = caps
        return out or None

    def note(index: int, attempt: int, exc: BaseException | None) -> None:
        """Record one attempt.

        Args:
            index: Block index.
            attempt: Attempt number, from 1.
            exc: The exception of a failed attempt, or ``None`` for success.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        nonlocal unsaved
        if exc is None:
            attempts.append(BlockAttempt(index, attempt, "ok", None, ""))
        else:
            text = str(exc)[:_MESSAGE_LIMIT]
            attempts.append(
                BlockAttempt(index, attempt, "failed", type(exc).__name__, text)
            )
        unsaved = True

    def persist() -> None:
        """Write attempts that no manifest write has stored yet (best effort).

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        if path is None or not unsaved:
            return
        with contextlib.suppress(CheckpointError):
            _write_atomic(path, _manifest_text(header, stored, extras()))

    def record(index: int, value: Any) -> None:
        """Store one finished block, and write the manifest if checkpointed.

        Args:
            index: Block index.
            value: Raw block result.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        nonlocal unsaved
        if index in results:
            raise RuntimeError(f"block {index} finished twice")
        if path is not None:
            try:
                plain = _jsonable(value, index)
            except (TypeError, ValueError) as exc:
                raise fail(index, exc) from exc
            stored[index] = (sha256_digest(canonical_json(plain)), plain)
            try:
                _write_atomic(path, _manifest_text(header, stored, extras()))
            except CheckpointError as exc:
                del stored[index]
                exc.completed = dict(sorted(results.items()))
                raise
            unsaved = False
            results[index] = plain
            computed.append(index)
            return
        results[index] = value
        computed.append(index)

    def fail(index: int, exc: BaseException) -> BlockExecutionError:
        """Build the error for a failed block.

        Args:
            index: Block index.
            exc: Underlying exception.

        Returns:
            The wrapped error, chained from ``exc``.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        err = BlockExecutionError(
            index,
            f"{type(exc).__name__}: {exc}",
            dict(sorted(results.items())),
            attempts=tuple(attempts),
        )
        err.__cause__ = exc
        return err

    def cancelled() -> bool:
        """Return whether a cancellation was requested.

        Returns:
            ``True`` if a cancel argument was given and is now true.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        return check_cancel is not None and check_cancel()

    def stop() -> BlockRunCancelled:
        """Build the error for a cancelled run.

        Returns:
            The error listing finished and unfinished blocks.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        return BlockRunCancelled(n_blocks, dict(results), tuple(attempts))

    try:
        if executor == "serial":
            for index in pending:
                if cancelled():
                    raise stop()
                attempt = 0
                while True:
                    attempt += 1
                    try:
                        value = _call_block(task, index, root_seed)
                    except Exception as exc:
                        if track:
                            note(index, attempt, exc)
                        if (
                            track
                            and attempt <= retries
                            and isinstance(exc, retry_types)
                        ):
                            continue
                        raise fail(index, exc) from exc
                    break
                if attempt > 1:
                    note(index, attempt, None)
                record(index, value)
        elif pending:
            pool: Executor
            if executor == "thread":
                pool = ThreadPoolExecutor(max_workers=workers)
            else:
                context = multiprocessing.get_context("spawn")
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
            failures: dict[int, BaseException] = {}
            write_error: CheckpointError | None = None
            broken: BaseException | None = None
            lost: set[int] = set()
            stopped = False
            with pool:
                running: dict[Future[Any], int] = {}
                queue = list(pending)
                while queue or running:
                    while (
                        queue
                        and not failures
                        and broken is None
                        and write_error is None
                        and not stopped
                        and len(running) < cap
                    ):
                        if cancelled():
                            stopped = True
                            break
                        index = queue.pop(0)
                        try:
                            running[
                                pool.submit(_call_block, task, index, root_seed)
                            ] = index
                        except (BrokenProcessPool, RuntimeError) as exc:
                            broken = exc
                    if not running:
                        break
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda f: running[f]):
                        index = running.pop(future)
                        raised = future.exception()
                        if isinstance(raised, BrokenProcessPool):
                            broken = raised
                            lost.add(index)
                        elif raised is not None:
                            if track and isinstance(raised, Exception):
                                tries[index] = tries.get(index, 0) + 1
                                note(index, tries[index], raised)
                                if tries[index] <= retries and isinstance(
                                    raised, retry_types
                                ):
                                    queue.insert(0, index)
                                    continue
                            failures[index] = raised
                        elif write_error is None:
                            try:
                                if tries.get(index):
                                    note(index, tries[index] + 1, None)
                                record(index, future.result())
                            except CheckpointError as exc:
                                write_error = exc
                            except BlockExecutionError as exc:
                                failures[index] = exc.__cause__ or exc
            if write_error is not None:
                raise write_error
            for index in sorted(failures):
                if not isinstance(failures[index], Exception):
                    raise failures[index]
            if failures:
                first = min(failures)
                raise fail(first, failures[first]) from failures[first]
            if broken is not None:
                err = BlockExecutionError(
                    None,
                    f"{type(broken).__name__}: {broken}",
                    dict(sorted(results.items())),
                    tuple(sorted(lost)),
                    tuple(attempts),
                )
                raise err from broken
            if stopped:
                raise stop()
    except BaseException:
        persist()
        raise
    missing = [i for i in range(n_blocks) if i not in results]
    if missing:
        raise RuntimeError(f"blocks {missing} have no result after the run")
    ordered = tuple(results[i] for i in range(n_blocks))
    digests: tuple[str, ...] | None
    try:
        digests = tuple(sha256_digest(canonical_json(r)) for r in ordered)
    except (TypeError, ValueError):
        digests = None
    reduced = merge_tree(ordered, combine) if combine is not None else None
    return BlockRun(
        results=ordered,
        reduced=reduced,
        n_blocks=n_blocks,
        executor=executor,
        workers=workers,
        root_seed=root_seed,
        rng_rule=BLOCK_RNG_RULE,
        computed=tuple(sorted(computed)),
        resumed=resumed,
        block_digests=digests,
        attempts=tuple(attempts),
        thread_caps=caps,
        recovered_from=recovered,
    )
