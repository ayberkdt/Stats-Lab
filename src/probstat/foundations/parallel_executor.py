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

Limits stated here and not hidden: results must be plain JSON data when a
checkpoint is used (``NaN`` and infinity are refused) and are then returned in
their JSON-decoded form, tuples becoming lists, for computed and resumed blocks
alike; the manifest is rewritten in full for every block, so the total cost of
a checkpointed run grows quadratically with the number of blocks; there is no
retry and no cancellation; the process mode needs a picklable callable that a
spawned worker can import (a function defined in ``__main__`` under ``-c``, a
REPL or a notebook is pickled but cannot be imported, and then the pool breaks)
and never falls back to another executor.

Experimental (unreleased; ADR-0350).

References:
    [REF-STEELE-LEA-FLOOD-2014], [EQ-RNG-SPLITMIX-001], [EQ-RNG-BLOCK-001].

"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import pickle
import sys
import tempfile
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from probstat.foundations.evidence_records import canonical_json, sha256_digest
from probstat.foundations.random_streams import RandomStream, derive_seed

__all__ = [
    "BLOCK_RNG_RULE",
    "CHECKPOINT_SCHEMA_VERSION",
    "BlockExecutionError",
    "BlockRun",
    "CheckpointError",
    "block_ranges",
    "block_seed",
    "block_stream",
    "merge_tree",
    "run_blocks",
]

T = TypeVar("T")

CHECKPOINT_SCHEMA_VERSION = 1
BLOCK_RNG_RULE = "splitmix64-derive_seed(root,'block',index)-v1"
_EXECUTORS = ("serial", "thread", "process")
_REPLACE_ATTEMPTS = 6
_REPLACE_BACKOFF = 0.02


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

    References:
        No mathematical equation is evaluated. See [EQ-RNG-BLOCK-001].

    """

    def __init__(
        self,
        block_index: int | None,
        message: str,
        completed: dict[int, Any],
        in_flight: tuple[int, ...] = (),
    ) -> None:
        """Store the failed index and the finished results.

        Args:
            block_index: Index of the failed block, or ``None`` for a broken
                pool.
            message: Text of the underlying failure.
            completed: Results finished before the stop.
            in_flight: Blocks running when a pool broke.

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


def _manifest_text(header: dict[str, Any], blocks: dict[int, tuple[str, Any]]) -> str:
    """Return the manifest JSON text with its self digest.

    Args:
        header: Run settings stored in the manifest.
        blocks: Mapping from block index to ``(digest, result)``.

    Returns:
        JSON text; ``manifest_digest`` covers every other field.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    body = dict(header)
    body["blocks"] = {
        str(i): {"digest": blocks[i][0], "result": blocks[i][1]} for i in sorted(blocks)
    }
    body["manifest_digest"] = sha256_digest(canonical_json(body))
    return canonical_json(body)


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
            a deliberate forgery) or belongs to a different run.

    References:
        [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

    """
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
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
    for key, expected in header.items():
        found = doc.get(key)
        if found != expected or type(found) is not type(expected):
            raise CheckpointError(
                f"checkpoint {path} differs in {key!r}: file has "
                f"{found!r}, this run has {expected!r}"
            )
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
            and only missing blocks are run.
        config_digest: Caller-supplied text identifying the model, inputs and
            code version; required (non-empty) with a checkpoint and compared
            on resume.
        block_size: Optional samples per block, stored and checked on resume.
        n_samples: Optional total samples; with ``block_size`` it must equal
            the blocks' coverage, ``ceil(n_samples / block_size) == n_blocks``.
        combine: Optional ``combine(left, right)`` for :func:`merge_tree`.
        max_in_flight: Cap on submitted, unfinished blocks (default
            ``2 * workers``); at least ``workers``.

    Returns:
        A :class:`BlockRun`; the results are in block order whatever the
        completion order.

    Raises:
        ValueError: For invalid arguments or an empty reduction.
        TypeError: In process mode, if the task cannot be pickled (the test
            is a pickle of the callable; a function defined in ``__main__``
            under ``-c``, a REPL or a notebook passes it and then breaks the
            pool).
        CheckpointError: If a checkpoint is damaged or belongs to another run,
            or if writing the manifest fails (on Windows after a few retries
            of ``os.replace``); a failed write carries the finished results in
            ``completed``. One checkpoint file must not be used by two
            concurrent runs; the last writer wins and the other run's blocks
            are recomputed.
        BlockExecutionError: If a block raised an ``Exception``, or if its
            result cannot be encoded as finite JSON for the checkpoint
            (``__cause__`` is the original error); ``block_index`` is the
            lowest failed block and ``completed`` holds the finished results,
            which with a checkpoint are also stored there. If a worker
            process dies the pool breaks: ``block_index`` is ``None`` and
            ``in_flight`` lists the blocks that were running (the crashing
            one cannot be identified and they are not recorded). After the
            first failure no new block is submitted; blocks already running
            finish and are recorded, except after a failed manifest write,
            when later results are not recorded.

    Note:
        An exception that is not an ``Exception`` (``SystemExit``,
        ``KeyboardInterrupt``) raised by a task is propagated unwrapped in
        every executor.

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
        if path.exists():
            stored = _load_manifest(path, header, n_blocks)
    resumed = tuple(sorted(stored))
    results: dict[int, Any] = {i: stored[i][1] for i in stored}
    pending = [i for i in range(n_blocks) if i not in stored]
    computed: list[int] = []

    def record(index: int, value: Any) -> None:
        """Store one finished block, and write the manifest if checkpointed.

        Args:
            index: Block index.
            value: Raw block result.

        References:
            [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

        """
        if index in results:
            raise RuntimeError(f"block {index} finished twice")
        if path is not None:
            try:
                plain = _jsonable(value, index)
            except (TypeError, ValueError) as exc:
                raise fail(index, exc) from exc
            stored[index] = (sha256_digest(canonical_json(plain)), plain)
            try:
                _write_atomic(path, _manifest_text(header, stored))
            except CheckpointError as exc:
                del stored[index]
                exc.completed = dict(sorted(results.items()))
                raise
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
            index, f"{type(exc).__name__}: {exc}", dict(sorted(results.items()))
        )
        err.__cause__ = exc
        return err

    if executor == "serial":
        for index in pending:
            try:
                value = _call_block(task, index, root_seed)
            except Exception as exc:
                raise fail(index, exc) from exc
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
        with pool:
            running: dict[Future[Any], int] = {}
            queue = list(pending)
            while queue or running:
                while (
                    queue
                    and not failures
                    and broken is None
                    and write_error is None
                    and len(running) < cap
                ):
                    index = queue.pop(0)
                    try:
                        running[pool.submit(_call_block, task, index, root_seed)] = (
                            index
                        )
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
                        failures[index] = raised
                    elif write_error is None:
                        try:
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
            )
            raise err from broken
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
    )
