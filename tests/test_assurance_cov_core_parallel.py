"""Boundary tests for the guard branches of ``uncertis.core.parallel_executor``.

The block executor must never present a run as finished when a block, a
manifest write or a worker failed. The tests drive the refusals of the
checkpoint reader and writer, the failure records of the worker loop, the
stop of a stubborn worker process, and the failed-write and unencodable-result
exits of the thread, process and timed drivers.

The worker loop and the slot are driven in this process through stand-in
pipe and process objects, so that their branches are executed by the test and
not only by a child process. Expected values are the documented replies
(tuples named in the docstrings of the routines), the stored manifests read
back with ``checkpoint_status``, and the exception types and message
fragments the routines document.

References:
    [EQ-RNG-BLOCK-001]. No mathematical equation is evaluated.

"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import parallel_executor_tasks as tasks
import parallel_timeout_tasks as timeout_tasks

from uncertis.core import (
    BlockAttempt,
    BlockExecutionError,
    CheckpointError,
    RandomStream,
    checkpoint_status,
    run_blocks,
)
from uncertis.core import parallel_executor as executor_module
from uncertis.core.evidence_records import canonical_json, sha256_digest


class UnrebuildableError(Exception):
    """An exception that pickles but cannot be rebuilt from its arguments."""

    def __init__(self, first: str, second: str) -> None:
        """Keep two arguments but pass one text to ``Exception``."""
        super().__init__(f"{first}{second}")


def raises_unrebuildable(index: int, stream: RandomStream) -> int:
    """Raise :class:`UnrebuildableError` in every block."""
    raise UnrebuildableError("ab", "cd")


def plus_ten(index: int, stream: RandomStream) -> int:
    """Return ``index + 10``."""
    return index + 10


def interrupted(index: int, stream: RandomStream) -> int:
    """Raise ``KeyboardInterrupt``, which is not an ``Exception``."""
    raise KeyboardInterrupt("stop")


class FakeConnection:
    """A stand-in for the worker end of a pipe, driven by a script.

    Attributes:
        script: Items ``recv`` returns in order; an exception class or
            instance in the script is raised instead.
        sent: Every object passed to ``send``.
        closed: Whether ``close`` was called.
        fail_on: A reply tag whose first ``send`` raises ``ValueError``.

    """

    def __init__(self, script: list[Any], fail_on: str | None = None) -> None:
        """Store the script."""
        self.script = list(script)
        self.sent: list[Any] = []
        self.closed = False
        self.fail_on = fail_on

    def recv(self) -> Any:
        """Return or raise the next scripted item."""
        item = self.script.pop(0)
        if isinstance(item, BaseException) or (
            isinstance(item, type) and issubclass(item, BaseException)
        ):
            raise item
        return item

    def send(self, message: Any) -> None:
        """Record a message, failing once for the tag named in ``fail_on``."""
        if (
            self.fail_on is not None
            and isinstance(message, tuple)
            and message[0] == self.fail_on
        ):
            self.fail_on = None
            raise ValueError("cannot send this reply")
        self.sent.append(message)

    def close(self) -> None:
        """Record the close."""
        self.closed = True

    def poll(self) -> bool:
        """Report that a message is waiting."""
        return True


class WorkerLoopTests(unittest.TestCase):
    """The reply records of ``_call_block_tracked`` and the loop of ``_worker_main``.

    References:
        [EQ-RNG-BLOCK-001].

    """

    def test_exception_that_cannot_be_rebuilt_is_sent_as_data(self) -> None:
        """An exception that cannot be rebuilt is sent as data.

        With ``check_pickle`` it is replaced by its class name and text.

        References:
            [EQ-RNG-BLOCK-001]. Documented reply
            ``("failed", None, class_name, text, retryable)``.

        """
        reply = executor_module._call_block_tracked(
            raises_unrebuildable, 0, 1, (OSError,), True
        )
        self.assertEqual(reply, ("failed", None, "UnrebuildableError", "abcd", False))
        local = executor_module._call_block_tracked(
            raises_unrebuildable, 0, 1, (UnrebuildableError,), False
        )
        self.assertEqual(local[0], "failed")
        self.assertIsInstance(local[1], UnrebuildableError)
        self.assertTrue(local[4])

    def test_loop_ends_when_the_pipe_closes_or_a_stop_arrives(self) -> None:
        """An end of file and the stop message both end the loop and close the pipe.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_worker_main``.

        """
        for item in (EOFError, OSError("gone"), None):
            conn = FakeConnection([item])
            executor_module._worker_main(conn, plus_ten, 1, (OSError,))
            with self.subTest(item=item):
                self.assertEqual(conn.sent, [])
                self.assertTrue(conn.closed)

    def test_loop_announces_runs_and_replies_per_block(self) -> None:
        """Each index is answered by a start report and a result.

        The replies are ``("started", index)`` and ``("ok", value)``; the loop goes on.

        References:
            [EQ-RNG-BLOCK-001]. Hand values: ``index + 10``.

        """
        conn = FakeConnection([0, 3, None])
        executor_module._worker_main(conn, plus_ten, 1, (OSError,))
        self.assertEqual(
            conn.sent, [("started", 0), ("ok", 10), ("started", 3), ("ok", 13)]
        )
        self.assertTrue(conn.closed)

    def test_unsendable_reply_is_replaced_by_a_failed_record(self) -> None:
        """An unsendable reply becomes a failed record.

        The record names the send error.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_worker_main``.

        """
        conn = FakeConnection([2, None], fail_on="ok")
        executor_module._worker_main(conn, plus_ten, 1, (OSError,))
        self.assertEqual(
            conn.sent,
            [
                ("started", 2),
                ("failed", None, "ValueError", "cannot send this reply", False),
            ],
        )

    def test_base_exception_ends_the_worker_after_its_report(self) -> None:
        """A base exception of a block ends the worker after its report.

        It is sent as ``("base", exc)`` and the worker leaves.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_worker_main``.

        """
        conn = FakeConnection([0, 1, None])
        executor_module._worker_main(conn, interrupted, 1, (OSError,))
        self.assertEqual(conn.sent[0], ("started", 0))
        self.assertEqual(conn.sent[1][0], "base")
        self.assertIsInstance(conn.sent[1][1], KeyboardInterrupt)
        self.assertEqual(len(conn.sent), 2)
        self.assertEqual(conn.script, [1, None])
        self.assertTrue(conn.closed)


class FakeProcess:
    """A stand-in for a worker process that survives ``terminate``.

    Attributes:
        calls: Names of the methods called, in order.

    """

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[str] = []

    def is_alive(self) -> bool:
        """Report that the process is still running."""
        return True

    def terminate(self) -> None:
        """Record the polite stop."""
        self.calls.append("terminate")

    def kill(self) -> None:
        """Record the forced stop."""
        self.calls.append("kill")

    def join(self, timeout: float | None = None) -> None:
        """Record the wait."""
        self.calls.append("join")

    def close(self) -> None:
        """Record the release."""
        self.calls.append("close")


class SlotTests(unittest.TestCase):
    """The reply reader and the stop of ``_Slot``.

    References:
        [EQ-RNG-BLOCK-001].

    """

    def _slot(self, conn: Any, process: Any) -> Any:
        """Return a slot around stand-in connection and process objects."""
        slot = object.__new__(executor_module._Slot)
        slot.conn = conn
        slot.process = process
        slot.timeout = 1.0
        slot.index = 0
        slot.deadline = None
        return slot

    def test_unreadable_reply_is_a_failed_record(self) -> None:
        """An undecodable message is reported as a failed record.

        It is neither a hang nor a crash.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_Slot.read``.

        """
        conn = FakeConnection([ValueError("cannot unpickle")])
        slot = self._slot(conn, FakeProcess())
        self.assertEqual(
            slot.read(), ("failed", None, "ValueError", "cannot unpickle", False)
        )

    def test_stop_kills_a_worker_that_survives_terminate(self) -> None:
        """A worker that survives ``terminate`` is killed.

        Afterwards the slot is released.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_Slot.stop``.

        """
        process = FakeProcess()
        conn = FakeConnection([])
        slot = self._slot(conn, process)
        slot.stop(graceful=False)
        self.assertEqual(process.calls, ["terminate", "join", "kill", "join", "close"])
        self.assertTrue(conn.closed)


class CheckpointFileTests(unittest.TestCase):
    """The atomic writer, the manifest reader and the temporary-file recovery.

    References:
        [EQ-RNG-BLOCK-001].

    """

    def test_write_into_a_missing_directory_is_a_checkpoint_error(self) -> None:
        """A missing directory is a checkpoint error.

        The message names the path.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_write_atomic``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "missing" / "m.json"
            with self.assertRaisesRegex(CheckpointError, "cannot write checkpoint"):
                executor_module._write_atomic(target, "{}")

    def test_interrupt_during_the_write_leaves_no_temporary_file(self) -> None:
        """An interrupt during the sync leaves no temporary file.

        The interrupt propagates.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_write_atomic``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with mock.patch.object(os, "fsync", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    executor_module._write_atomic(target, "{}")
            self.assertEqual(os.listdir(folder), [])

    def test_interrupt_before_the_temporary_file_exists_propagates(self) -> None:
        """An interrupt raised while the temporary file is created propagates unchanged.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_write_atomic``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with mock.patch.object(
                executor_module.tempfile, "mkstemp", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    executor_module._write_atomic(target, "{}")
            self.assertEqual(os.listdir(folder), [])

    def test_manifest_with_a_repeated_field_is_refused(self) -> None:
        """A manifest that repeats a top-level field is refused with the field named.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_parse_manifest``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            target.write_text('{"n_blocks": 1, "n_blocks": 2}', encoding="utf-8")
            with self.assertRaisesRegex(
                CheckpointError, "repeats the fields.*n_blocks"
            ):
                checkpoint_status(target)

    def test_manifest_with_a_non_finite_number_is_malformed(self) -> None:
        """A manifest holding ``NaN`` cannot be digested and is reported as malformed.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_parse_manifest``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            target.write_text('{"n_blocks": NaN}', encoding="utf-8")
            with self.assertRaisesRegex(CheckpointError, "is malformed"):
                checkpoint_status(target)

    def test_manifest_with_malformed_thread_caps_is_refused(self) -> None:
        """Malformed thread caps are refused.

        The status reader requires a mapping of text to text.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_doc_extras``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            text = executor_module._manifest_text(
                {"n_blocks": 2}, {}, {"thread_caps": {"OMP_NUM_THREADS": 1}}
            )
            target.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(CheckpointError, "malformed thread caps"):
                checkpoint_status(target)

    def test_load_manifest_returns_the_stored_blocks(self) -> None:
        """The loader returns the stored blocks.

        Each is ``(digest, result)`` with the digest of its canonical JSON.

        References:
            [EQ-RNG-BLOCK-001]. Digest recomputed with the module's own
            canonical form and SHA-256 helper, checked against ``hashlib``
            by the existing suite.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            run_blocks(
                plus_ten,
                2,
                root_seed=3,
                checkpoint=target,
                config_digest="cfg",
            )
            header = {
                key: json.loads(target.read_text(encoding="utf-8"))[key]
                for key in (
                    "schema_version",
                    "rng_rule",
                    "root_seed",
                    "n_blocks",
                    "block_size",
                    "n_samples",
                    "config_digest",
                )
            }
            blocks = executor_module._load_manifest(target, header, 2)
        self.assertEqual(sorted(blocks), [0, 1])
        for index in (0, 1):
            digest, result = blocks[index]
            self.assertEqual(result, index + 10)
            self.assertEqual(digest, sha256_digest(canonical_json(index + 10)))

    def test_recovery_prefers_the_temporary_file_with_most_blocks(self) -> None:
        """The temporary file with more blocks is adopted.

        Of two complete files the other is left alone.

        The first (by name) holds blocks 0 and 1, the second only block 0, so
        the loop meets a candidate that is not better than the best so far.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``_adopt_temp``.

        """
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.json"
            run_blocks(
                plus_ten, 3, root_seed=3, checkpoint=reference, config_digest="cfg"
            )
            doc = json.loads(reference.read_text(encoding="utf-8"))
            header = {k: doc[k] for k in doc if k not in ("blocks", "manifest_digest")}
            blocks = {
                int(k): (v["digest"], v["result"]) for k, v in doc["blocks"].items()
            }
            target = Path(folder) / "m.json"
            most = Path(folder) / "m.json.aaa.tmp"
            fewer = Path(folder) / "m.json.bbb.tmp"
            most.write_text(
                executor_module._manifest_text(header, {i: blocks[i] for i in (0, 1)}),
                encoding="utf-8",
            )
            fewer.write_text(
                executor_module._manifest_text(header, {0: blocks[0]}),
                encoding="utf-8",
            )
            run = run_blocks(
                plus_ten,
                3,
                root_seed=3,
                checkpoint=target,
                config_digest="cfg",
                recover_temp=True,
            )
            self.assertEqual(run.recovered_from, "m.json.aaa.tmp")
            self.assertEqual(run.resumed, (0, 1))
            self.assertEqual(run.computed, (2,))
            self.assertEqual(run.results, (10, 11, 12))
            self.assertFalse(most.exists())
            self.assertTrue(fewer.exists())

    def test_checkpoint_directory_must_exist(self) -> None:
        """A missing checkpoint directory is refused.

        No block runs.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "missing" / "m.json"
            with self.assertRaisesRegex(ValueError, "does not exist"):
                run_blocks(
                    plus_ten, 2, root_seed=1, checkpoint=target, config_digest="c"
                )


FLAKY_CALLS: list[int] = []


def flaky_once(index: int, stream: RandomStream) -> int:
    """Raise ``OSError`` in the first call, then return ``index``."""
    FLAKY_CALLS.append(index)
    if len(FLAKY_CALLS) == 1:
        raise OSError("transient")
    return index


class FailedWriteTests(unittest.TestCase):
    """A failed manifest write ends the run with an error.

    The manifest written afterwards must be truthful.

    References:
        [EQ-RNG-BLOCK-001].

    """

    def test_failed_write_after_a_retry_does_not_record_success(self) -> None:
        """A failed write of a retried block records no success.

        The later manifest holds the failure and no ``"ok"``.

        Block 0 fails once with ``OSError`` and succeeds at its second
        attempt; the write that would store it fails. The manifest written
        afterwards must hold the failed attempt only and no block.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``: an ``"ok"`` record
            exists for a block that was stored.

        """
        FLAKY_CALLS.clear()
        real = executor_module._write_atomic
        state = {"calls": 0}

        def write(path: Path, text: str) -> None:
            """Fail the first write and delegate the others."""
            state["calls"] += 1
            if state["calls"] == 1:
                raise CheckpointError("disk full")
            real(path, text)

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with mock.patch.object(executor_module, "_write_atomic", write):
                with self.assertRaisesRegex(CheckpointError, "disk full"):
                    run_blocks(
                        flaky_once,
                        2,
                        root_seed=1,
                        checkpoint=target,
                        config_digest="c",
                        retries=1,
                    )
            status = checkpoint_status(target)
        self.assertEqual(status.finished, ())
        self.assertEqual(
            status.attempts, (BlockAttempt(0, 1, "failed", "OSError", "transient"),)
        )

    def test_thread_pool_reports_a_failed_write(self) -> None:
        """A failed write in a thread pool ends the run.

        The write error is raised and there is no result.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with mock.patch.object(
                executor_module,
                "_write_atomic",
                side_effect=CheckpointError("disk full"),
            ):
                with self.assertRaisesRegex(CheckpointError, "disk full"):
                    run_blocks(
                        plus_ten,
                        3,
                        root_seed=1,
                        executor="thread",
                        workers=2,
                        checkpoint=target,
                        config_digest="c",
                    )


class ProcessDriverTests(unittest.TestCase):
    """Failures of the process drivers, with and without a timeout.

    References:
        [EQ-RNG-BLOCK-001].

    """

    def test_unpicklable_result_is_attributed_to_its_block(self) -> None:
        """An unpicklable result fails its block.

        The failure is recorded as an attempt.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``: the lowest failed
            block is named and a failed attempt is recorded.

        """
        with self.assertRaises(BlockExecutionError) as caught:
            run_blocks(
                timeout_tasks.lock_result,
                1,
                root_seed=1,
                executor="process",
                workers=1,
                retries=1,
            )
        error = caught.exception
        self.assertEqual(error.block_index, 0)
        self.assertEqual(len(error.attempts), 1)
        self.assertEqual(error.attempts[0].block, 0)
        self.assertEqual(error.attempts[0].outcome, "failed")

    def test_timed_run_reports_a_failed_write(self) -> None:
        """With a timeout, a failing manifest write ends the run with the write error.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with mock.patch.object(
                executor_module,
                "_write_atomic",
                side_effect=CheckpointError("disk full"),
            ):
                with self.assertRaisesRegex(CheckpointError, "disk full"):
                    run_blocks(
                        timeout_tasks.sample_block,
                        1,
                        root_seed=1,
                        executor="process",
                        workers=1,
                        timeout=120.0,
                        checkpoint=target,
                        config_digest="c",
                    )

    def test_timed_run_refuses_a_result_that_is_not_json(self) -> None:
        """A set-valued result fails its block under a timeout.

        The encoding error is the cause.

        References:
            [EQ-RNG-BLOCK-001]. Docstring of ``run_blocks``: a result that
            cannot be encoded fails the block, ``__cause__`` is the error.

        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            with self.assertRaises(BlockExecutionError) as caught:
                run_blocks(
                    tasks.object_block,
                    1,
                    root_seed=1,
                    executor="process",
                    workers=1,
                    timeout=120.0,
                    checkpoint=target,
                    config_digest="c",
                )
        self.assertEqual(caught.exception.block_index, 0)
        self.assertIsInstance(caught.exception.__cause__, TypeError)


if __name__ == "__main__":
    unittest.main()
