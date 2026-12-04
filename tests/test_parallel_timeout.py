"""Tests for the per-block timeout of run_blocks (process mode).

Timing. A block that must time out sleeps 120 s and is stopped at the
timeout (SHORT = 0.5 s, or RETRY = 1.0 s where a second attempt must succeed
under the same limit), so those tests cannot fail by being slow, only by the
timeout not firing. In tests where every block must finish the limit is
OK = 2.0 s (blocks do microseconds of work or a few small file operations),
and LONG = 20.0 s where a block sleeps 0.1 s. The clock of a block starts when its
worker reports that it began the block, so the start-up of a spawned process
(about a second on Windows) is not charged to the block. The only
timing-sensitive assertion is the lower bound on the wall time of a run that
ends in a timeout (``elapsed >= timeout``), which holds because the deadline is
measured on the same monotonic clock.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import parallel_executor_tasks as tasks
import parallel_timeout_tasks as slow_tasks

from probstat.foundations import (
    THREAD_CAP_VARIABLES,
    BlockAttempt,
    BlockExecutionError,
    BlockRunCancelled,
    BlockTimeout,
    checkpoint_status,
    parallel_executor,
    run_blocks,
)

N = 8
ROOT = 77
SHORT = 0.5
RETRY = 1.0
OK = 2.0
LONG = 20.0
# Block digests and manifest hash of the default call, as stored by
# tests/test_parallel_retry_cancel.py from the executor before this change.
PINNED_DIGESTS = (
    "sha256:288fd20ce7050a2cefad2c72d0e55005a48540939bcae127a7140a9a7dfb46e8",
    "sha256:9c340bebb2be69477c4b6dc5b9e24a4ac40c75d5567e7201a3df01012d87a6e2",
    "sha256:fba1e7b44c4aa207ac6f2573b991f6ffe6af28f0f845173114b85da2680ac482",
    "sha256:7be9436859ed2127149dbfb6b1f8367bd35deb8515a722e769fc5d10f4696e9e",
    "sha256:c121380e2cdb07f3c8a84d7e5f1840367428c5b94af5728e1b9da0b81b4ebfdb",
    "sha256:857a8c82093b0c5ad7249fdc7d6dd1b360a9a837d0507abeed3defdb04f0f94f",
    "sha256:4a2c43e16c628f759db79e879cf5112ff67dced2cae27a2c926873a8f482ed03",
    "sha256:2733164f64de750e65620ec1a719852768eb05d9529b366048772b17c06b3a5c",
)
PINNED_MANIFEST_SHA256 = (
    "1970fe3dc714df979565f48e0b062e9b9ccb944da536ab53ce60cb8aa3c32f70"
)


def _combine(a: list[float], b: list[float]) -> list[float]:
    """Merge two block lists by an order-sensitive floating-point sum."""
    return [a[0] + b[0] * 1.0000001] + a[1:] + b[1:]


class _Scratch(unittest.TestCase):
    """A scratch directory with a manifest path and a marker directory."""

    def setUp(self) -> None:
        """Create the directories and clear the thread-cap variables."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        cleared = mock.patch.dict(os.environ)
        cleared.start()
        self.addCleanup(cleared.stop)
        for name in THREAD_CAP_VARIABLES:
            os.environ.pop(name, None)
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "run.json"
        self.marks = self.dir / "marks"
        self.marks.mkdir()

    def _stuck(self, bad: tuple[int, ...], first: int) -> Callable[..., Any]:
        """Return the stuck task bound to this test's marker directory."""
        return partial(
            slow_tasks.stuck, bad=bad, marks=str(self.marks), stuck_first=first
        )

    def _run(self, task: Callable[..., Any], **kw: Any) -> Any:
        """Run 8 blocks on two spawned workers with the short timeout."""
        settings: dict[str, Any] = {
            "root_seed": ROOT,
            "executor": "process",
            "workers": 2,
            "timeout": OK,
        }
        settings.update(kw)
        return run_blocks(task, N, **settings)

    def _ckpt(self, task: Callable[..., Any], **kw: Any) -> Any:
        """Run with this test's checkpoint and fixed settings."""
        settings: dict[str, Any] = {
            "checkpoint": self.path,
            "config_digest": "cfg-1",
            "block_size": tasks.BLOCK,
            "n_samples": N * tasks.BLOCK - 5,
        }
        settings.update(kw)
        return self._run(task, **settings)

    def tokens(self, block: int) -> list[str]:
        """Return ``pid:token`` of the worker of every attempt of a block."""
        names = sorted(
            n for n in os.listdir(self.marks) if n.startswith(f"pid{block}_")
        )
        return [(self.marks / n).read_text() for n in names]

    def assert_workers_gone(self) -> None:
        """Check that no child process is left (every worker was reaped).

        A process id can be reused by the operating system, so liveness is
        read from the children of this process, not from an id.
        """
        self.assertEqual(multiprocessing.active_children(), [])

    def attempt_files(self, block: int) -> int:
        """Count how many times a block was started."""
        return sum(1 for n in os.listdir(self.marks) if n.startswith(f"b{block}_"))


class ArgumentTests(_Scratch):
    """Validation of ``timeout`` and the refusal outside process mode."""

    def test_bad_values_are_refused(self) -> None:
        """Zero, negative, non-finite, boolean and non-number values raise."""
        for bad in (0, -1.0, float("nan"), float("inf"), True, "1", [1.0]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    run_blocks(
                        tasks.sample_block,
                        2,
                        root_seed=ROOT,
                        executor="process",
                        timeout=bad,  # type: ignore[arg-type]
                    )

    def test_thread_and_serial_refuse_a_timeout(self) -> None:
        """A running thread cannot be stopped, so the executors refuse."""
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor):
                with self.assertRaisesRegex(ValueError, "executor='process'"):
                    run_blocks(
                        tasks.sample_block,
                        2,
                        root_seed=ROOT,
                        executor=executor,
                        workers=workers,
                        timeout=5.0,
                    )

    def test_refusal_happens_before_any_block_runs(self) -> None:
        """The marker directory stays empty when the call is refused."""
        task = self._stuck((0,), 0)
        with self.assertRaises(ValueError):
            run_blocks(task, 2, root_seed=ROOT, executor="thread", timeout=5.0)
        self.assertEqual(os.listdir(self.marks), [])

    def test_max_in_flight_below_workers_is_still_refused_with_a_timeout(self) -> None:
        """The cap is validated before anything runs, though it has no effect."""
        with self.assertRaises(ValueError):
            self._run(tasks.sample_block, workers=2, max_in_flight=1)

    def test_timeout_none_is_the_default_everywhere(self) -> None:
        """``timeout=None`` is accepted by every executor."""
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor):
                run = run_blocks(
                    tasks.sample_block,
                    N,
                    root_seed=ROOT,
                    executor=executor,
                    workers=workers,
                    timeout=None,
                )
                self.assertEqual(run.block_digests, PINNED_DIGESTS)

    def test_timeout_type_is_an_oserror_for_the_default_retry_rule(self) -> None:
        """BlockTimeout derives from TimeoutError, hence from OSError."""
        self.assertTrue(issubclass(BlockTimeout, TimeoutError))
        self.assertTrue(issubclass(BlockTimeout, OSError))


class UnchangedTests(_Scratch):
    """Without a timeout, and with one that never fires, bytes are the old ones."""

    def test_default_checkpointed_run_keeps_the_old_manifest_bytes(self) -> None:
        """The pinned manifest hash of the unchanged code is reproduced."""
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor):
                self.path.unlink(missing_ok=True)
                run = run_blocks(
                    tasks.sample_block,
                    N,
                    root_seed=ROOT,
                    executor=executor,
                    workers=workers,
                    checkpoint=self.path,
                    config_digest="cfg-1",
                    block_size=tasks.BLOCK,
                    n_samples=N * tasks.BLOCK - 5,
                )
                self.assertEqual(run.block_digests, PINNED_DIGESTS)
                digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
                self.assertEqual(digest, PINNED_MANIFEST_SHA256)

    def test_a_successful_timed_run_without_caps_changes_nothing(self) -> None:
        """Same digests, same manifest bytes and no attempts, under conditions.

        The conditions are: a timeout that never fires, a run that succeeds and
        no thread-cap variable set. (With a cap variable set the manifest
        gains ``thread_caps``, and a run that fails gains attempt records; see
        the tests of those cases.)
        """
        run = self._ckpt(slow_tasks.sample_block, timeout=LONG)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual(run.attempts, ())
        self.assertEqual(run.computed, tuple(range(N)))
        self.assertEqual(run.executor, "process")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(digest, PINNED_MANIFEST_SHA256)

    def test_slow_but_inside_the_limit_is_not_a_timeout(self) -> None:
        """Timing-sensitive only in the safe direction: 0.1 s under 20 s."""
        task = partial(slow_tasks.slow_ok, seconds=0.1)
        run = self._run(task, timeout=LONG, workers=2)
        self.assertEqual(run.attempts, ())
        reference = run_blocks(
            partial(slow_tasks.slow_ok, seconds=0.0), N, root_seed=ROOT
        )
        self.assertEqual(run.results, reference.results)


class TimeoutTests(_Scratch):
    """A stuck block is stopped; retry, failure and totals."""

    def test_stuck_block_fails_with_a_timeout_reason(self) -> None:
        """No retries: the run fails, names the block and records the attempt."""
        task = self._stuck((3,), 99)
        started = time.monotonic()
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(task, timeout=SHORT)
        elapsed = time.monotonic() - started
        err = caught.exception
        self.assertGreaterEqual(elapsed, SHORT)
        self.assertEqual(err.block_index, 3)
        self.assertIsInstance(err.__cause__, BlockTimeout)
        message = "block 3 exceeded the timeout of 0.5 s and its worker was terminated"
        self.assertEqual(
            err.attempts,
            (BlockAttempt(3, 1, "timeout", "BlockTimeout", message),),
        )
        self.assertIn("BlockTimeout", str(err))
        self.assertNotIn(3, err.completed)
        expected = run_blocks(tasks.sample_block, N, root_seed=ROOT).results
        for index, value in err.completed.items():
            self.assertEqual(value, expected[index])
        self.assertEqual(len(self.tokens(3)), 1)
        self.assert_workers_gone()

    def test_retry_then_success_has_the_total_of_a_clean_run(self) -> None:
        """Two blocks stuck once on two workers: clean total, pinned manifest.

        The manifest holds the timeout attempts, whose text is fixed, so its
        SHA-256 is a stored literal (made of integer, text and repr-of-float
        data only); a second run would have to give the same bytes.
        """
        clean = run_blocks(tasks.sample_block, N, root_seed=ROOT, combine=_combine)
        task = self._stuck((2, 5), 1)
        run = self._ckpt(task, retries=1, combine=_combine, timeout=RETRY)
        self.assertEqual(run.results, clean.results)
        self.assertEqual(run.reduced, clean.reduced)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual(
            [(a.block, a.attempt, a.outcome) for a in run.attempts],
            [(2, 1, "timeout"), (2, 2, "ok"), (5, 1, "timeout"), (5, 2, "ok")],
        )
        for block in (2, 5):
            found = self.tokens(block)
            self.assertEqual(len({f.split(":")[1] for f in found}), 2)
        self.assert_workers_gone()
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(
            digest, "706f6e2d337f27e9a3625fcece15d6a29e06cfda099e5fc8d07588c61e81789e"
        )
        self.assertEqual(checkpoint_status(self.path).gaps, ())

    def test_retries_are_exhausted(self) -> None:
        """A block that never finishes uses every attempt and then fails."""
        task = self._stuck((5,), 99)
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(task, retries=1, workers=1, timeout=SHORT)
        err = caught.exception
        self.assertEqual(err.block_index, 5)
        self.assertIsInstance(err.__cause__, BlockTimeout)
        self.assertEqual(
            [(a.block, a.attempt, a.outcome) for a in err.attempts],
            [(5, 1, "timeout"), (5, 2, "timeout")],
        )
        self.assertEqual(self.attempt_files(5), 2)
        self.assertEqual(sorted(err.completed), [0, 1, 2, 3, 4])
        self.assert_workers_gone()

    def test_retry_on_that_excludes_the_timeout_fails_at_once(self) -> None:
        """With retry_on=(ValueError,) a timeout is not rerun."""
        task = self._stuck((2,), 99)
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(task, retries=3, retry_on=(ValueError,), workers=1, timeout=SHORT)
        self.assertEqual(caught.exception.block_index, 2)
        self.assertEqual(len(caught.exception.attempts), 1)
        self.assertEqual(self.attempt_files(2), 1)


class ResumeTests(_Scratch):
    """Finished blocks and the checkpoint stay valid after a timeout."""

    def test_resume_recomputes_only_the_unfinished_blocks(self) -> None:
        """After a failed run a serial resume fills exactly the gaps."""
        task = self._stuck((4,), 99)
        with self.assertRaises(BlockExecutionError) as caught:
            self._ckpt(task, workers=1, timeout=SHORT)
        self.assertEqual(caught.exception.block_index, 4)
        status = checkpoint_status(self.path)
        self.assertEqual(status.finished, (0, 1, 2, 3))
        self.assertEqual(status.gaps, (4, 5, 6, 7))
        self.assertEqual(
            [(a.block, a.outcome) for a in status.attempts], [(4, "timeout")]
        )
        resumed = run_blocks(
            tasks.sample_block,
            N,
            root_seed=ROOT,
            checkpoint=self.path,
            config_digest="cfg-1",
            block_size=tasks.BLOCK,
            n_samples=N * tasks.BLOCK - 5,
        )
        self.assertEqual(resumed.resumed, (0, 1, 2, 3))
        self.assertEqual(resumed.computed, (4, 5, 6, 7))
        self.assertEqual(resumed.block_digests, PINNED_DIGESTS)
        self.assertEqual([a.outcome for a in resumed.attempts], ["timeout"])

    def test_resume_in_process_mode_with_a_timeout(self) -> None:
        """A second timed call finishes the run and adds no block twice."""
        task = self._stuck((6,), 1)
        with self.assertRaises(BlockExecutionError):
            self._ckpt(task, workers=1, timeout=SHORT)
        again = self._ckpt(task, workers=1, timeout=RETRY)
        self.assertEqual(again.resumed, (0, 1, 2, 3, 4, 5))
        self.assertEqual(again.computed, (6, 7))
        self.assertEqual(again.block_digests, PINNED_DIGESTS)
        self.assertEqual(self.attempt_files(6), 2)

    def test_cancel_in_timed_mode_then_resume(self) -> None:
        """A cancel callable stops the starts; the checkpoint resumes the rest."""
        calls = {"n": 0}

        def stop_after_two() -> bool:
            calls["n"] += 1
            return calls["n"] > 2

        with self.assertRaises(BlockRunCancelled) as caught:
            self._ckpt(slow_tasks.sample_block, workers=1, cancel=stop_after_two)
        self.assertEqual(caught.exception.finished, (0, 1))
        self.assertEqual(caught.exception.unfinished, (2, 3, 4, 5, 6, 7))
        run = self._ckpt(slow_tasks.sample_block, workers=1)
        self.assertEqual(run.resumed, (0, 1))
        self.assertEqual(run.block_digests, PINNED_DIGESTS)


class WorkerTests(_Scratch):
    """Exceptions, deaths and results in the timed worker."""

    def test_task_exception_is_reported_like_a_pool(self) -> None:
        """A ValueError keeps its type and block index."""
        task = partial(slow_tasks.fail_at, bad=4)
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(task, workers=1)
        err = caught.exception
        self.assertEqual(err.block_index, 4)
        self.assertIsInstance(err.__cause__, ValueError)
        self.assertEqual([a.error_type for a in err.attempts], ["ValueError"])
        self.assertEqual(err.attempts[0].outcome, "failed")

    def test_transient_oserror_is_retried_under_a_timeout(self) -> None:
        """The existing retry rule still applies inside the timed workers."""
        task = partial(slow_tasks.flaky_once, bad=3, marks=str(self.marks))
        run = self._run(task, retries=1, workers=1)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual([a.outcome for a in run.attempts], ["failed", "ok"])
        self.assertEqual(run.attempts[0].error_type, "OSError")

    def test_a_dead_worker_is_attributed_and_not_retried(self) -> None:
        """os._exit in a block names the block and its exit code."""
        task = partial(slow_tasks.crash_at, bad=2)
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(task, workers=1, retries=2)
        err = caught.exception
        self.assertEqual(err.block_index, 2)
        self.assertEqual(len(err.attempts), 1)
        self.assertEqual(err.attempts[0].error_type, "WorkerDied")
        self.assertIn("exit code 3", err.attempts[0].message)
        self.assertNotIn("before starting", err.attempts[0].message)
        self.assertEqual(sorted(err.completed), [0, 1])

    def test_a_worker_that_cannot_start_says_so(self) -> None:
        """A task that the worker cannot import kills it before the block."""
        import types

        ghost = types.ModuleType("e34_ghost_module")

        def ghost_task(index: int, stream: Any) -> int:
            return index

        ghost_task.__module__ = "e34_ghost_module"
        ghost_task.__qualname__ = "ghost_task"
        ghost.ghost_task = ghost_task  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"e34_ghost_module": ghost}):
            with self.assertRaises(BlockExecutionError) as caught:
                self._run(ghost_task, workers=1, retries=2)
        err = caught.exception
        self.assertEqual(err.block_index, 0)
        self.assertEqual(len(err.attempts), 1)
        self.assertEqual(err.attempts[0].error_type, "WorkerDied")
        self.assertIn("before starting block 0", err.attempts[0].message)
        self.assert_workers_gone()

    def test_system_exit_is_propagated_unwrapped(self) -> None:
        """A SystemExit of a task reaches the caller as in every executor."""
        with self.assertRaises(SystemExit):
            self._run(slow_tasks.exit_block, workers=1)

    def test_unpicklable_result_is_a_block_failure(self) -> None:
        """A result that cannot cross the pipe fails that block, not the run."""
        with self.assertRaises(BlockExecutionError) as caught:
            self._run(slow_tasks.lock_result, workers=1)
        self.assertEqual(caught.exception.block_index, 0)
        self.assertEqual(caught.exception.attempts[0].outcome, "failed")

    def test_a_timeout_run_with_zero_pending_blocks_spawns_nothing(self) -> None:
        """A completed checkpoint resumes without any worker."""
        run_blocks(
            tasks.sample_block,
            N,
            root_seed=ROOT,
            checkpoint=self.path,
            config_digest="cfg-1",
            block_size=tasks.BLOCK,
            n_samples=N * tasks.BLOCK - 5,
        )
        run = self._ckpt(self._stuck((0,), 99), workers=1)
        self.assertEqual(run.computed, ())
        self.assertEqual(os.listdir(self.marks), [])


class LimitTests(_Scratch):
    """Handle limits, the cap on live workers, thread caps and the last look."""

    def test_wait_any_handles_more_than_the_windows_limit(self) -> None:
        """Waiting on 130 pipe ends works and returns the ready one only."""
        pairs = [multiprocessing.Pipe(duplex=False) for _ in range(130)]
        self.addCleanup(lambda: [c.close() for pair in pairs for c in pair])
        readers: list[Any] = [reader for reader, _ in pairs]
        started = time.monotonic()
        self.assertEqual(parallel_executor._wait_any(readers, 0.05), [])
        self.assertGreaterEqual(time.monotonic() - started, 0.05)
        pairs[117][1].send("x")
        self.assertEqual(parallel_executor._wait_any(readers, None), [readers[117]])
        self.assertEqual(parallel_executor._wait_any(readers[:10], 0.0), [])

    def test_32_workers_stay_under_the_handle_limit_and_the_worker_cap(self) -> None:
        """32 busy workers mean 64 handles; no call gets more than 63.

        Also: never more than ``workers`` live children, whatever
        ``max_in_flight`` says (it has no effect with a timeout).
        """
        seen = {"handles": 0, "children": 0}
        real = parallel_executor._mp_connection.wait

        def spy(handles: Any, timeout: float | None = None) -> Any:
            seen["handles"] = max(seen["handles"], len(handles))
            kids = len(multiprocessing.active_children())
            seen["children"] = max(seen["children"], kids)
            return real(handles, timeout)

        reference = run_blocks(slow_tasks.sample_block, 32, root_seed=ROOT)
        with mock.patch.object(parallel_executor._mp_connection, "wait", spy):
            run = run_blocks(
                slow_tasks.sample_block,
                32,
                root_seed=ROOT,
                executor="process",
                workers=32,
                timeout=LONG,
                max_in_flight=40,
            )
        self.assertEqual(run.results, reference.results)
        self.assertEqual(run.attempts, ())
        self.assertLessEqual(seen["handles"], 63)
        self.assertGreater(seen["handles"], 0)
        self.assertLessEqual(seen["children"], 32)
        self.assert_workers_gone()

    def test_a_timed_run_stores_the_thread_caps(self) -> None:
        """With a cap variable set, the manifest and the run carry it."""
        os.environ["OMP_NUM_THREADS"] = "1"
        run = self._ckpt(slow_tasks.sample_block, workers=1)
        caps = (("OMP_NUM_THREADS", "1"),)
        self.assertEqual(run.thread_caps, caps)
        self.assertEqual(checkpoint_status(self.path).thread_caps, caps)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertNotEqual(digest, PINNED_MANIFEST_SHA256)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)

    def test_a_reply_waiting_at_the_last_look_wins_over_the_deadline(self) -> None:
        """The reply is read once more just before the worker is terminated.

        The parent is made late (its second wait sleeps 0.8 s) and blind (the
        first read after the deadline reports nothing), while the block, which
        takes 0.3 s, has already answered. The last look finds the reply, so
        the block counts as finished with no attempt record. A reply written
        after that last look cannot be tested deterministically; it would be
        recorded as a timeout.
        """
        task = partial(slow_tasks.slow_ok, seconds=0.3)
        calls = {"wait": 0, "blind": 0}
        real_wait = parallel_executor._wait_any
        real_read = parallel_executor._Slot.read

        def late_wait(handles: Any, timeout: float | None) -> Any:
            calls["wait"] += 1
            if calls["wait"] == 2:
                time.sleep(0.8)
            return real_wait(handles, timeout)

        def blind_read(slot: Any) -> Any:
            late = slot.deadline is not None and time.monotonic() >= slot.deadline
            if late and not calls["blind"]:
                calls["blind"] += 1
                return None
            return real_read(slot)

        with (
            mock.patch.object(parallel_executor, "_wait_any", late_wait),
            mock.patch.object(parallel_executor._Slot, "read", blind_read),
        ):
            run = run_blocks(
                task, 1, root_seed=ROOT, executor="process", workers=1, timeout=0.15
            )
        self.assertEqual(calls["blind"], 1)
        self.assertEqual(run.attempts, ())
        self.assertEqual(len(run.results), 1)


if __name__ == "__main__":
    unittest.main()
