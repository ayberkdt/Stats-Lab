"""Tests for bounded retry, cancellation and checkpoint integrity of run_blocks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import unittest
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import parallel_executor_tasks as tasks

from uncertis.core import (
    THREAD_CAP_VARIABLES,
    BlockAttempt,
    BlockExecutionError,
    BlockRunCancelled,
    CancelToken,
    CheckpointError,
    canonical_json,
    checkpoint_status,
    run_blocks,
    sha256_digest,
)

N = 8
ROOT = 77
# Block digests and manifest hash of the default call, recorded from the
# executor as it was before retry and cancellation existed (ADR-0350).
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
CONFIGS = (
    ("serial", 1),
    ("thread", 1),
    ("thread", 2),
    ("thread", 4),
    ("process", 1),
    ("process", 2),
    ("process", 4),
)


def _combine(a: list[float], b: list[float]) -> list[float]:
    """Merge two block lists by an order-sensitive floating-point sum."""
    return [a[0] + b[0] * 1.0000001] + a[1:] + b[1:]


class _Scratch(unittest.TestCase):
    """A scratch directory with a manifest path and a marker directory."""

    def setUp(self) -> None:
        """Create the directories."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "run.json"
        self.marks = self.dir / "marks"
        self.marks.mkdir()

    def _ckpt(self, task: Callable[..., Any] | None = None, **kw: Any) -> Any:
        """Run 8 blocks with this test's checkpoint and fixed settings."""
        settings: dict[str, Any] = {
            "root_seed": ROOT,
            "checkpoint": self.path,
            "config_digest": "cfg-1",
            "block_size": tasks.BLOCK,
            "n_samples": N * tasks.BLOCK - 5,
        }
        settings.update(kw)
        return run_blocks(task or tasks.sample_block, N, **settings)

    def _flaky(self, bad: tuple[int, ...], fails: int, error: str = "OSError") -> Any:
        """Return the flaky task bound to this test's marker directory."""
        return partial(
            tasks.flaky, bad=bad, marks=str(self.marks), fails=fails, error=error
        )

    def _good(self) -> str:
        """Write a complete manifest and return its text."""
        self.path.unlink(missing_ok=True)
        self._ckpt()
        return self.path.read_text(encoding="utf-8")

    def _attempt_files(self, block: int) -> int:
        """Count how many times a block was started (marker files)."""
        return sum(1 for n in os.listdir(self.marks) if n.startswith(f"b{block}_"))


class UnchangedTests(_Scratch):
    """The default call gives the outputs of the executor before this change."""

    def test_default_results_and_manifest_are_the_old_bytes(self) -> None:
        """Block digests and the manifest file equal values from the old code."""
        plain = run_blocks(tasks.sample_block, N, root_seed=ROOT)
        self.assertEqual(plain.block_digests, PINNED_DIGESTS)
        self.assertEqual(plain.attempts, ())
        self.assertIsNone(plain.recovered_from)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
            run = self._ckpt()
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        data = self.path.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), PINNED_MANIFEST_SHA256)
        doc = json.loads(data)
        self.assertNotIn("attempts", doc)
        self.assertNotIn("thread_caps", doc)

    def test_executors_agree_with_the_pinned_digests(self) -> None:
        """Serial, thread and process default runs keep the pinned digests."""
        for executor, workers in (("thread", 3), ("process", 2)):
            with self.subTest(executor=executor):
                run = run_blocks(
                    tasks.sample_block,
                    N,
                    root_seed=ROOT,
                    executor=executor,
                    workers=workers,
                )
                self.assertEqual(run.block_digests, PINNED_DIGESTS)
                self.assertEqual(run.attempts, ())


class RetryTests(_Scratch):
    """Bounded retry from the original stream."""

    def test_transient_failure_is_bit_identical_in_every_mode(self) -> None:
        """A block that succeeds on attempt 2 equals an unfailed run."""
        reference = run_blocks(tasks.sample_block, N, root_seed=ROOT, combine=_combine)
        for executor, workers in CONFIGS:
            with self.subTest(executor=executor, workers=workers):
                marks = self.dir / f"m_{executor}_{workers}"
                marks.mkdir()
                task = partial(tasks.flaky, bad=(3, 6), marks=str(marks), fails=1)
                run = run_blocks(
                    task,
                    N,
                    root_seed=ROOT,
                    executor=executor,
                    workers=workers,
                    retries=1,
                    combine=_combine,
                )
                self.assertEqual(run.results, reference.results)
                self.assertEqual(run.block_digests, reference.block_digests)
                self.assertEqual(run.block_digests, PINNED_DIGESTS)
                self.assertEqual(run.reduced, reference.reduced)
                expected = [
                    BlockAttempt(b, k, o, t, m)
                    for b in (3, 6)
                    for k, o, t, m in (
                        (
                            1,
                            "failed",
                            "OSError",
                            f"transient failure of block {b}, try 1",
                        ),
                        (2, "ok", None, ""),
                    )
                ]
                self.assertEqual(
                    sorted(run.attempts, key=lambda a: (a.block, a.attempt)),
                    expected,
                )

    def test_two_failures_then_success_and_the_manifest_record(self) -> None:
        """Three attempts are recorded in the result and in the manifest."""
        reference = run_blocks(tasks.sample_block, N, root_seed=ROOT)
        run = self._ckpt(self._flaky((2,), fails=2), retries=2)
        self.assertEqual(run.results, reference.results)
        self.assertEqual(self._attempt_files(2), 3)
        self.assertEqual(
            [(a.block, a.attempt, a.outcome) for a in run.attempts],
            [(2, 1, "failed"), (2, 2, "failed"), (2, 3, "ok")],
        )
        status = checkpoint_status(self.path)
        self.assertEqual(status.attempts, run.attempts)
        self.assertEqual(status.gaps, ())
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(
            doc["attempts"][0],
            {
                "block": 2,
                "attempt": 1,
                "outcome": "failed",
                "error_type": "OSError",
                "message": "transient failure of block 2, try 1",
            },
        )
        self.assertEqual(len(doc["attempts"]), 3)

    def test_retries_are_exhausted(self) -> None:
        """With retries=2 a block runs three times, then the error is raised."""
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor):
                marks = self.dir / f"x_{executor}"
                marks.mkdir()
                task = partial(tasks.flaky, bad=(4,), marks=str(marks), fails=99)
                with self.assertRaises(BlockExecutionError) as ctx:
                    run_blocks(
                        task,
                        N,
                        root_seed=ROOT,
                        executor=executor,
                        workers=workers,
                        retries=2,
                    )
                err = ctx.exception
                self.assertEqual(err.block_index, 4)
                self.assertIsInstance(err.__cause__, OSError)
                self.assertEqual(
                    sum(1 for n in os.listdir(marks) if n.startswith("b4_")), 3
                )
                self.assertEqual(
                    [(a.attempt, a.outcome, a.error_type) for a in err.attempts],
                    [(k, "failed", "OSError") for k in (1, 2, 3)],
                )

    def test_exhausted_retries_are_stored_with_the_checkpoint(self) -> None:
        """The attempts survive in the manifest and a later call keeps them."""
        task = self._flaky((5,), fails=99)
        with self.assertRaises(BlockExecutionError):
            self._ckpt(task, retries=1)
        status = checkpoint_status(self.path)
        self.assertEqual(status.finished, (0, 1, 2, 3, 4))
        self.assertEqual(status.gaps, (5, 6, 7))
        self.assertEqual([a.attempt for a in status.attempts], [1, 2])
        again = self._ckpt()
        self.assertEqual(again.computed, (5, 6, 7))
        self.assertEqual(again.attempts, status.attempts)
        reference = run_blocks(tasks.sample_block, N, root_seed=ROOT)
        self.assertEqual(again.results, reference.results)

    def test_undeclared_types_are_never_retried(self) -> None:
        """TypeError and ValueError fail at once unless they are declared."""
        for error in ("TypeError", "ValueError"):
            with self.subTest(error=error):
                marks = self.dir / f"u_{error}"
                marks.mkdir()
                task = partial(
                    tasks.flaky, bad=(1,), marks=str(marks), fails=99, error=error
                )
                with self.assertRaises(BlockExecutionError) as ctx:
                    run_blocks(task, N, root_seed=ROOT, retries=5)
                self.assertEqual(
                    sum(1 for n in os.listdir(marks) if n.startswith("b1_")), 1
                )
                self.assertEqual(len(ctx.exception.attempts), 1)
                self.assertEqual(ctx.exception.attempts[0].error_type, error)
        marks = self.dir / "declared"
        marks.mkdir()
        task = partial(
            tasks.flaky, bad=(1,), marks=str(marks), fails=1, error="TypeError"
        )
        run = run_blocks(task, N, root_seed=ROOT, retries=1, retry_on=(TypeError,))
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual([a.outcome for a in run.attempts], ["failed", "ok"])

    def test_default_without_retries_does_not_retry_oserror(self) -> None:
        """retries=0 keeps the old behaviour whatever retry_on says."""
        task = self._flaky((2,), fails=1)
        with self.assertRaises(BlockExecutionError) as ctx:
            run_blocks(task, N, root_seed=ROOT, retry_on=(OSError,))
        self.assertEqual(self._attempt_files(2), 1)
        self.assertEqual(ctx.exception.attempts, ())

    def test_keyboard_interrupt_is_never_retried(self) -> None:
        """It cannot be declared, and a task raising it propagates unwrapped."""
        for bad in (
            (KeyboardInterrupt,),
            (SystemExit,),
            (BaseException,),
            KeyboardInterrupt,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_blocks(
                    tasks.sample_block, 2, root_seed=ROOT, retries=2, retry_on=bad
                )
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor), self.assertRaises(KeyboardInterrupt):
                run_blocks(
                    tasks.interrupt_block,
                    4,
                    root_seed=ROOT,
                    executor=executor,
                    workers=workers,
                    retries=3,
                    retry_on=(Exception,),
                )

    def test_argument_validation(self) -> None:
        """Bad retries, retry_on and cancel arguments are refused."""
        cases: list[tuple[dict[str, Any], type[Exception]]] = [
            ({"retries": -1}, ValueError),
            ({"retries": True}, ValueError),
            ({"retries": 1.0}, ValueError),
            ({"retries": 1, "retry_on": (int,)}, ValueError),
            ({"retries": 1, "retry_on": "OSError"}, ValueError),
            ({"retries": 1, "retry_on": 5}, ValueError),
            ({"cancel": 5}, TypeError),
        ]
        for kw, exc in cases:
            with self.subTest(kw=kw), self.assertRaises(exc):
                run_blocks(tasks.sample_block, 2, root_seed=ROOT, **kw)
        run = run_blocks(
            tasks.sample_block, 2, root_seed=ROOT, retries=1, retry_on=OSError
        )
        self.assertEqual(len(run.results), 2)


class CancelTests(_Scratch):
    """Cooperative cancellation and resume."""

    def _finished_in_file(self) -> int:
        """Count the blocks in the manifest (the cancel trigger)."""
        if not self.path.exists():
            return 0
        return len(checkpoint_status(self.path).finished)

    def test_serial_cancel_after_k_blocks_then_resume_is_bit_identical(self) -> None:
        """Cancel after 3 blocks; the resumed total equals a full run."""
        reference = run_blocks(tasks.sample_block, N, root_seed=ROOT, combine=_combine)
        calls: list[int] = []
        merged: list[int] = []

        def combine(a: list[float], b: list[float]) -> list[float]:
            merged.append(1)
            return _combine(a, b)

        with self.assertRaises(BlockRunCancelled) as ctx:
            self._ckpt(cancel=lambda: self._finished_in_file() >= 3, combine=combine)
        err = ctx.exception
        self.assertFalse(err.complete)
        self.assertEqual(err.finished, (0, 1, 2))
        self.assertEqual(err.unfinished, (3, 4, 5, 6, 7))
        self.assertEqual(err.n_blocks, N)
        self.assertEqual(sorted(err.completed), [0, 1, 2])
        self.assertFalse(hasattr(err, "reduced"))
        self.assertEqual(merged, [])
        self.assertIn("incomplete", str(err))
        status = checkpoint_status(self.path)
        self.assertEqual((status.finished, status.gaps), ((0, 1, 2), (3, 4, 5, 6, 7)))

        def counting(index: int, stream: Any) -> list[float]:
            calls.append(index)
            return tasks.sample_block(index, stream)

        run = self._ckpt(counting, combine=_combine)
        self.assertEqual(calls, [3, 4, 5, 6, 7])
        self.assertEqual(run.resumed, (0, 1, 2))
        self.assertEqual(run.results, reference.results)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual(run.reduced, reference.reduced)

    def test_parallel_cancel_then_resume_is_bit_identical(self) -> None:
        """Thread and process runs stop between blocks and resume exactly."""
        reference = run_blocks(tasks.sample_block, N, root_seed=ROOT, combine=_combine)
        for executor, workers in (("thread", 2), ("process", 2)):
            with self.subTest(executor=executor):
                if self.path.exists():
                    self.path.unlink()
                with self.assertRaises(BlockRunCancelled) as ctx:
                    self._ckpt(
                        executor=executor,
                        workers=workers,
                        max_in_flight=workers,
                        cancel=lambda: self._finished_in_file() >= 3,
                    )
                err = ctx.exception
                self.assertGreaterEqual(len(err.finished), 3)
                self.assertEqual(sorted(err.finished + err.unfinished), list(range(N)))
                self.assertTrue(err.unfinished)
                self.assertEqual(checkpoint_status(self.path).finished, err.finished)
                run = self._ckpt(combine=_combine)
                self.assertEqual(run.resumed, err.finished)
                self.assertEqual(run.computed, err.unfinished)
                self.assertEqual(run.results, reference.results)
                self.assertEqual(run.reduced, reference.reduced)

    def test_cancel_token_set_by_a_task_and_event(self) -> None:
        """A token (or Event) set during block 2 stops before block 3."""
        for make in (CancelToken, threading.Event):
            with self.subTest(kind=make.__name__):
                token: Any = make()
                trigger = token.cancel if hasattr(token, "cancel") else token.set

                def task(
                    index: int, stream: Any, trigger: Any = trigger
                ) -> list[float]:
                    if index == 2:
                        trigger()
                    return tasks.sample_block(index, stream)

                with self.assertRaises(BlockRunCancelled) as ctx:
                    run_blocks(task, N, root_seed=ROOT, cancel=token)
                self.assertEqual(ctx.exception.finished, (0, 1, 2))
                self.assertEqual(sorted(ctx.exception.completed), [0, 1, 2])
                self.assertEqual(
                    ctx.exception.completed[1],
                    run_blocks(tasks.sample_block, N, root_seed=ROOT).results[1],
                )

    def test_cancel_after_the_last_block_started_does_not_cancel(self) -> None:
        """A request that comes with nothing left to start gives a full run."""
        token = CancelToken()

        def task(index: int, stream: Any) -> list[float]:
            if index == N - 1:
                token.cancel()
            return tasks.sample_block(index, stream)

        run = run_blocks(task, N, root_seed=ROOT, cancel=token)
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertTrue(token.is_set())

    def test_cancel_before_start_and_never_set(self) -> None:
        """An already-set token runs nothing; an unset one changes nothing."""
        calls: list[int] = []

        def task(index: int, stream: Any) -> list[float]:
            calls.append(index)
            return tasks.sample_block(index, stream)

        with self.assertRaises(BlockRunCancelled) as ctx:
            run_blocks(task, N, root_seed=ROOT, cancel=lambda: True)
        self.assertEqual(calls, [])
        self.assertEqual(ctx.exception.finished, ())
        self.assertEqual(ctx.exception.unfinished, tuple(range(N)))
        run = run_blocks(
            tasks.sample_block,
            N,
            root_seed=ROOT,
            executor="thread",
            workers=2,
            cancel=CancelToken(),
        )
        self.assertEqual(run.block_digests, PINNED_DIGESTS)

    def test_cancel_with_retry_keeps_attempts(self) -> None:
        """A run that retried and was then cancelled stores its attempts."""
        task = self._flaky((1,), fails=1)
        with self.assertRaises(BlockRunCancelled) as ctx:
            self._ckpt(task, retries=1, cancel=lambda: self._finished_in_file() >= 3)
        self.assertEqual([a.outcome for a in ctx.exception.attempts], ["failed", "ok"])
        self.assertEqual(checkpoint_status(self.path).attempts, ctx.exception.attempts)


class IntegrityTests(_Scratch):
    """Duplicate ids, gaps and an interrupted write."""

    @staticmethod
    def _repeat(text: str, ids: tuple[int, ...]) -> str:
        """Repeat the table entry of each id inside the raw JSON text."""
        doc = json.loads(text)
        for i in ids:
            needle = f'"{i}":' + canonical_json(doc["blocks"][str(i)])
            assert needle in text
            text = text.replace(needle, needle + "," + needle)
        return text

    def test_duplicate_block_ids_are_named_exactly(self) -> None:
        """A block listed twice is refused on resume and in the status."""
        bad = self._repeat(self._good(), (2, 5))
        self.path.write_text(bad, encoding="utf-8")
        for call in (lambda: self._ckpt(), lambda: checkpoint_status(self.path)):
            with self.assertRaises(CheckpointError) as ctx:
                call()
            self.assertIn("lists block ids [2, 5] more than once", str(ctx.exception))
        self.path.write_text(self._repeat(self._good(), (7,)), encoding="utf-8")
        with self.assertRaises(CheckpointError) as ctx:
            self._ckpt()
        self.assertIn("block ids [7] more than once", str(ctx.exception))

    def test_gaps_are_reported_exactly_and_filled_on_resume(self) -> None:
        """Dropping blocks 2 and 5 gives those gaps and exactly those reruns."""
        good = self._good()
        doc = json.loads(good)
        doc.pop("manifest_digest")
        del doc["blocks"]["2"], doc["blocks"]["5"]
        doc["manifest_digest"] = sha256_digest(canonical_json(doc))
        self.path.write_text(canonical_json(doc), encoding="utf-8")
        status = checkpoint_status(self.path)
        self.assertEqual(status.finished, (0, 1, 3, 4, 6, 7))
        self.assertEqual(status.gaps, (2, 5))
        self.assertEqual(status.n_blocks, N)
        run = self._ckpt()
        self.assertEqual(run.computed, (2, 5))
        self.assertEqual(run.resumed, (0, 1, 3, 4, 6, 7))
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual(checkpoint_status(self.path).gaps, ())

    def test_status_of_damaged_files(self) -> None:
        """Missing, damaged and wrong-count manifests raise CheckpointError."""
        with self.assertRaises(CheckpointError):
            checkpoint_status(self.path)
        good = self._good()
        self.path.write_text(
            good.replace('"n_blocks":8', '"n_blocks":9'), encoding="utf-8"
        )
        with self.assertRaises(CheckpointError):
            checkpoint_status(self.path)
        doc = json.loads(good)
        doc.pop("manifest_digest")
        doc["n_blocks"] = True
        doc["manifest_digest"] = sha256_digest(canonical_json(doc))
        self.path.write_text(canonical_json(doc), encoding="utf-8")
        with self.assertRaises(CheckpointError) as ctx:
            checkpoint_status(self.path)
        self.assertIn("no valid block count", str(ctx.exception))

    def test_malformed_attempt_record_is_refused(self) -> None:
        """An attempt record of the wrong shape is a checkpoint error."""
        doc = json.loads(self._good())
        doc.pop("manifest_digest")
        doc["attempts"] = [{"block": 1}]
        doc["manifest_digest"] = sha256_digest(canonical_json(doc))
        self.path.write_text(canonical_json(doc), encoding="utf-8")
        for call in (lambda: self._ckpt(), lambda: checkpoint_status(self.path)):
            with self.assertRaises(CheckpointError) as ctx:
                call()
            self.assertIn("malformed attempt record", str(ctx.exception))

    def test_missing_manifest_is_recovered_from_a_complete_temp_file(self) -> None:
        """A killed writer that left only a complete temp file is recovered."""
        good = self._good()
        self.path.unlink()
        temp = self.dir / "run.json.k3j2h1.tmp"
        temp.write_text(good, encoding="utf-8")
        half = self.dir / "run.json.zzzz.tmp"
        half.write_text(good[: len(good) // 2], encoding="utf-8")
        calls: list[int] = []

        def counting(index: int, stream: Any) -> list[float]:
            calls.append(index)
            return tasks.sample_block(index, stream)

        run = self._ckpt(counting, recover_temp=True)
        self.assertEqual(calls, [])
        self.assertEqual(run.recovered_from, "run.json.k3j2h1.tmp")
        self.assertEqual(run.resumed, tuple(range(N)))
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        self.assertEqual(self.path.read_text(encoding="utf-8"), good)
        self.assertFalse(temp.exists())
        self.assertTrue(half.exists())
        self.assertEqual(
            checkpoint_status(self.path).temp_files, ("run.json.zzzz.tmp",)
        )

    def test_the_fullest_valid_temp_file_wins_and_foreign_ones_are_ignored(
        self,
    ) -> None:
        """Of several temp files the one with most blocks is adopted."""
        good = self._good()
        doc = json.loads(good)
        self.path.unlink()

        def partial_text(keep: int, **override: Any) -> str:
            body = json.loads(good)
            body.pop("manifest_digest")
            body["blocks"] = {k: v for k, v in body["blocks"].items() if int(k) < keep}
            body.update(override)
            body["manifest_digest"] = sha256_digest(canonical_json(body))
            return canonical_json(body)

        (self.dir / "run.json.a.tmp").write_text(partial_text(2), encoding="utf-8")
        (self.dir / "run.json.b.tmp").write_text(partial_text(5), encoding="utf-8")
        (self.dir / "run.json.c.tmp").write_text(
            partial_text(7, config_digest="other"), encoding="utf-8"
        )
        self.assertEqual(doc["n_blocks"], N)
        run = self._ckpt(recover_temp=True)
        self.assertEqual(run.recovered_from, "run.json.b.tmp")
        self.assertEqual(run.resumed, (0, 1, 2, 3, 4))
        self.assertEqual(run.computed, (5, 6, 7))
        self.assertEqual(run.block_digests, PINNED_DIGESTS)
        left = sorted(n for n in os.listdir(self.dir) if n.endswith(".tmp"))
        self.assertEqual(left, ["run.json.a.tmp", "run.json.c.tmp"])

    def test_no_adoption_when_a_manifest_exists_or_no_temp_is_valid(self) -> None:
        """A present manifest is never replaced by a temp file."""
        stale = self.dir / "run.json.old.tmp"
        stale.write_text("{ half written", encoding="utf-8")
        first = self._ckpt()
        self.assertIsNone(first.recovered_from)
        self.assertEqual(first.computed, tuple(range(N)))
        good = self.path.read_text(encoding="utf-8")
        copy = self.dir / "run.json.copy.tmp"
        copy.write_text(good, encoding="utf-8")
        self.assertIsNone(self._ckpt(recover_temp=True).recovered_from)
        self.assertTrue(copy.exists())


class ReviewFixTests(_Scratch):
    """Hashing, process-mode retry, temp files, duplicates and record order."""

    def test_block_run_stays_hashable(self) -> None:
        """A default run and a retried run can be hashed, as before."""
        plain = run_blocks(tasks.index_block, 4, root_seed=ROOT, combine=max)
        self.assertEqual(len({plain, plain}), 1)
        self.assertIsInstance(hash(plain), int)
        task = partial(tasks.flaky_index, bad=(2,), marks=str(self.marks), fails=1)
        # Other caps of the calling shell (OPENBLAS_NUM_THREADS, ...) are
        # recorded too, so the environment holds exactly the one under test.
        clean = {k: v for k, v in os.environ.items() if k not in THREAD_CAP_VARIABLES}
        clean["OMP_NUM_THREADS"] = "1"
        with mock.patch.dict(os.environ, clean, clear=True):
            retried = run_blocks(task, 4, root_seed=ROOT, retries=1)
        self.assertIsInstance(hash(retried), int)
        self.assertEqual(retried.thread_caps, (("OMP_NUM_THREADS", "1"),))

    def test_exceptions_that_cannot_cross_the_process_boundary(self) -> None:
        """Retry is decided in the worker; the true class name is recorded."""
        reference = run_blocks(tasks.sample_block, 4, root_seed=ROOT)
        for name in ("LockedError", "TwoArgError"):
            for executor in ("thread", "process"):
                with self.subTest(error=name, executor=executor):
                    marks = self.dir / f"{name}_{executor}"
                    marks.mkdir()
                    task = partial(tasks.hard_error, kind=name, marks=str(marks))
                    run = run_blocks(
                        task,
                        4,
                        root_seed=ROOT,
                        executor=executor,
                        workers=2,
                        retries=2,
                    )
                    self.assertEqual(run.results, reference.results)
                    self.assertEqual(
                        [
                            (a.block, a.attempt, a.outcome, a.error_type)
                            for a in run.attempts
                        ],
                        [(1, 1, "failed", name), (1, 2, "ok", None)],
                    )
                    self.assertEqual(run.attempts[0].message, "transient")
        marks = self.dir / "exhausted"
        marks.mkdir()
        task = partial(tasks.hard_error, kind="TwoArgError", marks=str(marks), fails=9)
        with self.assertRaises(BlockExecutionError) as ctx:
            run_blocks(
                task, 4, root_seed=ROOT, executor="process", workers=2, retries=1
            )
        err = ctx.exception
        self.assertEqual(err.block_index, 1)
        self.assertEqual(err.in_flight, ())
        self.assertIn("TwoArgError: transient", str(err))
        self.assertNotIn("died", str(err))
        self.assertEqual([a.error_type for a in err.attempts], ["TwoArgError"] * 2)

    def test_process_retry_needs_picklable_retry_classes(self) -> None:
        """A retry class that a worker cannot import is refused up front."""

        class Local(OSError):
            """Defined inside a method, so it cannot be pickled."""

        with self.assertRaises(TypeError):
            run_blocks(
                tasks.sample_block,
                2,
                root_seed=ROOT,
                executor="process",
                workers=2,
                retries=1,
                retry_on=(Local,),
            )

    def test_temp_pattern_matches_only_this_manifests_writes(self) -> None:
        """A temporary file of a sibling manifest is not listed or adopted."""
        sibling = self.dir / "run.json.v2.ab12.tmp"
        mine = self.dir / "run.json.ab12cd34.tmp"
        good = self._good()
        sibling.write_text(good, encoding="utf-8")
        mine.write_text("{", encoding="utf-8")
        self.assertEqual(checkpoint_status(self.path).temp_files, (mine.name,))
        self.path.unlink()
        sibling.write_text(good, encoding="utf-8")
        run = self._ckpt(recover_temp=True)
        self.assertIsNone(run.recovered_from)
        self.assertEqual(run.computed, tuple(range(N)))
        self.assertTrue(sibling.exists())

    def test_default_call_ignores_a_leftover_temp_file(self) -> None:
        """Without recover_temp a missing manifest is rebuilt from scratch."""
        good = self._good()
        self.path.unlink()
        temp = self.dir / "run.json.k.tmp"
        temp.write_text(good, encoding="utf-8")
        calls: list[int] = []

        def counting(index: int, stream: Any) -> list[float]:
            calls.append(index)
            return tasks.sample_block(index, stream)

        run = self._ckpt(counting)
        self.assertEqual(calls, list(range(N)))
        self.assertIsNone(run.recovered_from)
        self.assertEqual(run.computed, tuple(range(N)))
        self.assertTrue(temp.exists())
        self.assertEqual(checkpoint_status(self.path).temp_files, ("run.json.k.tmp",))

    def test_duplicates_are_checked_in_the_block_table_only(self) -> None:
        """A repeated key in a block result is not a repeated block id."""
        self._ckpt(tasks.dict_block)
        text = self.path.read_text(encoding="utf-8")
        needle = '"3":1,"w":1}'
        self.assertIn(needle, text)
        self.path.write_text(
            text.replace(needle, '"3":1,"3":1,"w":1}'), encoding="utf-8"
        )
        run = self._ckpt(tasks.dict_block)
        self.assertEqual(run.resumed, tuple(range(N)))
        self.assertEqual(checkpoint_status(self.path).gaps, ())

    def test_malformed_block_keys_raise_checkpoint_error(self) -> None:
        """A key such as superscript two is a CheckpointError, never ValueError."""
        text = self._good()
        entry = '"digest":"x","result":1}'
        doc = json.loads(text)
        doc.pop("manifest_digest")
        doc["blocks"]["²"] = doc["blocks"]["0"]
        doc["manifest_digest"] = sha256_digest(canonical_json(doc))
        once = canonical_json(doc)
        twice = text.replace(
            '"blocks":{',
            '"blocks":{"\u00b2":{' + entry + ',"\u00b2":{' + entry + ",",
            1,
        )
        for name, raw, message in (
            ("once", once, "invalid"),
            ("twice", twice, "block keys"),
        ):
            with self.subTest(name=name):
                self.path.write_text(raw, encoding="utf-8")
                for call in (
                    lambda: self._ckpt(),
                    lambda: checkpoint_status(self.path),
                ):
                    with self.assertRaises(CheckpointError) as ctx:
                        call()
                    self.assertIn(message, str(ctx.exception))

    def test_ok_attempt_is_recorded_only_after_the_result_is_stored(self) -> None:
        """A block that fails to encode after a retry shows failed attempts only."""
        task = partial(tasks.flaky_nan, marks=str(self.marks))
        with self.assertRaises(BlockExecutionError) as ctx:
            self._ckpt(task, retries=1)
        self.assertEqual(
            [(a.block, a.attempt, a.outcome) for a in ctx.exception.attempts],
            [(1, 1, "failed")],
        )
        status = checkpoint_status(self.path)
        self.assertEqual([a.outcome for a in status.attempts], ["failed"])
        self.assertEqual(status.finished, (0,))

    def test_identical_parallel_runs_write_identical_manifests(self) -> None:
        """Attempts are stored sorted, so completion order cannot change bytes."""
        bad = (1, 2, 3, 4, 5, 6)
        seen: set[bytes] = set()
        for trial in range(4):
            marks = self.dir / f"t{trial}"
            marks.mkdir()
            path = self.dir / f"t{trial}.json"
            task = partial(tasks.flaky, bad=bad, marks=str(marks), fails=1)
            run = run_blocks(
                task,
                N,
                root_seed=ROOT,
                executor="thread",
                workers=4,
                retries=1,
                checkpoint=path,
                config_digest="c",
            )
            keys = [(a.block, a.attempt) for a in run.attempts]
            self.assertEqual(keys, sorted(keys))
            text = path.read_text(encoding="utf-8")
            seen.add(text.replace(f"t{trial}", "t").encode())
        self.assertEqual(len(seen), 1)

    def test_a_cancel_during_a_failed_attempt_stops_the_rerun_everywhere(self) -> None:
        """No failed block is rerun after a cancel request, serial or pooled."""
        for executor, workers in (("serial", 1), ("thread", 2)):
            with self.subTest(executor=executor):
                marks = self.dir / f"c_{executor}"
                marks.mkdir()
                token = CancelToken()
                inner = partial(tasks.flaky, bad=(1,), marks=str(marks), fails=1)

                def task(
                    index: int, stream: Any, token: Any = token, inner: Any = inner
                ) -> Any:
                    if index == 1:
                        token.cancel()
                    return inner(index, stream)

                with self.assertRaises(BlockRunCancelled) as ctx:
                    run_blocks(
                        task,
                        4,
                        root_seed=ROOT,
                        executor=executor,
                        workers=workers,
                        max_in_flight=workers,
                        retries=2,
                        cancel=token,
                    )
                self.assertIn(1, ctx.exception.unfinished)
                self.assertEqual(
                    sum(1 for n in os.listdir(marks) if n.startswith("b1_")), 1
                )


class ThreadCapTests(_Scratch):
    """Thread-cap variables are read and recorded, never set."""

    def test_caps_are_recorded_and_the_environment_is_untouched(self) -> None:
        """The variables the caller set appear in the run and the manifest."""
        names = {n: "1" for n in THREAD_CAP_VARIABLES[:3]}
        clean = {k: v for k, v in os.environ.items() if k not in THREAD_CAP_VARIABLES}
        with mock.patch.dict(os.environ, {**clean, **names}, clear=True):
            before = dict(os.environ)
            run = self._ckpt(retries=1)
            self.assertEqual(dict(run.thread_caps), names)
            self.assertEqual(dict(os.environ), before)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(doc["thread_caps"], names)
        self.assertEqual(dict(checkpoint_status(self.path).thread_caps), names)
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertEqual(
                run_blocks(tasks.sample_block, 2, root_seed=ROOT).thread_caps, ()
            )
            self.assertNotIn("OMP_NUM_THREADS", os.environ)

    def test_process_workers_inherit_the_cap_set_before_the_pool(self) -> None:
        """A spawned worker sees OMP_NUM_THREADS set by the caller."""
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
            run = run_blocks(
                tasks.report_thread_cap,
                2,
                root_seed=ROOT,
                executor="process",
                workers=2,
            )
        self.assertEqual(run.results, ("1", "1"))
        self.assertEqual(dict(run.thread_caps)["OMP_NUM_THREADS"], "1")


if __name__ == "__main__":
    unittest.main()
